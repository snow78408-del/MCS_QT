"""Route 1: Training-free Per-Chip AnomalyDINO memory bank with conformal gating.

Inspired by AnomalyDINO (WACV 2025), PatchCore (CVPR 2022), and distribution-free
conformal selective prediction:
- Replaces cross-chip global static DINO linear heads (which invert under cross-day
  illumination/contrast domain shift) with a lightweight, flow-agnostic, chip-local
  reference bank built from any N >= 3 clean startup droplets on the CURRENT chip.
- Encodes TWO complementary views with the frozen DINOv2 backbone:
    1. ``body_context``: droplet + flanking caps (detects bubbles, foreign debris,
       partial breakup, or gross morphology anomalies).
    2. ``upstream_neck``: upstream endcap + [0, 1.4H] upstream neck zone (directly
       targets detached oil gap vs unbroken filament/jetting connection).
- Self-calibrates anomaly thresholds via leave-one-out cosine nearest-neighbor
  distances inside the chip's own clean bank (conformal quantile), remaining
  completely DORMANT during normal clean interior droplet streaming and waking up
  only when Tier-3A physical topology / gray-zone triggers fire.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np

from .special_case_gate import SpecialCaseGateConfig, evaluate_special_case_gate


def expected_span_px_range_for_geometry(
    channel_width_um: float = 50.0,
    um_per_px: float | None = None,
    *,
    low_factor: float = 0.65,
    high_factor: float = 1.40,
) -> tuple[float, float]:
    """Compute geometry-aware channel span pixel prior (scales seamlessly to 50/80/100 um chips)."""
    if channel_width_um <= 0.0:
        raise ValueError("channel_width_um must be positive")
    if um_per_px is None:
        # Scale default 50 um prior (18..42 px) linearly with nominal width.
        ratio = channel_width_um / 50.0
        return (18.0 * ratio, 42.0 * ratio)
    if um_per_px <= 0.0:
        raise ValueError("um_per_px must be positive")
    nominal_px = channel_width_um / um_per_px
    return (max(8.0, low_factor * nominal_px), max(12.0, high_factor * nominal_px))


def _normalize_crop_u8(crop: np.ndarray, ref_slice: np.ndarray) -> np.ndarray:
    low, high = np.percentile(ref_slice, [1.0, 99.0])
    scale = max(float(high - low), 2.0)
    return np.clip((crop.astype(np.float32) - float(low)) * 255.0 / scale, 0.0, 255.0).astype(np.uint8)


def extract_droplet_and_upstream_neck_crops(
    gray: np.ndarray,
    interval: Sequence[float],
    *,
    flow_direction: str = "right_to_left",
) -> tuple[np.ndarray, np.ndarray]:
    """Extract locally normalized (body_context, upstream_neck) crops for DINOv2."""
    if gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all():
        raise ValueError("Finite 2D grayscale channel strip required")
    if flow_direction not in {"right_to_left", "left_to_right"}:
        raise ValueError(f"Unsupported flow_direction: {flow_direction!r}")
    height, width = gray.shape
    span = float(max(height - 1, 1))
    left, right = float(interval[0]), float(interval[1])
    if not (0.0 <= left < right <= width):
        raise ValueError(f"Interval {interval} lies outside channel width {width}")

    # 1. Body + surrounding context crop
    margin_body = max(0.35 * span, 0.15 * (right - left))
    b0 = max(0, int(math.floor(left - margin_body)))
    b1 = min(width, int(math.ceil(right + margin_body)) + 1)
    ctx0 = max(0, int(math.floor(left - 1.2 * span)))
    ctx1 = min(width, int(math.ceil(right + 1.2 * span)) + 1)
    ref_slice = gray[:, ctx0:ctx1] if ctx1 > ctx0 else gray
    body_crop = _normalize_crop_u8(gray[:, b0:b1], ref_slice)

    # 2. Upstream cap + 1.4H upstream neck region crop (isolates oil gap vs filament bridge)
    if flow_direction == "right_to_left":
        n0 = max(0, int(math.floor(right - 0.30 * span)))
        n1 = min(width, int(math.ceil(right + 1.40 * span)) + 1)
    else:
        n0 = max(0, int(math.floor(left - 1.40 * span)))
        n1 = min(width, int(math.ceil(left + 0.30 * span)) + 1)
    if n1 - n0 < 4:
        n0, n1 = b0, b1
    neck_crop = _normalize_crop_u8(gray[:, n0:n1], ref_slice)
    return body_crop, neck_crop


def _encode_crops_l2(encoder: Any, crops: Sequence[np.ndarray]) -> np.ndarray:
    if not crops:
        return np.zeros((0, 1), dtype=np.float64)
    encode_many = getattr(encoder, "encode_many", None)
    if callable(encode_many):
        raw = np.asarray(encode_many(list(crops)), dtype=np.float64)
    else:
        raw = np.asarray([np.asarray(encoder(c), dtype=np.float64).ravel() for c in crops], dtype=np.float64)
    if raw.ndim != 2 or len(raw) != len(crops) or not np.isfinite(raw).all():
        raise ValueError("DINO encoder returned invalid feature matrix")
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Zero-norm DINO feature vector encountered")
    return raw / norms


def _cosine_nn_distances(query: np.ndarray, bank: np.ndarray, *, k: int = 1) -> np.ndarray:
    """Mean cosine distance to top-k nearest neighbors in L2-normalized bank."""
    if len(bank) == 0:
        raise ValueError("Reference memory bank cannot be empty")
    sims = np.clip(query @ bank.T, -1.0, 1.0)
    dists = 1.0 - sims
    k_eff = max(1, min(int(k), bank.shape[0]))
    if k_eff == 1:
        return np.min(dists, axis=1)
    part = np.partition(dists, k_eff - 1, axis=1)[:, :k_eff]
    return np.mean(part, axis=1)


@dataclass(frozen=True, slots=True)
class PerChipAnomalyScore:
    """Per-candidate AnomalyDINO distance and dual-channel conformal decision."""

    interval: tuple[float, float]
    body_distance: float
    neck_distance: float
    combined_distance: float
    conformal_threshold: float
    conformal_p_value: float
    is_anomalous: bool
    body_threshold: float = 0.25
    neck_threshold: float = 0.25
    body_p_value: float = 1.0
    neck_p_value: float = 1.0
    body_anomalous: bool = False
    neck_anomalous: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "interval": list(self.interval),
            "body_distance": self.body_distance,
            "neck_distance": self.neck_distance,
            "combined_distance": self.combined_distance,
            "conformal_threshold": self.conformal_threshold,
            "conformal_p_value": self.conformal_p_value,
            "body_threshold": self.body_threshold,
            "neck_threshold": self.neck_threshold,
            "body_p_value": self.body_p_value,
            "neck_p_value": self.neck_p_value,
            "body_anomalous": self.body_anomalous,
            "neck_anomalous": self.neck_anomalous,
            "is_anomalous": self.is_anomalous,
        }


class PerChipAnomalyDinoBank:
    """Flow-agnostic, training-free per-chip DINOv2 reference memory bank."""

    def __init__(
        self,
        *,
        chip_id: str,
        flow_direction: str = "right_to_left",
        k_neighbors: int = 2,
        neck_weight: float = 0.65,
        conformal_alpha: float = 0.05,
        margin_multiplier: float = 1.25,
        dual_channel_gate: bool = True,
        max_bank_size: int = 24,
    ) -> None:
        if not chip_id.strip():
            raise ValueError("chip_id is required")
        if not (0.0 <= neck_weight <= 1.0):
            raise ValueError("neck_weight must be in [0, 1]")
        if not (0.0 < conformal_alpha < 1.0):
            raise ValueError("conformal_alpha must be in (0, 1)")
        self.chip_id = chip_id
        self.flow_direction = flow_direction
        self.k_neighbors = max(1, int(k_neighbors))
        self.neck_weight = float(neck_weight)
        self.conformal_alpha = float(conformal_alpha)
        self.margin_multiplier = float(margin_multiplier)
        self.dual_channel_gate = bool(dual_channel_gate)
        self.max_bank_size = max(6, int(max_bank_size))

        self._body_bank: np.ndarray | None = None
        self._neck_bank: np.ndarray | None = None
        self._self_body_dists: np.ndarray = np.zeros(0, dtype=np.float64)
        self._self_neck_dists: np.ndarray = np.zeros(0, dtype=np.float64)
        self._self_combined_dists: np.ndarray = np.zeros(0, dtype=np.float64)
        self._body_threshold: float = 0.25
        self._neck_threshold: float = 0.25
        self._conformal_threshold: float = 0.25
        self._source_flows: list[str] = []

    @property
    def is_ready(self) -> bool:
        return self._body_bank is not None and len(self._body_bank) >= 3

    @property
    def bank_size(self) -> int:
        return 0 if self._body_bank is None else int(len(self._body_bank))

    @property
    def conformal_threshold(self) -> float:
        return float(self._conformal_threshold)

    @property
    def body_threshold(self) -> float:
        return float(self._body_threshold)

    @property
    def neck_threshold(self) -> float:
        return float(self._neck_threshold)

    def fit_from_clean_samples(
        self,
        encoder: Any,
        samples: Sequence[tuple[np.ndarray, Sequence[float]]],
        *,
        source_label: str = "startup_clean_dripping",
    ) -> dict[str, Any]:
        """Build or extend chip-local memory bank from clean verified droplets (any flow)."""
        if len(samples) < 3 and not self.is_ready:
            raise ValueError("At least 3 clean reference droplets are required to initialize a chip bank")
        body_crops: list[np.ndarray] = []
        neck_crops: list[np.ndarray] = []
        for gray, interval in samples:
            bc, nc = extract_droplet_and_upstream_neck_crops(
                gray, interval, flow_direction=self.flow_direction
            )
            body_crops.append(bc)
            neck_crops.append(nc)

        all_vecs = _encode_crops_l2(encoder, body_crops + neck_crops)
        n = len(samples)
        b_vecs = all_vecs[:n]
        n_vecs = all_vecs[n:]

        if self._body_bank is None:
            self._body_bank = b_vecs
            self._neck_bank = n_vecs
        else:
            self._body_bank = np.vstack([self._body_bank, b_vecs])
            self._neck_bank = np.vstack([self._neck_bank, n_vecs])
        if len(self._body_bank) > self.max_bank_size:
            self._body_bank = self._body_bank[-self.max_bank_size :]
            self._neck_bank = self._neck_bank[-self.max_bank_size :]
        self._source_flows.append(source_label)
        self._recalibrate_conformal_threshold()
        return {
            "chip_id": self.chip_id,
            "bank_size": self.bank_size,
            "source_labels": list(self._source_flows),
            "self_distance_median": float(np.median(self._self_combined_dists)),
            "self_distance_max": float(np.max(self._self_combined_dists)),
            "body_threshold": self._body_threshold,
            "neck_threshold": self._neck_threshold,
            "conformal_threshold": self._conformal_threshold,
        }

    def maybe_extend_coreset(
        self,
        encoder: Any,
        samples: Sequence[tuple[np.ndarray, Sequence[float]]],
        *,
        source_label: str = "steady_coreset_update",
        min_body_diversity: float = 0.02,
    ) -> dict[str, Any]:
        """Safely append diverse verified droplets from a new steady flow without filament poisoning."""
        if not self.is_ready or not samples:
            return {"added": 0, "bank_size": self.bank_size}
        assert self._body_bank is not None and self._neck_bank is not None
        body_crops: list[np.ndarray] = []
        neck_crops: list[np.ndarray] = []
        for gray, interval in samples:
            bc, nc = extract_droplet_and_upstream_neck_crops(
                gray, interval, flow_direction=self.flow_direction
            )
            body_crops.append(bc)
            neck_crops.append(nc)
        all_vecs = _encode_crops_l2(encoder, body_crops + neck_crops)
        m = len(samples)
        b_vecs = all_vecs[:m]
        n_vecs = all_vecs[m:]

        added = 0
        for bv, nv in zip(b_vecs, n_vecs):
            if self.bank_size >= self.max_bank_size:
                break
            bd = float(_cosine_nn_distances(bv[None, :], self._body_bank, k=self.k_neighbors)[0])
            nd = float(_cosine_nn_distances(nv[None, :], self._neck_bank, k=self.k_neighbors)[0])
            # Strict neck guard prevents filaments from ever poisoning the memory bank;
            # minimum body diversity keeps coreset compact across size shifts.
            if nd <= self._neck_threshold and bd >= min_body_diversity:
                self._body_bank = np.vstack([self._body_bank, bv[None, :]])
                self._neck_bank = np.vstack([self._neck_bank, nv[None, :]])
                added += 1
        if added > 0:
            self._source_flows.append(source_label)
            self._recalibrate_conformal_threshold()
        return {
            "added": added,
            "bank_size": self.bank_size,
            "body_threshold": self._body_threshold,
            "neck_threshold": self._neck_threshold,
            "conformal_threshold": self._conformal_threshold,
        }

    def _calibrate_1d_quantile(self, loo_vals: np.ndarray) -> float:
        n = len(loo_vals)
        q_level = min(1.0, math.ceil((n + 1) * (1.0 - self.conformal_alpha)) / n)
        base_q = float(np.quantile(loo_vals, q_level))
        return max(base_q * self.margin_multiplier, base_q + 0.03)

    def _recalibrate_conformal_threshold(self) -> None:
        assert self._body_bank is not None and self._neck_bank is not None
        n = len(self._body_bank)
        if n < 2:
            self._self_body_dists = np.zeros(n, dtype=np.float64)
            self._self_neck_dists = np.zeros(n, dtype=np.float64)
            self._self_combined_dists = np.zeros(n, dtype=np.float64)
            self._body_threshold = 0.25
            self._neck_threshold = 0.25
            self._conformal_threshold = 0.25
            return
        loo_body = np.zeros(n, dtype=np.float64)
        loo_neck = np.zeros(n, dtype=np.float64)
        loo_comb = np.zeros(n, dtype=np.float64)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            bd = float(_cosine_nn_distances(self._body_bank[i : i + 1], self._body_bank[mask], k=self.k_neighbors)[0])
            nd = float(_cosine_nn_distances(self._neck_bank[i : i + 1], self._neck_bank[mask], k=self.k_neighbors)[0])
            loo_body[i] = bd
            loo_neck[i] = nd
            loo_comb[i] = (1.0 - self.neck_weight) * bd + self.neck_weight * nd
        self._self_body_dists = loo_body
        self._self_neck_dists = loo_neck
        self._self_combined_dists = loo_comb
        self._body_threshold = self._calibrate_1d_quantile(loo_body)
        self._neck_threshold = self._calibrate_1d_quantile(loo_neck)
        self._conformal_threshold = self._calibrate_1d_quantile(loo_comb)

    def score_candidates(
        self,
        encoder: Any,
        gray: np.ndarray,
        intervals: Sequence[Sequence[float]],
    ) -> list[PerChipAnomalyScore]:
        """Compute dual-channel cosine nearest-neighbor anomaly distances & conformal p-values."""
        if not self.is_ready:
            raise RuntimeError("PerChipAnomalyDinoBank must be initialized with clean samples before scoring")
        if not intervals:
            return []
        assert self._body_bank is not None and self._neck_bank is not None
        body_crops: list[np.ndarray] = []
        neck_crops: list[np.ndarray] = []
        for iv in intervals:
            bc, nc = extract_droplet_and_upstream_neck_crops(gray, iv, flow_direction=self.flow_direction)
            body_crops.append(bc)
            neck_crops.append(nc)

        all_vecs = _encode_crops_l2(encoder, body_crops + neck_crops)
        m = len(intervals)
        b_dists = _cosine_nn_distances(all_vecs[:m], self._body_bank, k=self.k_neighbors)
        n_dists = _cosine_nn_distances(all_vecs[m:], self._neck_bank, k=self.k_neighbors)
        comb = (1.0 - self.neck_weight) * b_dists + self.neck_weight * n_dists

        n_ref = len(self._self_combined_dists)
        out: list[PerChipAnomalyScore] = []
        for iv, bd, nd, cd in zip(intervals, b_dists, n_dists, comb):
            p_comb = (1.0 + float(np.sum(self._self_combined_dists >= cd))) / (n_ref + 1.0)
            p_body = (1.0 + float(np.sum(self._self_body_dists >= bd))) / (n_ref + 1.0)
            p_neck = (1.0 + float(np.sum(self._self_neck_dists >= nd))) / (n_ref + 1.0)
            b_anom = bool(bd > self._body_threshold)
            n_anom = bool(nd > self._neck_threshold)
            if self.dual_channel_gate:
                is_anom = bool(b_anom or n_anom or cd > self._conformal_threshold)
            else:
                is_anom = bool(cd > self._conformal_threshold)
            out.append(
                PerChipAnomalyScore(
                    interval=(float(iv[0]), float(iv[1])),
                    body_distance=float(bd),
                    neck_distance=float(nd),
                    combined_distance=float(cd),
                    conformal_threshold=float(self._conformal_threshold),
                    conformal_p_value=float(min(p_comb, p_body, p_neck) if self.dual_channel_gate else p_comb),
                    body_threshold=float(self._body_threshold),
                    neck_threshold=float(self._neck_threshold),
                    body_p_value=float(p_body),
                    neck_p_value=float(p_neck),
                    body_anomalous=b_anom,
                    neck_anomalous=n_anom,
                    is_anomalous=is_anom,
                )
            )
        return out


class TemporalBackgroundEstimator:
    """Rolling temporal median empty-channel background for high-speed aliased flow.

    Because droplets in 50-100 um channels travel 2-6 mm between consecutive 100 FPS
    frames (exceeding the microscope FOV), individual-droplet ID tracking is physically
    infeasible. Conversely, fast uncorrelated droplet transit makes the pixel-wise
    temporal median converge rapidly to the exact empty-channel lighting/wall baseline,
    while stationary dust or wall scratches persist identically in the background.
    """

    def __init__(self, *, window_frames: int = 15, min_frames: int = 5) -> None:
        if window_frames < 3 or min_frames < 3:
            raise ValueError("window_frames and min_frames must be >= 3")
        self._window = int(window_frames)
        self._min_frames = min(int(min_frames), self._window)
        self._buffer: deque[np.ndarray] = deque(maxlen=self._window)
        self._cached_bg: np.ndarray | None = None

    @property
    def frame_count(self) -> int:
        return len(self._buffer)

    @property
    def is_ready(self) -> bool:
        return len(self._buffer) >= self._min_frames

    @property
    def background(self) -> np.ndarray | None:
        return self._cached_bg

    def update(self, gray: np.ndarray) -> np.ndarray | None:
        if gray.ndim != 2 or not np.isfinite(gray).all():
            raise ValueError("Finite 2D grayscale channel strip required")
        arr = gray.astype(np.float32)
        if self._buffer and self._buffer[-1].shape != arr.shape:
            self._buffer.clear()
            self._cached_bg = None
        self._buffer.append(arr)
        if len(self._buffer) >= self._min_frames:
            stack = np.stack(list(self._buffer), axis=0)
            self._cached_bg = np.median(stack, axis=0).astype(np.float32)
        return self._cached_bg


@dataclass(frozen=True, slots=True)
class EnsembleWindowSummary:
    """Population-level steady-window visual summary with conformal uncertainty metrics.

    Designed for high-speed aliased droplet streams (no cross-frame ID assumption):
    aggregates accepted droplets across a steady sampling window using robust MAD
    outlier rejection and reports coverage, filament rate, conformal p-values, and
    effective standard error directly to the Conformal Event-Triggered MPC controller.
    """

    expected_frames: int
    valid_frames: int
    coverage: float
    raw_droplet_count: int
    effective_droplet_count: int
    outlier_rejected_count: int
    median_length_px: float | None
    trimmed_mean_length_px: float | None
    mad_length_px: float | None
    robust_se_px: float | None
    cv_percent: float | None
    filament_frame_fraction: float
    occluded_frame_fraction: float
    dino_wakeup_rate: float
    conformal_p_median: float | None
    window_quality_status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize_ensemble_window(
    frame_reviews: Sequence[dict[str, Any]],
    *,
    mad_sigma_cutoff: float = 3.5,
    min_coverage: float = 0.80,
    max_filament_fraction: float = 0.25,
    min_effective_droplets: int = 3,
) -> EnsembleWindowSummary:
    """Summarize a window of Route 1 frame reviews via robust ensemble consensus."""
    expected = len(frame_reviews)
    if expected == 0:
        return EnsembleWindowSummary(
            expected_frames=0,
            valid_frames=0,
            coverage=0.0,
            raw_droplet_count=0,
            effective_droplet_count=0,
            outlier_rejected_count=0,
            median_length_px=None,
            trimmed_mean_length_px=None,
            mad_length_px=None,
            robust_se_px=None,
            cv_percent=None,
            filament_frame_fraction=0.0,
            occluded_frame_fraction=0.0,
            dino_wakeup_rate=0.0,
            conformal_p_median=None,
            window_quality_status="empty_window",
        )

    valid_frames = 0
    filament_frames = 0
    occluded_frames = 0
    total_cands = 0
    total_wakeups = 0
    lengths: list[float] = []
    conformal_ps: list[float] = []

    for fr in frame_reviews:
        eligible = fr.get("size_feedback_eligible_intervals") or []
        records = fr.get("records") or []
        total_cands += len(records)
        total_wakeups += int(fr.get("dino_wakeup_count", 0))
        if eligible:
            valid_frames += 1
            for iv in eligible:
                lengths.append(max(0.0, float(iv[1]) - float(iv[0])))
        has_fil = any(
            rec.get("category") == "unbroken_filament" and not rec.get("final_size_feedback_eligible", False)
            for rec in records
        )
        has_occ = any(rec.get("category") == "occlusion_or_low_snr" for rec in records) or (
            not bool(fr.get("frame_phase_evidence", {}).get("sufficient", True))
        )
        if has_fil:
            filament_frames += 1
        if has_occ:
            occluded_frames += 1
        for rec in records:
            if rec.get("final_size_feedback_eligible") and rec.get("dino_anomaly"):
                conformal_ps.append(float(rec["dino_anomaly"]["conformal_p_value"]))

    coverage = valid_frames / expected
    fil_frac = filament_frames / expected
    occ_frac = occluded_frames / expected
    wakeup_rate = total_wakeups / max(total_cands, 1)
    p_med = float(np.median(conformal_ps)) if conformal_ps else None

    raw_n = len(lengths)
    if raw_n == 0:
        status = "filament_alert" if fil_frac > max_filament_fraction else "occluded_or_unresolved"
        return EnsembleWindowSummary(
            expected_frames=expected,
            valid_frames=valid_frames,
            coverage=coverage,
            raw_droplet_count=0,
            effective_droplet_count=0,
            outlier_rejected_count=0,
            median_length_px=None,
            trimmed_mean_length_px=None,
            mad_length_px=None,
            robust_se_px=None,
            cv_percent=None,
            filament_frame_fraction=fil_frac,
            occluded_frame_fraction=occ_frac,
            dino_wakeup_rate=wakeup_rate,
            conformal_p_median=p_med,
            window_quality_status=status,
        )

    arr = np.asarray(lengths, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    robust_sigma = max(1.4826 * mad, 0.02 * max(med, 1.0))
    inlier_mask = np.abs(arr - med) <= mad_sigma_cutoff * robust_sigma
    inliers = arr[inlier_mask] if int(np.sum(inlier_mask)) >= 1 else arr
    eff_n = int(len(inliers))
    rejected_n = raw_n - eff_n

    inlier_med = float(np.median(inliers))
    inlier_mean = float(np.mean(inliers))
    inlier_mad = float(np.median(np.abs(inliers - inlier_med)))
    inlier_sigma = 1.4826 * inlier_mad if eff_n >= 3 else float(np.std(inliers))
    robust_se = float(inlier_sigma / math.sqrt(max(eff_n, 1)))
    cv_pct = float(100.0 * inlier_sigma / max(inlier_med, 1e-6))

    if fil_frac > max_filament_fraction:
        status = "filament_alert"
    elif occ_frac > (1.0 - min_coverage):
        status = "occluded_or_low_snr"
    elif coverage < min_coverage or eff_n < min_effective_droplets:
        status = "low_coverage"
    else:
        status = "accepted"

    return EnsembleWindowSummary(
        expected_frames=expected,
        valid_frames=valid_frames,
        coverage=coverage,
        raw_droplet_count=raw_n,
        effective_droplet_count=eff_n,
        outlier_rejected_count=rejected_n,
        median_length_px=inlier_med,
        trimmed_mean_length_px=inlier_mean,
        mad_length_px=inlier_mad,
        robust_se_px=robust_se,
        cv_percent=cv_pct,
        filament_frame_fraction=fil_frac,
        occluded_frame_fraction=occ_frac,
        dino_wakeup_rate=wakeup_rate,
        conformal_p_median=p_med,
        window_quality_status=status,
    )


def route1_review_frame(
    gray: np.ndarray,
    candidates: Sequence[dict[str, Any]],
    *,
    cnn_prob_native: np.ndarray | None = None,
    ignored_ranges: Sequence[Sequence[float]] = (),
    gate_config: SpecialCaseGateConfig | None = None,
    dino_bank: PerChipAnomalyDinoBank | None = None,
    dino_encoder: Any | None = None,
    expected_span_px_range: tuple[float, float] | None = (18.0, 42.0),
    background_gray: np.ndarray | None = None,
) -> dict[str, Any]:
    """Execute complete Route 1 v2 online decision:
      Tier 1/2 inputs -> geometry-aware channel-span sanity check ->
      Tier 3A flat-field SpecialCaseGate (dormant bypass for clean droplets) ->
      Tier 3B dual-channel Per-Chip AnomalyDINO woken ONLY for triggered gray-zone
      or soft-filament candidates.
    """
    span_px = float(max(gray.shape[0] - 1, 1))
    span_ok = True
    if expected_span_px_range is not None:
        lo, hi = expected_span_px_range
        span_ok = lo <= span_px <= hi

    gate = evaluate_special_case_gate(
        gray,
        candidates,
        cnn_prob_native=cnn_prob_native,
        ignored_ranges=ignored_ranges,
        config=gate_config,
        background_gray=background_gray,
    )
    decisions = gate["decisions"]

    # Identify ONLY candidates that requested Tier-3B deep review.
    wakeup_indices = [i for i, d in enumerate(decisions) if d["invoke_deep_reviewer"]]
    dino_scores_by_idx: dict[int, dict[str, Any]] = {}
    dino_called_count = 0
    if wakeup_indices and dino_bank is not None and dino_bank.is_ready and dino_encoder is not None:
        wakeup_intervals = [decisions[i]["interval"] for i in wakeup_indices]
        scores = dino_bank.score_candidates(dino_encoder, gray, wakeup_intervals)
        dino_called_count = len(scores)
        for idx, sc in zip(wakeup_indices, scores):
            dino_scores_by_idx[idx] = sc.to_dict()

    final_size_intervals: list[list[float]] = []
    final_records: list[dict[str, Any]] = []
    for idx, dec in enumerate(decisions):
        rec = dict(dec)
        rec["dino_invoked"] = idx in dino_scores_by_idx
        rec["dino_anomaly"] = dino_scores_by_idx.get(idx)
        # Clean droplets bypass DINO directly. Gray-zone candidates AND soft-only
        # bright-core suspects (where CNN confirmed a clean oil gap) can be confirmed
        # ONLY if dual-channel Per-Chip AnomalyDINO finds both body and neck normal.
        dino_clean = idx in dino_scores_by_idx and not dino_scores_by_idx[idx]["is_anomalous"]
        if not span_ok:
            rec["final_size_feedback_eligible"] = False
            rec["final_status"] = "held_channel_span_out_of_prior"
        elif dec["category"] == "clean_intact_droplet":
            rec["final_size_feedback_eligible"] = True
            rec["final_status"] = "accepted_clean_bypass"
        elif dec["category"] == "gray_zone_disputed" and dino_clean:
            rec["final_size_feedback_eligible"] = True
            rec["final_status"] = "rescued_by_per_chip_anomaly_dino"
        elif dec["category"] == "unbroken_filament" and not dec.get("hard_filament_evidence", True) and dino_clean:
            rec["final_size_feedback_eligible"] = True
            rec["final_status"] = "rescued_soft_filament_by_per_chip_dino"
        else:
            rec["final_size_feedback_eligible"] = False
            rec["final_status"] = f"held_{dec['category']}"
        if rec["final_size_feedback_eligible"]:
            final_size_intervals.append(list(rec["interval"]))
        final_records.append(rec)

    return {
        "channel_span_px": span_px,
        "channel_span_within_prior": span_ok,
        "frame_phase_evidence": gate["frame_phase_evidence"],
        "unclosed_ribbons": gate["unclosed_ribbons"],
        "empty_channel_bright_core_baseline": gate["empty_channel_bright_core_baseline"],
        "clean_bypass_count": gate["clean_bypass_count"],
        "bootstrap_eligible_count": gate["bootstrap_eligible_count"],
        "dino_wakeup_count": dino_called_count,
        "size_feedback_eligible_intervals": final_size_intervals,
        "records": final_records,
    }
