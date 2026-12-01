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

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

import numpy as np

from .special_case_gate import SpecialCaseGateConfig, evaluate_special_case_gate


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
    """Per-candidate AnomalyDINO distance and conformal decision."""

    interval: tuple[float, float]
    body_distance: float
    neck_distance: float
    combined_distance: float
    conformal_threshold: float
    conformal_p_value: float
    is_anomalous: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "interval": list(self.interval),
            "body_distance": self.body_distance,
            "neck_distance": self.neck_distance,
            "combined_distance": self.combined_distance,
            "conformal_threshold": self.conformal_threshold,
            "conformal_p_value": self.conformal_p_value,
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

        self._body_bank: np.ndarray | None = None
        self._neck_bank: np.ndarray | None = None
        self._self_combined_dists: np.ndarray = np.zeros(0, dtype=np.float64)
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
        self._source_flows.append(source_label)
        self._recalibrate_conformal_threshold()
        return {
            "chip_id": self.chip_id,
            "bank_size": self.bank_size,
            "source_labels": list(self._source_flows),
            "self_distance_median": float(np.median(self._self_combined_dists)),
            "self_distance_max": float(np.max(self._self_combined_dists)),
            "conformal_threshold": self._conformal_threshold,
        }

    def _recalibrate_conformal_threshold(self) -> None:
        assert self._body_bank is not None and self._neck_bank is not None
        n = len(self._body_bank)
        if n < 2:
            self._self_combined_dists = np.zeros(n, dtype=np.float64)
            self._conformal_threshold = 0.25
            return
        loo_dists = np.zeros(n, dtype=np.float64)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            bd = float(_cosine_nn_distances(self._body_bank[i : i + 1], self._body_bank[mask], k=self.k_neighbors)[0])
            nd = float(_cosine_nn_distances(self._neck_bank[i : i + 1], self._neck_bank[mask], k=self.k_neighbors)[0])
            loo_dists[i] = (1.0 - self.neck_weight) * bd + self.neck_weight * nd
        self._self_combined_dists = loo_dists
        # Finite-sample conformal quantile: ceil((n+1)*(1-alpha))/n capped at max,
        # multiplied by a conservative margin so normal intra-chip size shifts are not vetoed.
        q_level = min(1.0, math.ceil((n + 1) * (1.0 - self.conformal_alpha)) / n)
        base_q = float(np.quantile(loo_dists, q_level))
        self._conformal_threshold = max(base_q * self.margin_multiplier, base_q + 0.03)

    def score_candidates(
        self,
        encoder: Any,
        gray: np.ndarray,
        intervals: Sequence[Sequence[float]],
    ) -> list[PerChipAnomalyScore]:
        """Compute cosine nearest-neighbor anomaly distance to this chip's clean memory bank."""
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
            # Conformal p-value: (1 + #{ref >= query}) / (n_ref + 1)
            p_val = (1.0 + float(np.sum(self._self_combined_dists >= cd))) / (n_ref + 1.0)
            out.append(
                PerChipAnomalyScore(
                    interval=(float(iv[0]), float(iv[1])),
                    body_distance=float(bd),
                    neck_distance=float(nd),
                    combined_distance=float(cd),
                    conformal_threshold=float(self._conformal_threshold),
                    conformal_p_value=float(p_val),
                    is_anomalous=bool(cd > self._conformal_threshold),
                )
            )
        return out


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
) -> dict[str, Any]:
    """Execute complete Route 1 online decision:
      Tier 1/2 inputs -> 50 um channel-span sanity check ->
      Tier 3A SpecialCaseGate (dormant bypass for clean droplets) ->
      Tier 3B Per-Chip AnomalyDINO woken ONLY for triggered gray-zone/special candidates.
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
        # Clean droplets bypass DINO directly. Gray-zone candidates (not hard filament/half/occluded)
        # can be confirmed ONLY if Per-Chip AnomalyDINO explicitly finds them consistent with chip bank.
        if not span_ok:
            rec["final_size_feedback_eligible"] = False
            rec["final_status"] = "held_channel_span_out_of_prior"
        elif dec["category"] == "clean_intact_droplet":
            rec["final_size_feedback_eligible"] = True
            rec["final_status"] = "accepted_clean_bypass"
        elif dec["category"] == "gray_zone_disputed" and idx in dino_scores_by_idx and not dino_scores_by_idx[idx]["is_anomalous"]:
            rec["final_size_feedback_eligible"] = True
            rec["final_status"] = "rescued_by_per_chip_anomaly_dino"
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
        "clean_bypass_count": gate["clean_bypass_count"],
        "dino_wakeup_count": dino_called_count,
        "size_feedback_eligible_intervals": final_size_intervals,
        "records": final_records,
    }
