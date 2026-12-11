"""Selective, dormant-by-default special-case anomaly gate for droplet vision.

Implements a three-tier separation tailored to bright-field microfluidic channels:
  - Tier 1 (Always-on fast primary): YOLO localization.
  - Tier 2 (Always-on geometry): CNN phase map + left/right endpoint measurement.
  - Tier 3 (Dormant-by-default special-case gate): evaluates fast (<0.3 ms)
    physical/topological anomaly cues on every candidate and ONLY wakes up a
    deep special-case reviewer (or holds size feedback pending) when at least
    one explicit risk cue fires:
      1. unbroken_filament_suspect (continuous upstream water bridge / ribbon)
      2. half_droplet_boundary (entry/exit border truncation)
      3. occlusion_or_low_snr (ignored/occluded region or collapsed phase SNR)
      4. gray_zone_disputed (low YOLO confidence or YOLO-vs-CNN disagreement)

Clean interior droplets with detached upstream oil gaps bypass Tier-3 deep
review completely, avoiding cross-day domain-shift false vetoes while blocking
corrupted non-intact candidates from entering closed-loop size feedback.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Sequence

import cv2
import numpy as np

from .endpoint_review_policy import interval_review_status
from .model_review import multiband_phase_evidence
from .unclosed_structure import unclosed_axial_ranges


FOUR_CLASS_CATEGORIES = frozenset(
    {
        "clean_intact_droplet",
        "unbroken_filament",
        "half_droplet",
        "occlusion_or_low_snr",
        "gray_zone_disputed",
    }
)


@dataclass(frozen=True, slots=True)
class SpecialCaseGateConfig:
    """Explicit, pre-frozen thresholds for selective special-case triggering."""

    primary_yolo_confidence: float = 0.75
    min_cnn_body_probability: float = 0.35
    min_cnn_agreement: float = 0.35
    border_margin_px: float = 2.0
    max_clean_aspect_ratio: float = 8.0
    # Upstream neck check spans [neck_start_h, neck_end_h] * channel_height outside the upstream cap.
    neck_start_channel_heights: float = 0.20
    neck_end_channel_heights: float = 0.90
    # A detached droplet must exhibit an oil gap where CNN water probability drops below this ceiling.
    filament_min_gap_cnn_prob: float = 0.45
    # Continuous bright-core cylindrical-lens bridge threshold (center - flank in robust noise units,
    # measured AFTER subtracting the chip's empty-channel flat-field background baseline).
    # In bright-field microfluidics, a continuous water filament acts as a cylindrical lens:
    # bright axial core flanked by dark oil-water walls (positive center - flank SNR).
    filament_min_bright_core_snr: float = 4.5
    # When CNN explicitly confirms a deep oil gap (< soft_filament_cnn_gap_ceiling), a bright-core
    # bridge trigger alone is treated as soft evidence eligible for Per-Chip AnomalyDINO arbitration.
    soft_filament_cnn_gap_ceiling: float = 0.25
    # Flow direction determines which side is upstream:
    # "right_to_left" -> upstream is > right; "left_to_right" -> upstream is < left; "auto" -> check both flanks.
    flow_direction: str = "right_to_left"
    # Optional transient foreground residual threshold when a temporal median background is supplied.
    min_bootstrap_foreground_snr: float = 2.0

    def __post_init__(self) -> None:
        if self.flow_direction not in {"right_to_left", "left_to_right", "auto"}:
            raise ValueError(f"Unsupported flow_direction: {self.flow_direction!r}")
        if not (0.0 <= self.primary_yolo_confidence <= 1.0):
            raise ValueError("primary_yolo_confidence must be in [0, 1]")
        if not (0.0 <= self.filament_min_gap_cnn_prob <= 1.0):
            raise ValueError("filament_min_gap_cnn_prob must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class CandidateSpecialCaseDecision:
    """Auditable per-candidate decision emitted by the special-case gate."""

    interval: tuple[float, float]
    category: str
    triggers: tuple[str, ...]
    invoke_deep_reviewer: bool
    size_feedback_eligible: bool
    upstream_neck_min_cnn_prob: float | None
    upstream_neck_mean_cnn_prob: float | None
    upstream_bright_core_snr: float | None
    overlaps_unclosed_ribbon: bool
    aspect_ratio: float
    hard_filament_evidence: bool = False
    bootstrap_eligible: bool = False
    foreground_residual_snr: float | None = None
    upstream_neck_oil_run_px: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["interval"] = list(self.interval)
        payload["triggers"] = list(self.triggers)
        return payload


def _robust_noise_scale(img: np.ndarray) -> float:
    smooth = cv2.GaussianBlur(img, (0, 0), 0.7)
    residual = img - smooth
    return max(0.5, float(1.4826 * np.median(np.abs(residual - np.median(residual)))))


def _bright_core_profile_1d(img: np.ndarray) -> np.ndarray:
    """Per-column bright-core contrast (center_band - flank_ref) across full width."""
    height = img.shape[0]
    top_band = np.mean(img[max(1, int(height * 0.12)) : max(2, int(height * 0.28)), :], axis=0)
    bot_band = np.mean(img[min(height - 2, int(height * 0.72)) : min(height - 1, int(height * 0.88)), :], axis=0)
    center_band = np.mean(img[int(height * 0.35) : max(int(height * 0.35) + 1, int(height * 0.65)), :], axis=0)
    return center_band - 0.5 * (top_band + bot_band)


def _estimate_empty_channel_bright_core_baseline(
    img: np.ndarray,
    *,
    candidate_intervals: Sequence[Sequence[float]] = (),
    cnn_prob_native: np.ndarray | None = None,
    background_gray: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Estimate flat-field empty-channel bright-core baseline to remove static wall shading.

    In bright-field microchannels, even an empty oil-filled channel often has darker
    walls and a brighter centerline, creating a chip-dependent static ``center - flank``
    offset (+2..+5 noise units on some chips, negative on others). Subtracting either
    the rolling temporal median background ``background_gray`` (preferred in live high-speed
    streaming) or the 25th-percentile clean-oil columns removes static channel bias while
    preserving genuine upstream cylindrical-lens water filaments.
    """
    height, width = img.shape
    if background_gray is not None and background_gray.shape == img.shape and np.isfinite(background_gray).all():
        bg_profile = _bright_core_profile_1d(background_gray.astype(np.float32))
        return bg_profile, float(np.median(bg_profile))

    profile = _bright_core_profile_1d(img)
    oil_mask = np.ones(width, dtype=bool)
    span = float(max(height - 1, 1))
    for iv in candidate_intervals:
        a = max(0, int(math.floor(float(iv[0]) - 0.15 * span)))
        b = min(width, int(math.ceil(float(iv[1]) + 0.15 * span)) + 1)
        oil_mask[a:b] = False
    if cnn_prob_native is not None and len(cnn_prob_native) == width:
        low_water = np.asarray(cnn_prob_native, dtype=np.float64) < 0.25
        if int(np.sum(oil_mask & low_water)) >= 12:
            oil_mask = oil_mask & low_water
    if int(np.sum(oil_mask)) >= 8:
        # 25th percentile over clean oil columns stays pinned to true empty oil even
        # if a long filament occupies over half of the remaining channel strip.
        scalar_bg = float(np.percentile(profile[oil_mask], 25))
    else:
        scalar_bg = float(np.percentile(profile, 20))
    return np.full(width, scalar_bg, dtype=np.float32), scalar_bg


def _foreground_residual_snr(
    img: np.ndarray,
    background_gray: np.ndarray | None,
    left: float,
    right: float,
    noise: float,
) -> float | None:
    """Measure transient foreground deviation |I_t - I_bg| inside candidate box."""
    if background_gray is None or background_gray.shape != img.shape or not np.isfinite(background_gray).all():
        return None
    height, width = img.shape
    x0 = max(0, int(math.floor(left)))
    x1 = min(width, int(math.ceil(right)) + 1)
    y0 = max(1, int(height * 0.15))
    y1 = min(height - 1, max(y0 + 1, int(height * 0.85)))
    if x1 - x0 < 3:
        return None
    diff = np.abs(img[y0:y1, x0:x1] - background_gray.astype(np.float32)[y0:y1, x0:x1])
    return float(np.percentile(diff, 75) / max(noise, 0.5))


def supplemental_endcap_evidence(gray, intervals):
    """Check whether both proposed caps have a transverse edge in the native strip."""
    if not intervals:
        return []
    height, width = gray.shape
    derivative = np.abs(np.diff(cv2.GaussianBlur(gray.astype(np.float32), (0, 0), .85), axis=1))
    inside = derivative[max(1, height // 6):min(height - 1, height - height // 6)]
    bands = np.stack([np.mean(band, axis=0) for band in np.array_split(inside, 3)])
    profile = np.median(bands, axis=0)
    baseline = max(.5, float(np.median(profile)))
    radius = .20 * (height - 1)
    out = []
    for a, b in intervals:
        peaks = []
        for cap in (a, b):
            x0 = max(0, math.floor(cap - radius))
            x1 = min(width - 1, math.ceil(cap + radius))
            peaks.append(float(max(profile[x0:x1], default=0.)) / baseline)
        weakest, strongest = min(peaks), max(peaks)
        out.append(dict(left_snr=peaks[0], right_snr=peaks[1],
                        supported=weakest >= 1.5 and strongest <= 3 * weakest))
    return out


def closed_water_phase_evidence(probability, interval, span, *, flow_direction):
    """Check water in the body and a measurable carrier region beyond each endcap."""
    if probability is None or flow_direction not in {"left_to_right", "right_to_left"}:
        return None
    left, right = interval
    width = len(probability)
    length = right - left
    edge_margin = .06 * span
    flank_extent = .42 * span
    bounds = (
        (math.ceil(left - flank_extent), math.floor(left - edge_margin) + 1),
        (math.ceil(left + .20 * length), math.floor(right - .20 * length) + 1),
        (math.ceil(right + edge_margin), math.floor(right + flank_extent) + 1),
    )
    values = [probability[max(0, a):max(0, min(width, b))] for a, b in bounds]
    if any(len(zone) < 3 or not np.isfinite(zone).all() for zone in values):
        return None
    left_p, body, right_p = (float(np.mean(zone)) for zone in values)
    upstream, downstream = (left_p, right_p) if flow_direction == "left_to_right" else (right_p, left_p)
    return dict(body_water_probability=body, upstream_water_probability=upstream,
                downstream_water_probability=downstream)


def _centerline_bright_core_bridge_snr(
    gray: np.ndarray,
    start_x: int,
    stop_x: int,
    *,
    bg_bright_core_profile: np.ndarray | None = None,
    noise: float | None = None,
) -> float | None:
    """Measure persistent flat-field-corrected bright-core bridge along channel centerline.

    In bright-field water-in-oil channels, a continuous water thread refracts light
    into a bright central band bordered by dark meniscus walls, yielding strongly
    positive ``(center_band - flank_ref) - empty_channel_baseline`` across the upstream
    neck strip. An isolated droplet with a clean upstream oil gap sits near zero once
    the chip's static channel-wall shading baseline is subtracted.
    """
    height, width = gray.shape
    x0 = max(0, min(width, start_x))
    x1 = max(0, min(width, stop_x))
    if x1 - x0 < 3 or height < 8:
        return None
    img = gray.astype(np.float32)
    noise_eff = _robust_noise_scale(img) if noise is None else max(0.5, float(noise))
    bright_core = _bright_core_profile_1d(img)[x0:x1]
    if bg_bright_core_profile is not None and len(bg_bright_core_profile) == width:
        bright_core = bright_core - bg_bright_core_profile[x0:x1]
    # Use the 25th percentile so a continuous bridge stays elevated across the neck,
    # whereas an isolated droplet with a clear oil gap drops close to zero.
    persistent_core = float(np.percentile(bright_core, 25))
    return persistent_core / noise_eff


def _neck_bounds(shape, left, right, side, cfg):
    height, width = shape
    span = float(max(height - 1, 1))
    if side == "right":
        a = right + cfg.neck_start_channel_heights * span
        b = right + cfg.neck_end_channel_heights * span
    else:
        a = left - cfg.neck_end_channel_heights * span
        b = left - cfg.neck_start_channel_heights * span
    if b <= 0 or a >= width - 1:
        return 0, 0
    return max(0, int(math.floor(a))), min(width, int(math.ceil(b)) + 1)


def _neck_metrics(
    gray: np.ndarray,
    cnn_prob_native: np.ndarray | None,
    left: float,
    right: float,
    *,
    side: str,
    cfg: SpecialCaseGateConfig,
    bg_bright_core_profile: np.ndarray | None = None,
    noise: float | None = None,
) -> tuple[float | None, float | None, float | None]:
    width = gray.shape[1]
    x0, x1 = _neck_bounds(gray.shape, left, right, side, cfg)
    if x1 - x0 < 3:
        return None, None, None

    min_cnn: float | None = None
    mean_cnn: float | None = None
    if cnn_prob_native is not None and len(cnn_prob_native) == width:
        seg = cnn_prob_native[x0:x1]
        if len(seg) > 0 and np.isfinite(seg).all():
            min_cnn = float(np.min(seg))
            mean_cnn = float(np.mean(seg))
    bright_snr = _centerline_bright_core_bridge_snr(
        gray, x0, x1, bg_bright_core_profile=bg_bright_core_profile, noise=noise
    )
    return min_cnn, mean_cnn, bright_snr


def _longest_oil_run(probability, bounds, ceiling):
    left, right = bounds
    region = probability[left:right]
    changes = np.diff(np.r_[False, region < ceiling, False].astype(np.int8))
    return int(max(np.flatnonzero(changes == -1) - np.flatnonzero(changes == 1), default=0))


def evaluate_special_case_gate(
    gray: np.ndarray,
    candidates: Sequence[dict[str, Any]],
    *,
    cnn_prob_native: np.ndarray | None = None,
    ignored_ranges: Sequence[Sequence[float]] = (),
    config: SpecialCaseGateConfig | None = None,
    background_gray: np.ndarray | None = None,
    resolve_ribbon_conflict: bool = False,
    foreground_background_gray: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate all candidates in a frame with dormant-by-default special-case routing.

    Args:
        gray: 2D rectified grayscale channel strip (native coordinates).
        candidates: Sequence of candidate dicts with at least ``interval: [a, b]``,
            and optional ``yolo_confidence``, ``cnn_body_probability``, ``cnn_agreement``.
        cnn_prob_native: Optional 1D CNN water-phase probability resampled to ``gray.shape[1]``.
        ignored_ranges: Explicit occluded/uncertain horizontal ranges on ``gray``.
        config: Frozen ``SpecialCaseGateConfig``.
        background_gray: Optional rolling temporal median empty-channel background strip
            (same shape as ``gray``) for pixel-exact flat-field subtraction and transient
            foreground verification at high aliased flow speeds.

    Returns:
        Dict with ``frame_phase_evidence``, ``unclosed_ribbons``, per-candidate
        ``decisions``, and frame-level summary counters.
    """
    if gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all():
        raise ValueError("Finite 2D grayscale channel strip is required")
    cfg = config or SpecialCaseGateConfig()
    height, width = gray.shape
    span = float(max(height - 1, 1))
    img_f32 = gray.astype(np.float32)
    noise = _robust_noise_scale(img_f32)
    cand_intervals = [row["interval"] for row in candidates]
    bg_profile, bg_baseline = _estimate_empty_channel_bright_core_baseline(
        img_f32,
        candidate_intervals=cand_intervals,
        cnn_prob_native=cnn_prob_native,
        background_gray=background_gray,
    )

    phase_ev = multiband_phase_evidence(gray, ignored_ranges=ignored_ranges)
    ribbons = unclosed_axial_ranges(gray)
    frame_low_snr = not bool(phase_ev.get("sufficient", False))

    decisions: list[CandidateSpecialCaseDecision] = []
    for row in candidates:
        left, right = float(row["interval"][0]), float(row["interval"][1])
        length = max(0.0, right - left)
        aspect = length / span
        triggers: list[str] = []

        # 1. Occlusion / explicit uncertain region / collapsed SNR
        base_status = interval_review_status([left, right], width, ignored_ranges)
        if base_status == "explicit_uncertain_or_occluded_region":
            triggers.append("explicit_occluded_region")
        if frame_low_snr:
            triggers.append("frame_low_phase_snr")

        # 2. Half-droplet / border truncation
        if base_status == "image_truncated" or left <= cfg.border_margin_px or right >= (width - 1 - cfg.border_margin_px):
            triggers.append("half_droplet_boundary")

        # 3. Unbroken filament / upstream continuous bridge
        overlaps_ribbon = any(
            min(right + 0.3 * span, rb[1]) > max(left - 0.3 * span, rb[0]) for rb in ribbons
        )
        if overlaps_ribbon:
            triggers.append("unclosed_axial_ribbon")

        sides = ("right",) if cfg.flow_direction == "right_to_left" else ("left",) if cfg.flow_direction == "left_to_right" else ("right", "left")
        best_min_cnn: float | None = None
        best_mean_cnn: float | None = None
        best_bright_snr: float | None = None
        oil_runs = []
        for side in sides:
            min_c, mean_c, b_snr = _neck_metrics(
                gray,
                cnn_prob_native,
                left,
                right,
                side=side,
                cfg=cfg,
                bg_bright_core_profile=bg_profile,
                noise=noise,
            )
            if min_c is not None and (best_min_cnn is None or min_c > best_min_cnn):
                best_min_cnn = min_c
                best_mean_cnn = mean_c
            if min_c is not None and cnn_prob_native is not None:
                bounds = _neck_bounds(gray.shape, left, right, side, cfg)
                oil_runs.append(_longest_oil_run(cnn_prob_native, bounds, cfg.soft_filament_cnn_gap_ceiling))
            if b_snr is not None and (best_bright_snr is None or b_snr > best_bright_snr):
                best_bright_snr = b_snr

        if best_min_cnn is not None and best_min_cnn >= cfg.filament_min_gap_cnn_prob:
            triggers.append("upstream_cnn_neck_continuous")
        if best_bright_snr is not None and best_bright_snr >= cfg.filament_min_bright_core_snr:
            triggers.append("upstream_bright_core_bridge_continuous")
        if aspect > cfg.max_clean_aspect_ratio:
            triggers.append("abnormal_elongation")

        # 4. Gray-zone weak YOLO or YOLO-vs-CNN disagreement
        yolo_conf = row.get("yolo_confidence")
        cnn_proposal = row.get("proposal_source") == "cnn"
        cnn_body = row.get("cnn_body_probability")
        cnn_agree = row.get("cnn_agreement")
        if yolo_conf is not None and float(yolo_conf) < cfg.primary_yolo_confidence:
            triggers.append("weak_yolo_confidence")
        if cnn_proposal:
            triggers.append("cnn_supplement")
        if cnn_body is not None and float(cnn_body) < cfg.min_cnn_body_probability:
            triggers.append("low_cnn_body_support")
        if cnn_agree is not None and float(cnn_agree) < cfg.min_cnn_agreement:
            triggers.append("yolo_cnn_disagreement")

        residual_background = foreground_background_gray if foreground_background_gray is not None else background_gray
        fg_snr = _foreground_residual_snr(img_f32, residual_background, left, right, noise)

        # Classify into explicit four-class taxonomy (+ clean bypass)
        ribbon_conflict = (
            resolve_ribbon_conflict and overlaps_ribbon and row.get("proposal_source") == "yolo"
            and cnn_agree is not None and cnn_agree >= 0.5
            and best_mean_cnn is not None and best_mean_cnn < cfg.soft_filament_cnn_gap_ceiling
            and best_bright_snr is not None and best_bright_snr <= 0
        )
        if ribbon_conflict:
            triggers.append("ribbon_conflicting_with_closed_body")
        has_hard_filament = (overlaps_ribbon and not ribbon_conflict) or any(
            t in triggers for t in ("upstream_cnn_neck_continuous", "abnormal_elongation")
        )
        has_bright_bridge = "upstream_bright_core_bridge_continuous" in triggers
        # If ONLY bright_core fired while CNN explicitly sees a clean oil gap (< 0.25),
        # keep it flagged as unbroken_filament (blocking blind bypass), but mark hard_filament=False
        # so Per-Chip AnomalyDINO's chip-specific neck model can arbitrate.
        if has_bright_bridge and not has_hard_filament:
            cnn_sees_clean_gap = best_min_cnn is not None and best_min_cnn < cfg.soft_filament_cnn_gap_ceiling
            hard_filament = not cnn_sees_clean_gap
        else:
            hard_filament = has_hard_filament

        has_physical_blocker = any(
            t in triggers
            for t in (
                "explicit_occluded_region",
                "frame_low_phase_snr",
                "half_droplet_boundary",
                "unclosed_axial_ribbon",
                "upstream_cnn_neck_continuous",
                "upstream_bright_core_bridge_continuous",
                "abnormal_elongation",
            )
        )
        # Bootstrap eligibility for Per-Chip AnomalyDINO cold-start: requires high-confidence YOLO
        # + clean physical topology (+ transient foreground residual if temporal background supplied),
        # deliberately NOT deadlocking when a domain-shifted CNN disagrees with YOLO.
        fg_ok = fg_snr is None or fg_snr >= cfg.min_bootstrap_foreground_snr
        yolo_primary_ok = not cnn_proposal and (yolo_conf is None or float(yolo_conf) >= cfg.primary_yolo_confidence)
        bootstrap_ok = (not has_physical_blocker) and yolo_primary_ok and fg_ok

        if any(t in triggers for t in ("explicit_occluded_region", "frame_low_phase_snr")):
            category = "occlusion_or_low_snr"
            invoke_deep = False
            size_ok = False
        elif "half_droplet_boundary" in triggers:
            category = "half_droplet"
            invoke_deep = False
            size_ok = False
        elif has_hard_filament or has_bright_bridge or ribbon_conflict:
            category = "unbroken_filament"
            invoke_deep = True
            size_ok = False
        elif any(t in triggers for t in ("weak_yolo_confidence", "cnn_supplement", "low_cnn_body_support", "yolo_cnn_disagreement")):
            category = "gray_zone_disputed"
            invoke_deep = True
            size_ok = False
        else:
            category = "clean_intact_droplet"
            invoke_deep = False
            size_ok = True

        decisions.append(
            CandidateSpecialCaseDecision(
                interval=(left, right),
                category=category,
                triggers=tuple(triggers),
                invoke_deep_reviewer=invoke_deep,
                size_feedback_eligible=size_ok,
                upstream_neck_min_cnn_prob=best_min_cnn,
                upstream_neck_mean_cnn_prob=best_mean_cnn,
                upstream_bright_core_snr=best_bright_snr,
                overlaps_unclosed_ribbon=overlaps_ribbon,
                aspect_ratio=float(aspect),
                hard_filament_evidence=hard_filament,
                bootstrap_eligible=bootstrap_ok,
                foreground_residual_snr=fg_snr,
                upstream_neck_oil_run_px=min(oil_runs) if len(oil_runs) == len(sides) else None,
            )
        )

    clean_intervals = [list(d.interval) for d in decisions if d.size_feedback_eligible]
    held_intervals = [list(d.interval) for d in decisions if not d.size_feedback_eligible]
    return {
        "frame_phase_evidence": phase_ev,
        "unclosed_ribbons": ribbons,
        "empty_channel_bright_core_baseline": bg_baseline,
        "decisions": [d.to_dict() for d in decisions],
        "clean_bypass_count": sum(1 for d in decisions if d.category == "clean_intact_droplet"),
        "deep_review_triggered_count": sum(1 for d in decisions if d.invoke_deep_reviewer),
        "bootstrap_eligible_count": sum(1 for d in decisions if d.bootstrap_eligible),
        "size_feedback_eligible_intervals": clean_intervals,
        "held_special_case_intervals": held_intervals,
        "category_counts": {
            cat: sum(1 for d in decisions if d.category == cat) for cat in sorted(FOUR_CLASS_CATEGORIES)
        },
    }


def generation_gate_evidence(gray, *, source_sha256, prepared=None, accepted_intervals=(),
                             flow_direction="right_to_left", min_upstream_ribbon_reach: float | None = None):
    """Bind native-frame gate evidence to the same candidates and image as measurement."""
    if min_upstream_ribbon_reach is not None and not 0 <= min_upstream_ribbon_reach <= 1:
        raise ValueError("Upstream ribbon reach threshold must be between zero and one")
    context = prepared or {}
    candidates = context.get("candidates", ())
    probability = context.get("normalized_cnn_probability")
    if probability is not None:
        probability = np.interp(np.arange(gray.shape[1]) * context["matrix"][0][0],
                                np.arange(len(probability)), probability)
    guard = evaluate_special_case_gate(gray, candidates, cnn_prob_native=probability,
                                       ignored_ranges=context.get("ignored_ranges", ()),
                                       config=SpecialCaseGateConfig(flow_direction=flow_direction))
    width = gray.shape[1]
    right_ribbons = [r for r in guard["unclosed_ribbons"]
                     if flow_direction != "left_to_right" and r[1] >= .92 * width]
    left_ribbons = [r for r in guard["unclosed_ribbons"]
                    if flow_direction != "right_to_left" and r[0] <= .08 * width]
    ribbons = [r for r in guard["unclosed_ribbons"] if r in right_ribbons or r in left_ribbons]
    reaches = [(width - left) / width for left, _ in right_ribbons]
    reaches.extend(right / width for _, right in left_ribbons)
    reach = max(reaches, default=None)
    sufficient = bool(guard["frame_phase_evidence"]["sufficient"])
    # Low phase evidence can also occur in an empty duct or on a continuous jet.
    # A collapsed intensity range is independent positive optical-fault evidence.
    optical_fault = float(np.ptp(gray)) < 3.
    static_artifact = any("explicit_occluded_region" in d["triggers"]
                          and candidates[i].get("yolo_confidence", 0.) >= .75
                          for i, d in enumerate(guard["decisions"]))
    elongated = [d for d in guard["decisions"] if d["hard_filament_evidence"] and d["aspect_ratio"] >= 4.]
    independent_filament = any(
        not any(min(d["interval"][1], right) > max(d["interval"][0], left) for left, right in ribbons)
        for d in elongated
    )
    filament = bool(ribbons) or bool(elongated)
    subthreshold = (filament and min_upstream_ribbon_reach is not None
                    and not independent_filament and (reach is None or reach < min_upstream_ribbon_reach))
    regime = ("occluded" if optical_fault else "unbroken_filament" if filament else
              "complete_droplet" if sufficient and len(accepted_intervals) else "undetermined")
    if subthreshold and not optical_fault:
        regime = "undetermined"
    return dict(regime_label=regime, optical_fault=optical_fault, static_artifact=static_artifact,
                upstream_ribbons=ribbons, upstream_ribbon_reach=reach, subthreshold_filament=subthreshold,
                hard_filament_evidence=independent_filament, flow_direction=flow_direction,
                rectified_width_px=width, rectified_height_px=gray.shape[0],
                candidate_decisions=[dict(interval=d["interval"], category=d["category"])
                                     for d in guard["decisions"]],
                phase_sufficient=sufficient, category_counts=guard["category_counts"],
                source_sha256=source_sha256)


def isolate_upstream_ribbon(guard: dict, measurement: dict, threshold: float) -> tuple[dict, tuple[int, ...] | None]:
    """Separate a local inlet neck from individually reviewed downstream droplets."""
    if guard.get("optical_fault") is True or guard.get("regime_label") == "occluded":
        return guard, None
    reach = guard.get("upstream_ribbon_reach")
    if guard.get("hard_filament_evidence") is True or (
        type(reach) in (int, float) and threshold <= reach <= 1
    ):
        return dict(guard, regime_label="unbroken_filament", unbroken_filament=True,
                    subthreshold_filament=False), None
    if not (guard.get("regime_label") == "unbroken_filament" or guard.get("unbroken_filament") is True
            or guard.get("subthreshold_filament") is True or guard.get("upstream_ribbons")):
        return guard, None
    local = dict(guard, regime_label="undetermined", unbroken_filament=False, subthreshold_filament=True)
    width = measurement.get("rectified_width_px")
    height = measurement.get("rectified_height_px")
    direction = guard.get("flow_direction")
    if (guard.get("optical_fault") is not False or guard.get("static_artifact") is not False
            or guard.get("phase_sufficient") is not True or type(reach) not in (int, float)
            or not 0 <= reach < threshold or direction not in {"right_to_left", "left_to_right"}
            or type(width) is not int or type(height) is not int or min(width, height) < 2
            or (width, height) != (guard.get("rectified_width_px"), guard.get("rectified_height_px"))):
        return local, ()

    def valid_interval(pair, *, stop):
        return (isinstance(pair, (list, tuple)) and len(pair) == 2
                and all(type(x) in (int, float) for x in pair) and 0 <= pair[0] < pair[1] <= stop)

    ribbons = guard.get("upstream_ribbons")
    intervals = measurement.get("plug_intervals_view_px")
    flags = measurement.get("complete_plug_flags")
    decisions = guard.get("candidate_decisions")
    lengths = measurement.get("plug_lengths_px") or measurement.get("plug_lengths_um") or ()
    if (not isinstance(ribbons, (list, tuple)) or not ribbons
            or not all(valid_interval(r, stop=width) for r in ribbons)
            or not isinstance(intervals, (list, tuple)) or not isinstance(flags, (list, tuple))
            or len(intervals) != len(flags) or len(intervals) != len(lengths)
            or not all(valid_interval(iv, stop=width - 1) for iv in intervals)
            or not isinstance(decisions, (list, tuple))
            or any(not isinstance(d, dict) or d.get("category") not in FOUR_CLASS_CATEGORIES
                   or not valid_interval(d.get("interval"), stop=width) for d in decisions)):
        return local, ()
    right_to_left = direction == "right_to_left"
    if right_to_left:
        boundary = min(left for left, _ in ribbons)
        actual_reach = (width - boundary) / width
    else:
        boundary = max(right for _, right in ribbons)
        actual_reach = boundary / width
    if actual_reach >= threshold:
        return dict(guard, regime_label="unbroken_filament", unbroken_filament=True,
                    upstream_ribbon_reach=actual_reach, subthreshold_filament=False), None
    rejected_categories = {"unbroken_filament", "half_droplet", "occlusion_or_low_snr"}
    selected = []
    upstream_count = 0
    for index, ((left, right), full) in enumerate(zip(intervals, flags, strict=True)):
        gap = boundary - right if right_to_left else left - boundary
        if gap < .5 * height:
            upstream_count += 1
        elif full is True:
            categories = {d["category"] for d in decisions
                          if min(right, d["interval"][1]) > max(left, d["interval"][0])}
            if categories and categories.isdisjoint(rejected_categories):
                selected.append(index)
    local.update(excluded_upstream_plug_count=upstream_count, isolated_downstream_plug_count=len(selected),
                 coexisting_subthreshold_ribbon=bool(selected))
    if selected:
        local.update(regime_label="complete_droplet", subthreshold_filament=False)
    return local, tuple(selected)
