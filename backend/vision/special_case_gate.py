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
    # Continuous bright-core cylindrical-lens bridge threshold (center - flank in robust noise units).
    # In bright-field microfluidics, a continuous water filament acts as a cylindrical lens:
    # bright axial core flanked by dark oil-water walls (positive center - flank SNR).
    filament_min_bright_core_snr: float = 4.5
    # Flow direction determines which side is upstream:
    # "right_to_left" -> upstream is > right; "left_to_right" -> upstream is < left; "auto" -> check both flanks.
    flow_direction: str = "right_to_left"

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

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["interval"] = list(self.interval)
        payload["triggers"] = list(self.triggers)
        return payload


def _centerline_bright_core_bridge_snr(gray: np.ndarray, start_x: int, stop_x: int) -> float | None:
    """Measure persistent bright-core cylindrical-lens bridge along channel centerline vs dark flanks.

    In bright-field water-in-oil channels, a continuous water thread refracts light
    into a bright central band bordered by dark meniscus walls, yielding strongly
    positive ``center_band - flank_ref`` across the upstream neck strip. An isolated
    droplet with a clean upstream oil gap exhibits low or near-zero contrast.
    """
    height, width = gray.shape
    x0 = max(0, min(width, start_x))
    x1 = max(0, min(width, stop_x))
    if x1 - x0 < 3 or height < 8:
        return None
    img = gray.astype(np.float32)
    smooth = cv2.GaussianBlur(img, (0, 0), 0.7)
    residual = img - smooth
    noise = max(0.5, float(1.4826 * np.median(np.abs(residual - np.median(residual)))))

    top_band = np.mean(img[max(1, int(height * 0.12)) : max(2, int(height * 0.28)), x0:x1], axis=0)
    bot_band = np.mean(img[min(height - 2, int(height * 0.72)) : min(height - 1, int(height * 0.88)), x0:x1], axis=0)
    center_band = np.mean(img[int(height * 0.35) : max(int(height * 0.35) + 1, int(height * 0.65)), x0:x1], axis=0)
    flank_ref = 0.5 * (top_band + bot_band)
    bright_core = center_band - flank_ref  # positive when bright water core is flanked by dark walls
    # Use the 25th percentile so a continuous bridge stays elevated across the neck,
    # whereas an isolated droplet with a clear oil gap drops close to zero.
    persistent_core = float(np.percentile(bright_core, 25))
    return persistent_core / noise


def _neck_metrics(
    gray: np.ndarray,
    cnn_prob_native: np.ndarray | None,
    left: float,
    right: float,
    *,
    side: str,
    cfg: SpecialCaseGateConfig,
) -> tuple[float | None, float | None, float | None]:
    height, width = gray.shape
    span = float(max(height - 1, 1))
    if side == "right":
        a = right + cfg.neck_start_channel_heights * span
        b = right + cfg.neck_end_channel_heights * span
    else:
        a = left - cfg.neck_end_channel_heights * span
        b = left - cfg.neck_start_channel_heights * span
    if b <= 0 or a >= width - 1:
        return None, None, None
    x0 = max(0, int(math.floor(a)))
    x1 = min(width, int(math.ceil(b)) + 1)
    if x1 - x0 < 3:
        return None, None, None

    min_cnn: float | None = None
    mean_cnn: float | None = None
    if cnn_prob_native is not None and len(cnn_prob_native) == width:
        seg = cnn_prob_native[x0:x1]
        if len(seg) > 0 and np.isfinite(seg).all():
            min_cnn = float(np.min(seg))
            mean_cnn = float(np.mean(seg))
    bright_snr = _centerline_bright_core_bridge_snr(gray, x0, x1)
    return min_cnn, mean_cnn, bright_snr


def evaluate_special_case_gate(
    gray: np.ndarray,
    candidates: Sequence[dict[str, Any]],
    *,
    cnn_prob_native: np.ndarray | None = None,
    ignored_ranges: Sequence[Sequence[float]] = (),
    config: SpecialCaseGateConfig | None = None,
) -> dict[str, Any]:
    """Evaluate all candidates in a frame with dormant-by-default special-case routing.

    Args:
        gray: 2D rectified grayscale channel strip (native coordinates).
        candidates: Sequence of candidate dicts with at least ``interval: [a, b]``,
            and optional ``yolo_confidence``, ``cnn_body_probability``, ``cnn_agreement``.
        cnn_prob_native: Optional 1D CNN water-phase probability resampled to ``gray.shape[1]``.
        ignored_ranges: Explicit occluded/uncertain horizontal ranges on ``gray``.
        config: Frozen ``SpecialCaseGateConfig``.

    Returns:
        Dict with ``frame_phase_evidence``, ``unclosed_ribbons``, per-candidate
        ``decisions``, and frame-level summary counters (``clean_bypass_count``,
        ``deep_review_triggered_count``, ``size_feedback_eligible_intervals``,
        ``held_special_case_intervals``).
    """
    if gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all():
        raise ValueError("Finite 2D grayscale channel strip is required")
    cfg = config or SpecialCaseGateConfig()
    height, width = gray.shape
    span = float(max(height - 1, 1))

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
        for side in sides:
            min_c, mean_c, b_snr = _neck_metrics(gray, cnn_prob_native, left, right, side=side, cfg=cfg)
            if min_c is not None and (best_min_cnn is None or min_c > best_min_cnn):
                best_min_cnn = min_c
                best_mean_cnn = mean_c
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
        cnn_body = row.get("cnn_body_probability")
        cnn_agree = row.get("cnn_agreement")
        if yolo_conf is not None and float(yolo_conf) < cfg.primary_yolo_confidence:
            triggers.append("weak_yolo_confidence")
        if cnn_body is not None and float(cnn_body) < cfg.min_cnn_body_probability:
            triggers.append("low_cnn_body_support")
        if cnn_agree is not None and float(cnn_agree) < cfg.min_cnn_agreement:
            triggers.append("yolo_cnn_disagreement")

        # Classify into explicit four-class taxonomy (+ clean bypass)
        if any(t in triggers for t in ("explicit_occluded_region", "frame_low_phase_snr")):
            category = "occlusion_or_low_snr"
            invoke_deep = False
            size_ok = False
        elif "half_droplet_boundary" in triggers:
            category = "half_droplet"
            invoke_deep = False
            size_ok = False
        elif any(t in triggers for t in ("unclosed_axial_ribbon", "upstream_cnn_neck_continuous", "upstream_bright_core_bridge_continuous", "abnormal_elongation")):
            category = "unbroken_filament"
            invoke_deep = True
            size_ok = False
        elif any(t in triggers for t in ("weak_yolo_confidence", "low_cnn_body_support", "yolo_cnn_disagreement")):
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
            )
        )

    clean_intervals = [list(d.interval) for d in decisions if d.size_feedback_eligible]
    held_intervals = [list(d.interval) for d in decisions if not d.size_feedback_eligible]
    return {
        "frame_phase_evidence": phase_ev,
        "unclosed_ribbons": ribbons,
        "decisions": [d.to_dict() for d in decisions],
        "clean_bypass_count": sum(1 for d in decisions if d.category == "clean_intact_droplet"),
        "deep_review_triggered_count": sum(1 for d in decisions if d.invoke_deep_reviewer),
        "size_feedback_eligible_intervals": clean_intervals,
        "held_special_case_intervals": held_intervals,
        "category_counts": {
            cat: sum(1 for d in decisions if d.category == cat) for cat in sorted(FOUR_CLASS_CATEGORIES)
        },
    }
