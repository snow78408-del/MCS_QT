"""Reusable diagnostics for Chapter 2 recognition ablation and metrology gating.

All functions are pure, deterministic, and hardware-free so they can be shared
across offline benchmark scripts, tests, and paper verification pipelines.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class MatchedDropletPair:
    """Ground-truth vs predicted axial endpoints (px) for one matched droplet."""

    gt_left_px: float
    gt_right_px: float
    pred_left_px: float
    pred_right_px: float
    baseline_pred_left_px: float | None = None
    baseline_pred_right_px: float | None = None


def signed_endpoint_error_summary(pairs: Sequence[MatchedDropletPair]) -> dict[str, Any]:
    """Decompose endpoint error into signed bias, scatter, P95, and win/loss."""
    if not pairs:
        return {
            "count": 0,
            "left_bias_px": None,
            "right_bias_px": None,
            "length_bias_px": None,
            "length_std_px": None,
            "endpoint_mae_px": None,
            "length_rel_median": None,
            "length_rel_p95": None,
            "paired_improved": 0,
            "paired_worsened": 0,
            "paired_tied": 0,
        }

    left_err = np.asarray([p.pred_left_px - p.gt_left_px for p in pairs], dtype=np.float64)
    right_err = np.asarray([p.pred_right_px - p.gt_right_px for p in pairs], dtype=np.float64)
    gt_len = np.asarray([p.gt_right_px - p.gt_left_px for p in pairs], dtype=np.float64)
    pred_len = np.asarray([p.pred_right_px - p.pred_left_px for p in pairs], dtype=np.float64)
    if np.any(gt_len <= 0.0):
        raise ValueError("Ground-truth droplet length must be positive")
    len_err = pred_len - gt_len
    rel_err = np.abs(len_err) / gt_len
    endpoint_abs = np.concatenate([np.abs(left_err), np.abs(right_err)])

    improved = 0
    worsened = 0
    tied = 0
    for p in pairs:
        if p.baseline_pred_left_px is None or p.baseline_pred_right_px is None:
            continue
        gt_l = p.gt_right_px - p.gt_left_px
        cur_abs = abs((p.pred_right_px - p.pred_left_px) - gt_l)
        base_abs = abs((p.baseline_pred_right_px - p.baseline_pred_left_px) - gt_l)
        if math.isclose(cur_abs, base_abs, abs_tol=1e-9):
            tied += 1
        elif cur_abs < base_abs:
            improved += 1
        else:
            worsened += 1

    return {
        "count": int(len(pairs)),
        "left_bias_px": float(np.mean(left_err)),
        "right_bias_px": float(np.mean(right_err)),
        "length_bias_px": float(np.mean(len_err)),
        "length_std_px": float(np.std(len_err, ddof=1)) if len(len_err) > 1 else 0.0,
        "endpoint_mae_px": float(np.mean(endpoint_abs)),
        "length_rel_median": float(np.median(rel_err)),
        "length_rel_p95": float(np.percentile(rel_err, 95)),
        "paired_improved": improved,
        "paired_worsened": worsened,
        "paired_tied": tied,
    }


def frame_feedback_contamination_summary(
    frame_records: Sequence[dict[str, Any]],
    *,
    feedback_tolerance_um: float,
) -> dict[str, Any]:
    """Compute candidate-level AND frame-level net review impact.

    Each frame record expects:
      - ``non_complete_candidates`` (int): labeled filament/half-droplet/occluded candidates
      - ``non_complete_submitted`` (int): how many entered size feedback
      - ``complete_candidates`` (int): labeled true complete-droplet candidates
      - ``complete_rejected`` (int): how many were falsely rejected
      - ``feedback_emitted`` (bool): whether frame emitted an automatic feedback value
      - ``feedback_abs_error_um`` (float | None): frame feedback error vs manual complete-droplet mean
    """
    if feedback_tolerance_um <= 0.0 or not math.isfinite(feedback_tolerance_um):
        raise ValueError("feedback_tolerance_um must be finite and positive")
    total_frames = len(frame_records)
    non_complete_total = sum(int(r.get("non_complete_candidates", 0)) for r in frame_records)
    non_complete_submitted = sum(int(r.get("non_complete_submitted", 0)) for r in frame_records)
    complete_total = sum(int(r.get("complete_candidates", 0)) for r in frame_records)
    complete_rejected = sum(int(r.get("complete_rejected", 0)) for r in frame_records)

    contaminated_frames = sum(
        1 for r in frame_records if bool(r.get("feedback_emitted")) and int(r.get("non_complete_submitted", 0)) > 0
    )
    emitted_frames = sum(1 for r in frame_records if bool(r.get("feedback_emitted")))
    qualified_in_tol_frames = sum(
        1
        for r in frame_records
        if bool(r.get("feedback_emitted"))
        and int(r.get("non_complete_submitted", 0)) == 0
        and r.get("feedback_abs_error_um") is not None
        and float(r["feedback_abs_error_um"]) <= feedback_tolerance_um
    )

    err_per_100 = (100.0 * non_complete_submitted / non_complete_total) if non_complete_total > 0 else None
    zero_event_upper_95_per_100 = (
        (300.0 / non_complete_total) if (non_complete_total > 0 and non_complete_submitted == 0) else None
    )
    complete_reject_rate = (complete_rejected / complete_total) if complete_total > 0 else None

    return {
        "total_frames": total_frames,
        "non_complete_candidates": non_complete_total,
        "non_complete_submitted": non_complete_submitted,
        "submitted_per_100_non_complete": err_per_100,
        "zero_event_95pct_upper_per_100": zero_event_upper_95_per_100,
        "complete_candidates": complete_total,
        "complete_rejected": complete_rejected,
        "complete_reject_rate": complete_reject_rate,
        "false_candidate_feedback_frames": contaminated_frames,
        "feedback_coverage_rate": (emitted_frames / total_frames) if total_frames > 0 else 0.0,
        "qualified_clean_feedback_rate": (qualified_in_tol_frames / total_frames) if total_frames > 0 else 0.0,
    }


def decompose_window_variance(
    auto_windows_um: Sequence[float],
    manual_windows_um: Sequence[float],
    *,
    target_tolerance_um: float,
) -> dict[str, Any]:
    """Decompose auto window variance WITH explicit covariance between measurement error and true size.

    Exact identity:
      Var(auto) = Var(auto - manual) + Var(manual) + 2 * Cov(auto - manual, manual).
    Reports both the exact observed scatter (``sigma_auto_observed_um``) and the
    zero-covariance quadrature bound (``sigma_quadrature_independent_um``), flagging
    strong correlation so correlated errors cannot silently distort tolerance sizing.
    """
    if len(auto_windows_um) != len(manual_windows_um) or len(auto_windows_um) < 2:
        raise ValueError("At least 2 matched auto/manual windows are required")
    if target_tolerance_um <= 0.0 or not math.isfinite(target_tolerance_um):
        raise ValueError("target_tolerance_um must be finite and positive")

    auto = np.asarray(auto_windows_um, dtype=np.float64)
    manual = np.asarray(manual_windows_um, dtype=np.float64)
    meas_diff = auto - manual
    alg_bias = float(np.mean(meas_diff))
    sigma_meas = float(np.std(meas_diff, ddof=1))
    sigma_drop = float(np.std(manual, ddof=1))
    sigma_auto = float(np.std(auto, ddof=1))
    cov_matrix = np.cov(meas_diff, manual, ddof=1)
    cov_meas_drop = float(cov_matrix[0, 1])
    denom = sigma_meas * sigma_drop
    corr_meas_drop = float(cov_meas_drop / denom) if denom > 1e-12 else 0.0
    sigma_quadrature = float(math.hypot(sigma_meas, sigma_drop))
    three_sigma_observed = 3.0 * sigma_auto
    three_sigma_independent = 3.0 * sigma_quadrature
    cov_warning = abs(corr_meas_drop) > 0.30
    dominant = "measurement_noise" if sigma_meas >= sigma_drop else "droplet_fluctuation"

    return {
        "window_count": int(len(auto)),
        "algorithm_bias_um": alg_bias,
        "sigma_meas_um": sigma_meas,
        "sigma_drop_um": sigma_drop,
        "sigma_auto_observed_um": sigma_auto,
        "cov_meas_drop_um2": cov_meas_drop,
        "corr_meas_drop": corr_meas_drop,
        "covariance_warning": bool(cov_warning),
        "sigma_quadrature_independent_um": sigma_quadrature,
        "three_sigma_observed_um": three_sigma_observed,
        "three_sigma_independent_um": three_sigma_independent,
        "target_tolerance_um": float(target_tolerance_um),
        "feasible_at_3sigma_observed": bool(three_sigma_observed <= target_tolerance_um),
        "feasible_at_3sigma_independent": bool(three_sigma_independent <= target_tolerance_um),
        "dominant_scatter_source": dominant,
    }
