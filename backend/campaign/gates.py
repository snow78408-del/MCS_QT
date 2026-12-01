"""Pre-registered statistical, geometric, and safety gates for campaign runs."""
from __future__ import annotations

import math
from statistics import median
from typing import Any, Sequence

import numpy as np

from .models import WindowObservation


def check_span_feasibility(
    d_min_um: float,
    d_max_um: float,
    *,
    tolerance_um: float,
    window_sigma_um: float,
    upper_margin_um: float = 0.25,
) -> dict[str, Any]:
    """Verify D_max - D_min >= 2*eps + 2*sigma_win + upper_margin before paired trials."""
    if d_max_um < d_min_um:
        raise ValueError("d_max_um must be >= d_min_um")
    if tolerance_um <= 0.0 or window_sigma_um < 0.0 or upper_margin_um < 0.0:
        raise ValueError("tolerance_um must be positive and margins non-negative")
    span = d_max_um - d_min_um
    out_of_band_margin = 2.0 * window_sigma_um
    required_span = 2.0 * tolerance_um + out_of_band_margin + upper_margin_um
    feasible = span >= required_span
    safe_target_low = d_min_um + tolerance_um
    safe_target_high = d_max_um - tolerance_um - upper_margin_um
    return {
        "observed_span_um": float(span),
        "required_span_um": float(required_span),
        "two_epsilon_um": float(2.0 * tolerance_um),
        "out_of_band_margin_um": float(out_of_band_margin),
        "upper_margin_um": float(upper_margin_um),
        "feasible": bool(feasible),
        "safe_target_interval_um": (
            [float(safe_target_low), float(safe_target_high)]
            if safe_target_high >= safe_target_low
            else None
        ),
    }


def check_baseline_ready(
    windows: Sequence[WindowObservation],
    *,
    required_windows: int = 6,
    min_coverage: float = 0.9,
    reference_um: float | None = None,
    max_drift_um: float | None = None,
) -> dict[str, Any]:
    """Verify baseline steadiness, optical coverage, and cross-arm drift budget."""
    tail = list(windows[-required_windows:])
    if len(tail) < required_windows:
        return {
            "ready": False,
            "reason": "insufficient_baseline_windows",
            "valid_windows": sum(1 for w in tail if w.is_valid(min_coverage)),
            "required_windows": required_windows,
            "baseline_median_um": None,
            "drift_um": None,
        }
    valid_centers = [float(w.center_um) for w in tail if w.is_valid(min_coverage) and w.center_um is not None]
    if len(valid_centers) < required_windows:
        return {
            "ready": False,
            "reason": "baseline_coverage_below_threshold",
            "valid_windows": len(valid_centers),
            "required_windows": required_windows,
            "baseline_median_um": float(median(valid_centers)) if valid_centers else None,
            "drift_um": None,
        }
    center = float(median(valid_centers))
    spread = float(max(valid_centers) - min(valid_centers))
    drift = None if reference_um is None else abs(center - reference_um)
    if drift is not None and max_drift_um is not None and drift > max_drift_um:
        return {
            "ready": False,
            "reason": "baseline_drift_exceeded",
            "valid_windows": len(valid_centers),
            "required_windows": required_windows,
            "baseline_median_um": center,
            "window_spread_um": spread,
            "drift_um": float(drift),
            "max_drift_um": float(max_drift_um),
        }
    return {
        "ready": True,
        "reason": "ok",
        "valid_windows": len(valid_centers),
        "required_windows": required_windows,
        "baseline_median_um": center,
        "window_spread_um": spread,
        "drift_um": None if drift is None else float(drift),
    }


def evaluate_hold_qualification(
    windows: Sequence[WindowObservation],
    *,
    target_um: float,
    tolerance_um: float,
    required_windows: int = 6,
    min_coverage: float = 0.9,
) -> dict[str, Any]:
    """Evaluate contiguous hold qualification (never dropping invalid windows from denominator)."""
    if required_windows < 1:
        raise ValueError("required_windows must be >= 1")
    total = len(windows)
    first_hold_end_index: int | None = None
    streak = 0
    for idx, win in enumerate(windows):
        in_band = (
            win.is_valid(min_coverage)
            and win.center_um is not None
            and abs(win.center_um - target_um) <= tolerance_um
        )
        if in_band:
            streak += 1
            if streak >= required_windows and first_hold_end_index is None:
                first_hold_end_index = idx
        else:
            streak = 0

    qualified = first_hold_end_index is not None
    if qualified and first_hold_end_index is not None:
        hold_slice = list(windows[first_hold_end_index - required_windows + 1 : first_hold_end_index + 1])
    else:
        hold_slice = list(windows[-required_windows:])

    valid_centers = [float(w.center_um) for w in hold_slice if w.is_valid(min_coverage) and w.center_um is not None]
    in_band_count = sum(1 for c in valid_centers if abs(c - target_um) <= tolerance_um)
    rmse: float | None = None
    mad: float | None = None
    if valid_centers:
        arr = np.asarray(valid_centers, dtype=np.float64)
        rmse = float(np.sqrt(np.mean((arr - target_um) ** 2)))
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med)))

    return {
        "qualified": qualified,
        "first_hold_end_index": first_hold_end_index,
        "assessed_windows": len(hold_slice),
        "total_windows": total,
        "valid_windows": len(valid_centers),
        "in_band_windows": in_band_count,
        "hold_rmse_um": rmse,
        "hold_mad_um": mad,
        "hold_median_um": float(median(valid_centers)) if valid_centers else None,
        "hold_range_um": [float(min(valid_centers)), float(max(valid_centers))] if valid_centers else None,
    }


def compare_paired_win_ratio(
    arm_a_name: str,
    arm_a: dict[str, Any],
    arm_b_name: str,
    arm_b: dict[str, Any],
    *,
    time_threshold_s: float = 20.0,
    ratio_threshold: float = 0.10,
) -> dict[str, Any]:
    """Hierarchical paired comparison aligned with AGENTS.md 2026-11-28 priorities.

    Tier 1: Active arrival + contiguous hold success
    Tier 2: Fewer confirmed restarts / feedback corrections
    Tier 3: Shorter time to first confirmed hold (difference > time_threshold_s)
    Tier 4: Lower final Q1/Q2 ratio (difference > ratio_threshold)
    """
    a_ok = bool(arm_a.get("achieved_and_held", False))
    b_ok = bool(arm_b.get("achieved_and_held", False))
    if a_ok != b_ok:
        winner = arm_a_name if a_ok else arm_b_name
        return {"winner": winner, "decided_at_tier": 1, "criterion": "achieved_and_held"}
    if not a_ok and not b_ok:
        return {"winner": "tie", "decided_at_tier": 1, "criterion": "both_failed"}

    a_actions = int(arm_a.get("confirmed_restarts", 0))
    b_actions = int(arm_b.get("confirmed_restarts", 0))
    if a_actions != b_actions:
        winner = arm_a_name if a_actions < b_actions else arm_b_name
        return {
            "winner": winner,
            "decided_at_tier": 2,
            "criterion": "confirmed_restarts",
            "delta": b_actions - a_actions,
        }

    a_time = arm_a.get("time_to_confirmed_hold_s")
    b_time = arm_b.get("time_to_confirmed_hold_s")
    if a_time is not None and b_time is not None and abs(float(a_time) - float(b_time)) > time_threshold_s:
        winner = arm_a_name if float(a_time) < float(b_time) else arm_b_name
        return {
            "winner": winner,
            "decided_at_tier": 3,
            "criterion": "time_to_confirmed_hold_s",
            "delta_s": float(b_time) - float(a_time),
        }

    a_ratio = arm_a.get("final_q1_q2_ratio")
    b_ratio = arm_b.get("final_q1_q2_ratio")
    if a_ratio is not None and b_ratio is not None and abs(float(a_ratio) - float(b_ratio)) > ratio_threshold:
        winner = arm_a_name if float(a_ratio) < float(b_ratio) else arm_b_name
        return {
            "winner": winner,
            "decided_at_tier": 4,
            "criterion": "final_q1_q2_ratio",
            "delta_ratio": float(b_ratio) - float(a_ratio),
        }

    return {"winner": "tie", "decided_at_tier": 0, "criterion": "equivalent"}
