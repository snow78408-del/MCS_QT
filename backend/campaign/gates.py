"""Pre-registered statistical, geometric, and safety gates for campaign runs."""
from __future__ import annotations

import math
from statistics import median
from typing import Any, Sequence

import numpy as np

from .models import FlowPair, WindowObservation


def _windows_contiguous(
    prev: WindowObservation,
    cur: WindowObservation,
    *,
    max_gap_s: float = 1.0,
    flow_tol_ul_min: float = 0.05,
) -> bool:
    if cur.epoch != prev.epoch:
        return False
    if cur.window_index != prev.window_index + 1:
        return False
    gap = cur.source_start_s - prev.source_end_s
    if gap < -1e-6 or gap > max_gap_s:
        return False
    if prev.flow_readback is not None and cur.flow_readback is not None:
        if not prev.flow_readback.matches(cur.flow_readback, tol_ul_min=flow_tol_ul_min):
            return False
    return True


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


def check_steady_windows(
    windows: Sequence[WindowObservation],
    *,
    expected_flow: FlowPair | None = None,
    min_coverage: float = 0.9,
    max_spread_um: float = 1.50,
    max_trend_um: float = 1.00,
    max_gap_s: float = 1.0,
    flow_tol_ul_min: float = 0.05,
) -> dict[str, Any]:
    """Audit steadiness under identical flow, contiguous epoch/time, spread, and drift caps."""
    seq = list(windows)
    if not seq:
        return {
            "steady": False,
            "status": "stability_unconfirmed_no_windows",
            "valid_windows": 0,
            "total_windows": 0,
            "median_um": None,
            "spread_um": None,
            "trend_um": None,
            "regime_counts": {},
        }
    regime_counts: dict[str, int] = {}
    for w in seq:
        regime_counts[w.regime_label] = regime_counts.get(w.regime_label, 0) + 1

    valid = [w for w in seq if w.is_valid(min_coverage) and w.center_um is not None]
    centers = [float(w.center_um) for w in valid if w.center_um is not None]
    med = float(median(centers)) if centers else None
    spread = float(max(centers) - min(centers)) if len(centers) >= 2 else (0.0 if centers else None)
    trend: float | None = None
    if len(centers) >= 2:
        half = max(1, len(centers) // 2)
        trend = float(abs(median(centers[-half:]) - median(centers[:half])))

    # Priority 1: Non-droplet observed regimes vs low-coverage unresolved measurement.
    if len(valid) < len(seq):
        non_complete = [w.regime_label for w in seq if w.regime_label != "complete_droplet"]
        if non_complete:
            dominant = max(set(non_complete), key=non_complete.count)
            status = f"regime_{dominant}"
        else:
            status = "stability_unconfirmed_low_coverage"
        return {
            "steady": False,
            "status": status,
            "valid_windows": len(valid),
            "total_windows": len(seq),
            "median_um": med,
            "spread_um": spread,
            "trend_um": trend,
            "regime_counts": regime_counts,
        }

    # Priority 2: Contiguous epoch, window index, timestamp, and flow readback match.
    if expected_flow is not None:
        for w in seq:
            if w.flow_readback is not None and not w.flow_readback.matches(expected_flow, tol_ul_min=flow_tol_ul_min):
                return {
                    "steady": False,
                    "status": "flow_readback_mismatch",
                    "valid_windows": len(valid),
                    "total_windows": len(seq),
                    "median_um": med,
                    "spread_um": spread,
                    "trend_um": trend,
                    "regime_counts": regime_counts,
                }
    for prev, cur in zip(seq, seq[1:]):
        if not _windows_contiguous(prev, cur, max_gap_s=max_gap_s, flow_tol_ul_min=flow_tol_ul_min):
            return {
                "steady": False,
                "status": "window_discontinuity",
                "valid_windows": len(valid),
                "total_windows": len(seq),
                "median_um": med,
                "spread_um": spread,
                "trend_um": trend,
                "regime_counts": regime_counts,
            }

    # Priority 3: Dispersion & drift bounds (AGENTS.md: size_variation_unstable).
    if (spread is not None and spread > max_spread_um) or (trend is not None and trend > max_trend_um):
        return {
            "steady": False,
            "status": "size_variation_unstable",
            "valid_windows": len(valid),
            "total_windows": len(seq),
            "median_um": med,
            "spread_um": spread,
            "trend_um": trend,
            "regime_counts": regime_counts,
        }

    return {
        "steady": True,
        "status": "admitted_steady",
        "valid_windows": len(valid),
        "total_windows": len(seq),
        "median_um": med,
        "spread_um": spread,
        "trend_um": trend,
        "regime_counts": regime_counts,
    }


def check_baseline_ready(
    windows: Sequence[WindowObservation],
    *,
    required_windows: int = 6,
    min_coverage: float = 0.9,
    expected_flow: FlowPair | None = None,
    reference_um: float | None = None,
    max_drift_um: float | None = None,
    max_spread_um: float = 1.50,
    max_trend_um: float = 1.00,
    max_gap_s: float = 1.0,
) -> dict[str, Any]:
    """Verify baseline steadiness, identical flow, contiguity, and cross-arm drift."""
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
    steady = check_steady_windows(
        tail,
        expected_flow=expected_flow,
        min_coverage=min_coverage,
        max_spread_um=max_spread_um,
        max_trend_um=max_trend_um,
        max_gap_s=max_gap_s,
    )
    if not steady["steady"]:
        return {
            "ready": False,
            "reason": steady["status"],
            "valid_windows": steady["valid_windows"],
            "required_windows": required_windows,
            "baseline_median_um": steady["median_um"],
            "window_spread_um": steady["spread_um"],
            "window_trend_um": steady["trend_um"],
            "drift_um": None,
        }
    center = float(steady["median_um"])
    drift = None if reference_um is None else abs(center - reference_um)
    if drift is not None and max_drift_um is not None and drift > max_drift_um:
        return {
            "ready": False,
            "reason": "baseline_drift_exceeded",
            "valid_windows": steady["valid_windows"],
            "required_windows": required_windows,
            "baseline_median_um": center,
            "window_spread_um": steady["spread_um"],
            "window_trend_um": steady["trend_um"],
            "drift_um": float(drift),
            "max_drift_um": float(max_drift_um),
        }
    return {
        "ready": True,
        "reason": "ok",
        "valid_windows": steady["valid_windows"],
        "required_windows": required_windows,
        "baseline_median_um": center,
        "window_spread_um": steady["spread_um"],
        "window_trend_um": steady["trend_um"],
        "drift_um": None if drift is None else float(drift),
    }


def evaluate_hold_qualification(
    windows: Sequence[WindowObservation],
    *,
    target_um: float,
    tolerance_um: float,
    required_windows: int = 6,
    min_coverage: float = 0.9,
    max_gap_s: float = 1.0,
    flow_tol_ul_min: float = 0.05,
) -> dict[str, Any]:
    """Evaluate strictly contiguous same-epoch, same-flow, accepted-quality hold windows."""
    if required_windows < 1:
        raise ValueError("required_windows must be >= 1")
    total = len(windows)
    first_hold_end_index: int | None = None
    streak = 0
    prev_win: WindowObservation | None = None

    for idx, win in enumerate(windows):
        in_band = (
            win.is_valid(min_coverage)
            and win.center_um is not None
            and abs(win.center_um - target_um) <= tolerance_um
        )
        if not in_band:
            streak = 0
            prev_win = None
            continue
        if prev_win is not None and _windows_contiguous(
            prev_win, win, max_gap_s=max_gap_s, flow_tol_ul_min=flow_tol_ul_min
        ):
            streak += 1
        else:
            streak = 1
        prev_win = win
        if streak >= required_windows and first_hold_end_index is None:
            first_hold_end_index = idx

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
    chapter3: bool = False,
) -> dict[str, Any]:
    """Hierarchical paired comparison aligned with AGENTS.md 2026-11-28 priorities."""
    a_entered = bool(arm_a.get("entered_closed_loop", True))
    b_entered = bool(arm_b.get("entered_closed_loop", True))
    if not (a_entered and b_entered):
        return {
            "winner": "incomparable",
            "decided_at_tier": 0,
            "criterion": "baseline_or_reset_mismatch",
        }

    success_key = "active_arrival_proven" if chapter3 else "achieved_and_held"
    a_ok = bool(arm_a.get(success_key, False))
    b_ok = bool(arm_b.get(success_key, False))
    if a_ok != b_ok:
        winner = arm_a_name if a_ok else arm_b_name
        return {"winner": winner, "decided_at_tier": 1, "criterion": success_key}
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

    if chapter3:
        delta = int(arm_b.get("feedback_corrections", 0)) - int(arm_a.get("feedback_corrections", 0))
        if delta:
            return {"winner": arm_a_name if delta > 0 else arm_b_name, "decided_at_tier": 2,
                    "criterion": "feedback_corrections", "delta": delta}

    a_time = arm_a.get("time_to_confirmed_hold_s")
    b_time = arm_b.get("time_to_confirmed_hold_s")
    if not chapter3 and a_time is not None and b_time is not None and abs(float(a_time) - float(b_time)) > time_threshold_s:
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
            "decided_at_tier": 3 if chapter3 else 4,
            "criterion": "final_q1_q2_ratio",
            "delta_ratio": float(b_ratio) - float(a_ratio),
        }

    return {"winner": "tie", "decided_at_tier": 0, "criterion": "equivalent"}
