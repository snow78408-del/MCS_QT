"""Seven-arm mechanism dissection for sjr1 (Paper 1 / Fig. 4, v2).

Separates measurement-quality prior contribution into exploration selection vs
target-ranking stages, expands per-candidate range_scores terms (prior quality,
expected bandwidth gain, combined score, and rank), and reports full grid /
tolerance / chip-level summaries including sensitivity counterexamples.
Zero hardware operations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean
import sys
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.goal_calibration_design import initial_belief
from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape
from backend.pid_control.model_library.steady_specialization import SteadyNode
from backend.vision.plug_geometry import DEFAULT_END_CORRECTION_WIDTHS, effective_area_px2
from backend.vision.review_dataset import sha256
from tools.benchmark_active_calibration import within_step
from tools.benchmark_first_action_mpc import read
from tools.benchmark_quality_calibration import (
    GRID,
    MAX_STEP,
    WIDTH,
    _NORMAL_QUANTILES,
    evidence_band,
    goal_check,
    quality_profiles,
)
from tools.benchmark_target_range import START_FLOW, band_width, merge_bands

DEFAULT_COHORT = Path(r"E:\MCS_QT_Data\analysis\quality_calibration_20261128_v1\cohort.json")
SEVEN_METHODS = (
    "local",
    "shared_size",
    "shared_quality_only",
    "quality_explore_only",
    "quality_target_only",
    "shared_size_quality",
    "fixed_private",
)
# Backward-compatible alias for earlier imports/tests.
FIVE_METHODS = SEVEN_METHODS


def decomposed_range_scores(
    belief,
    known: Sequence[tuple[float, float]],
    eligible: Sequence[int],
    quality: np.ndarray,
    relative_tolerance: float,
    grid: tuple[tuple[float, float], ...],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Return combined scores AND per-candidate breakdown (expected gain, quality, combined, rank)."""
    log_lengths = belief.means[:, eligible, None] + belief.predictive_sd()[:, eligible, None] * _NORMAL_QUANTILES
    volume_constant = 6.0 * effective_area_px2(WIDTH, WIDTH) * WIDTH / math.pi
    predicted = np.cbrt(volume_constant * np.maximum(np.exp(log_lengths) - DEFAULT_END_CORRECTION_WIDTHS, 0.0))
    low, high = predicted / (1.0 + relative_tolerance), predicted / (1.0 - relative_tolerance)
    gain = high - low
    for old_low, old_high in known:
        gain -= np.maximum(np.minimum(high, old_high) - np.maximum(low, old_low), 0.0)
    expected_gain = np.asarray(belief.weights @ gain.mean(axis=-1), dtype=np.float64)
    qual_vec = np.asarray(quality[list(eligible)], dtype=np.float64)
    combined = qual_vec * expected_gain

    order = np.argsort(-combined)
    rank_map = {int(pos): int(rk + 1) for rk, pos in enumerate(order)}
    breakdown = [
        {
            "flow_oil_ul_min": round(float(grid[idx][0]), 2),
            "expected_bandwidth_gain_um": float(expected_gain[pos]),
            "prior_quality": float(qual_vec[pos]),
            "combined_score": float(combined[pos]),
            "rank": rank_map[pos],
        }
        for pos, idx in enumerate(eligible)
    ]
    breakdown.sort(key=lambda r: r["rank"])
    return combined, breakdown


def replay_arm(
    chip: dict[str, Any],
    historical_shapes: TransitionReference,
    histories: list[dict[str, Any]],
    method: str,
    relative_tolerance: float,
    budget: int,
    grid: tuple[tuple[float, float], ...],
    reserved: tuple[float, float],
) -> dict[str, Any]:
    rows = {tuple(r["flow"]): r for r in chip["attempts"] if tuple(r["flow"]) in grid}
    anchor = rows.get(START_FLOW)
    records = {flow: SteadyNode(**row["node"]) for flow, row in rows.items() if row["state"] == "usable"}
    reference = band_width(merge_bands([b for n in records.values() if (b := evidence_band(n, relative_tolerance))]))
    if START_FLOW not in records:
        return dict(
            start_ok=False,
            start_status=anchor["state"] if anchor else "archive_missing",
            reference_um=reference,
            steps=[],
            stop="start_unavailable",
        )

    use_size = method in ("shared_size", "shared_size_quality")
    use_explore_quality = method in ("shared_quality_only", "quality_explore_only", "shared_size_quality")
    use_target_quality = method in ("shared_quality_only", "quality_target_only", "shared_size_quality")

    public = historical_shapes if use_size else None
    belief = initial_belief(records[START_FLOW], grid, public)
    raw_quality = quality_profiles(histories, relative_tolerance, grid)
    explore_quality = raw_quality if use_explore_quality else np.ones(len(grid))
    target_quality = raw_quality if use_target_quality else np.ones(len(grid))

    current = grid.index(START_FLOW)
    reserved_index = grid.index(reserved)
    remaining = set(range(len(grid))) - {current, reserved_index}
    admitted = [records[START_FLOW]]
    steps: list[dict[str, Any]] = []
    stop = "budget"
    censored = False

    for number in range(1, budget + 1):
        known = merge_bands([b for n in admitted if (b := evidence_band(n, relative_tolerance))])
        score_breakdown: list[dict[str, Any]] = []
        if number > 1 and not censored:
            eligible = [i for i in sorted(remaining) if within_step(grid[current], grid[i], MAX_STEP)]
            if eligible:
                if method == "fixed_private":
                    choice = min(eligible, key=lambda i: (abs(grid[i][0] - START_FLOW[0]), grid[i][0]))
                else:
                    scores, score_breakdown = decomposed_range_scores(
                        belief, known, eligible, explore_quality, relative_tolerance, grid
                    )
                    choice = eligible[int(np.argmax(scores))]
                flow = grid[choice]
                row = rows.get(flow)
                status = row["state"] if row else "archive_missing"
                remaining.remove(choice)
                if status in ("archive_missing", "condition_changed", "interrupted"):
                    censored = True
                    stop = status
                else:
                    current = choice
                if flow in records:
                    node = records[flow]
                    admitted.append(node)
                    belief = belief.observe(choice, math.log(node.mean_ratio), node.standard_error / node.mean_ratio)
                action = {
                    "flow": list(flow),
                    "status": status,
                    "explore_prior_quality": float(explore_quality[choice]),
                    "score_breakdown": score_breakdown,
                }
            else:
                censored = True
                stop = "no_reachable_setting"
                action = None
        else:
            action = (
                {"flow": list(START_FLOW), "status": "usable", "explore_prior_quality": float(explore_quality[current])}
                if number == 1
                else None
            )

        known = merge_bands([b for n in admitted if (b := evidence_band(n, relative_tolerance))])
        options = (
            []
            if censored
            else [i for i in sorted(remaining | {reserved_index}) if within_step(grid[current], grid[i], MAX_STEP)]
        )
        steps.append(
            dict(
                budget=number,
                action=action,
                admitted=len(admitted),
                width_um=band_width(known),
                censored=censored,
                target=goal_check(records, rows, reserved, grid, options, belief, target_quality, known, relative_tolerance),
            )
        )
    return dict(start_ok=True, start_status="usable", reference_um=reference, steps=steps, stop=stop)


def paired_same_state_mpc(
    chips: Sequence[dict[str, Any]],
    shapes: dict[str, HistoricalShape],
    grid: tuple[tuple[float, float], ...],
    relative_tolerance: float,
) -> dict[str, Any]:
    """Compare target-prediction/ranking arms under identical start flow, admitted nodes, and options."""
    mpc_arms = ("local", "shared_size", "shared_quality_only", "shared_size_quality")
    holdout_oils = (30, 50, 60, 70)
    state_specs = (
        ("anchor_40_only", (40,), 40),
        ("anchor_40_50_at_50", (40, 50), 50),
        ("anchor_40_60_at_60", (40, 60), 60),
    )
    out: dict[str, Any] = {}
    for state_name, admitted_oils, current_oil in state_specs:
        (current_flow,) = [q for q in grid if round(q[0]) == current_oil]
        admitted_flows = [next(q for q in grid if round(q[0]) == oil) for oil in admitted_oils]
        current_idx = grid.index(current_flow)
        admitted_indices = [grid.index(f) for f in admitted_flows]
        stats = {
            m: {"cases": 0, "offered": 0, "hit": 0, "joint_pass": 0, "outcomes": Counter()}
            for m in mpc_arms
        }
        for r_oil in holdout_oils:
            if r_oil in admitted_oils:
                continue
            (reserved,) = [q for q in grid if round(q[0]) == r_oil]
            reserved_idx = grid.index(reserved)
            remaining = set(range(len(grid))) - set(admitted_indices) - {reserved_idx}
            options = [i for i in sorted(remaining | {reserved_idx}) if within_step(grid[current_idx], grid[i], MAX_STEP)]
            for chip in chips:
                rows = {tuple(r["flow"]): r for r in chip["attempts"] if tuple(r["flow"]) in grid}
                records = {flow: SteadyNode(**row["node"]) for flow, row in rows.items() if row["state"] == "usable"}
                if not all(f in records for f in admitted_flows) or reserved not in records:
                    continue
                others = [h for h in chips if h["chip"] != chip["chip"] and h["donor_eligible"]]
                ref = TransitionReference([sh for name, sh in shapes.items() if name != chip["chip"]])
                raw_quality = quality_profiles(others, relative_tolerance, grid)
                known = merge_bands([b for f in admitted_flows if (b := evidence_band(records[f], relative_tolerance))])
                for m in mpc_arms:
                    public = ref if m in ("shared_size", "shared_size_quality") else None
                    belief = initial_belief(records[START_FLOW], grid, public)
                    for f in admitted_flows:
                        if f == START_FLOW:
                            continue
                        node = records[f]
                        belief = belief.observe(grid.index(f), math.log(node.mean_ratio), node.standard_error / node.mean_ratio)
                    tgt_qual = raw_quality if m in ("shared_quality_only", "shared_size_quality") else np.ones(len(grid))
                    tgt = goal_check(records, rows, reserved, grid, options, belief, tgt_qual, known, relative_tolerance)
                    if tgt is None:
                        continue
                    st = stats[m]
                    st["cases"] += 1
                    st["offered"] += int(bool(tgt["offered"]))
                    st["hit"] += int(bool(tgt["hit"]))
                    st["joint_pass"] += int(bool(tgt["offered"] and tgt["hit"]))
                    st["outcomes"][str(tgt["suggested_outcome"])] += 1
        out[state_name] = {
            m: {
                "cases": v["cases"],
                "offered": v["offered"],
                "hit": v["hit"],
                "joint_pass": v["joint_pass"],
                "outcomes": dict(v["outcomes"]),
            }
            for m, v in stats.items()
        }
    return out


def run_dissection(cohort_path: Path, *, budget: int = 3) -> dict[str, Any]:
    cohort = read(cohort_path)
    chips = cohort["chips"]
    shapes = {}
    for chip in chips:
        nodes = [SteadyNode(**row["node"]) for row in chip["attempts"] if row["state"] == "usable"]
        if chip["donor_eligible"] and len(nodes) >= 2:
            shapes[chip["chip"]] = HistoricalShape(nodes)

    grid_summaries: dict[str, Any] = {}
    case_records_g70_1pct: list[dict[str, Any]] = []
    by_chip_g70_1pct_b2: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: {m: {"checks": 0, "offered": 0, "hit": 0, "joint_pass": 0} for m in SEVEN_METHODS}
    )

    for max_oil in (70, 110):
        grid = tuple(q for q in GRID if q[0] <= max_oil + 0.5)
        holdout_oils = (30, 50, 60, 70)
        for tol in (0.01, 0.02):
            key = f"grid{max_oil}_tol{int(round(tol * 100))}pct"
            agg: dict[tuple[str, int], dict[str, Any]] = {}

            for r_oil in holdout_oils:
                (reserved,) = [q for q in grid if round(q[0]) == r_oil]
                for chip in chips:
                    others = [h for h in chips if h["chip"] != chip["chip"] and h["donor_eligible"]]
                    ref = TransitionReference([sh for name, sh in shapes.items() if name != chip["chip"]])
                    arm_runs = {
                        m: replay_arm(chip, ref, others, m, tol, budget, grid, reserved) for m in SEVEN_METHODS
                    }
                    if not arm_runs["local"]["start_ok"]:
                        continue

                    if max_oil == 70 and tol == 0.01:
                        t_local = arm_runs["local"]["steps"][1]["target"]
                        if t_local is not None:
                            entry: dict[str, Any] = {
                                "chip": chip["chip"],
                                "reserved_oil": r_oil,
                                "target_um": round(float(t_local["target_um"]), 3),
                                "arms_b2": {},
                            }
                            for m in SEVEN_METHODS:
                                s2 = arm_runs[m]["steps"][1]
                                tgt = s2["target"]
                                offered = bool(tgt["offered"]) if tgt else False
                                hit = bool(tgt["hit"]) if tgt else False
                                jp = bool(offered and hit)
                                cstat = by_chip_g70_1pct_b2[chip["chip"]][m]
                                cstat["checks"] += 1
                                cstat["offered"] += int(offered)
                                cstat["hit"] += int(hit)
                                cstat["joint_pass"] += int(jp)
                                entry["arms_b2"][m] = {
                                    "chosen_step2_oil": round(s2["action"]["flow"][0]) if s2["action"] else None,
                                    "step2_status": s2["action"]["status"] if s2["action"] else None,
                                    "score_breakdown": s2["action"].get("score_breakdown", []) if s2["action"] else [],
                                    "offered": offered,
                                    "hit": hit,
                                    "joint_pass": jp,
                                    "suggested_oil": round(tgt["suggested_flow"][0]) if (tgt and tgt["suggested_flow"]) else None,
                                    "suggested_outcome": tgt["suggested_outcome"] if tgt else None,
                                }
                            case_records_g70_1pct.append(entry)

                    for m in SEVEN_METHODS:
                        run = arm_runs[m]
                        for cap in range(2, budget + 1):
                            b = agg.setdefault(
                                (m, cap),
                                {
                                    "target_checks": 0,
                                    "offered": 0,
                                    "hit": 0,
                                    "joint_pass": 0,
                                    "censored": 0,
                                    "step_statuses": Counter(),
                                    "coverages": [],
                                },
                            )
                            prefix = run["steps"][:cap]
                            last = prefix[-1]
                            for st in prefix[1:]:
                                if st["action"]:
                                    b["step_statuses"][st["action"]["status"]] += 1
                            if last["censored"]:
                                b["censored"] += 1
                            if run["reference_um"] > 0:
                                b["coverages"].append(last["width_um"] / run["reference_um"])
                            tgt = last["target"]
                            if tgt is not None:
                                b["target_checks"] += 1
                                b["offered"] += int(bool(tgt["offered"]))
                                b["hit"] += int(bool(tgt["hit"]))
                                b["joint_pass"] += int(bool(tgt["offered"] and tgt["hit"]))

            formatted: dict[str, Any] = {}
            for m in SEVEN_METHODS:
                formatted[m] = {}
                for cap in range(2, budget + 1):
                    b = agg[(m, cap)]
                    statuses = dict(b["step_statuses"])
                    total_exp = sum(statuses.values())
                    usable_exp = statuses.get("usable", 0)
                    formatted[m][f"budget_{cap}"] = {
                        "target_checks": b["target_checks"],
                        "offered": b["offered"],
                        "hit": b["hit"],
                        "joint_pass": b["joint_pass"],
                        "censored_runs": b["censored"],
                        "mean_range_coverage": mean(b["coverages"]) if b["coverages"] else None,
                        "exploration_attempts_denominator": total_exp,
                        "exploration_usable_rate": (usable_exp / total_exp) if total_exp > 0 else None,
                        "exploration_statuses": statuses,
                    }
            grid_summaries[key] = formatted

    paired_mpc: dict[str, Any] = {}
    for max_oil in (70, 110):
        grid = tuple(q for q in GRID if q[0] <= max_oil + 0.5)
        for tol in (0.01, 0.02):
            key = f"grid{max_oil}_tol{int(round(tol * 100))}pct"
            paired_mpc[key] = paired_same_state_mpc(chips, shapes, grid, tol)

    return {
        "schema": "sjr1-seven-arm-mechanism-dissection-v2",
        "hardware_operations": 0,
        "cohort_path": str(cohort_path),
        "cohort_sha256": sha256(cohort_path),
        "summaries": grid_summaries,
        "paired_same_state_mpc": paired_mpc,
        "grid70_1pct_b2_by_chip": dict(sorted(by_chip_g70_1pct_b2.items())),
        "grid70_1pct_b2_cases": case_records_g70_1pct,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run sjr1 7-arm quality/size exploration vs ranking dissection.")
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    result = run_dissection(args.cohort, budget=args.budget)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
