"""Four-arm + fixed-baseline mechanism dissection for sjr1 (Paper 1 / Fig. 4).

Extends tools/benchmark_quality_calibration.py on the exact same cohort.json
to add the missing mechanism-isolation arm ``shared_quality_only`` (local size
belief + historical measurement-quality prior, without historical size shapes)
and the ``fixed_private`` distance-ordered baseline, with case-by-case failure
attribution. Zero hardware operations.
"""
from __future__ import annotations

import argparse
from collections import Counter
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
from backend.vision.review_dataset import sha256
from tools.benchmark_active_calibration import within_step
from tools.benchmark_first_action_mpc import read
from tools.benchmark_quality_calibration import (
    GRID,
    MAX_STEP,
    evidence_band,
    goal_check,
    quality_profiles,
    range_scores,
)
from tools.benchmark_target_range import START_FLOW, band_width, merge_bands

DEFAULT_COHORT = Path(r"E:\MCS_QT_Data\analysis\quality_calibration_20261128_v1\cohort.json")
FIVE_METHODS = (
    "local",
    "shared_size",
    "shared_quality_only",
    "shared_size_quality",
    "fixed_private",
)


def replay_five_arm(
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
    use_quality = method in ("shared_quality_only", "shared_size_quality")
    public = historical_shapes if use_size else None
    belief = initial_belief(records[START_FLOW], grid, public)
    quality = quality_profiles(histories, relative_tolerance, grid) if use_quality else np.ones(len(grid))

    current = grid.index(START_FLOW)
    reserved_index = grid.index(reserved)
    remaining = set(range(len(grid))) - {current, reserved_index}
    admitted = [records[START_FLOW]]
    steps: list[dict[str, Any]] = []
    stop = "budget"
    censored = False

    for number in range(1, budget + 1):
        known = merge_bands([b for n in admitted if (b := evidence_band(n, relative_tolerance))])
        if number > 1 and not censored:
            eligible = [i for i in sorted(remaining) if within_step(grid[current], grid[i], MAX_STEP)]
            if eligible:
                if method == "fixed_private":
                    # Distance-ordered deterministic private scan from start flow.
                    choice = min(eligible, key=lambda i: (abs(grid[i][0] - START_FLOW[0]), grid[i][0]))
                else:
                    scores = range_scores(belief, known, eligible, quality, relative_tolerance)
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
                action = {"flow": list(flow), "status": status, "prior_quality": float(quality[choice])}
            else:
                censored = True
                stop = "no_reachable_setting"
                action = None
        else:
            action = {"flow": list(START_FLOW), "status": "usable", "prior_quality": float(quality[current])} if number == 1 else None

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
                target=goal_check(records, rows, reserved, grid, options, belief, quality, known, relative_tolerance),
            )
        )
    return dict(start_ok=True, start_status="usable", reference_um=reference, steps=steps, stop=stop)


def run_dissection(cohort_path: Path, *, budget: int = 3) -> dict[str, Any]:
    cohort = read(cohort_path)
    chips = cohort["chips"]
    shapes = {}
    for chip in chips:
        nodes = [SteadyNode(**row["node"]) for row in chip["attempts"] if row["state"] == "usable"]
        if chip["donor_eligible"] and len(nodes) >= 2:
            shapes[chip["chip"]] = HistoricalShape(nodes)

    grid_summaries: dict[str, Any] = {}
    case_diff_records: list[dict[str, Any]] = []

    for max_oil in (70, 110):
        grid = tuple(q for q in GRID if q[0] <= max_oil + 0.5)
        holdout_oils = (30, 50, 60, 70)
        for tol in (0.01, 0.02):
            key = f"grid{max_oil}_tol{int(round(tol * 100))}pct"
            agg: dict[tuple[str, int], dict[str, Any]] = {}
            per_case: dict[tuple[str, int], dict[str, Any]] = {}

            for r_oil in holdout_oils:
                (reserved,) = [q for q in grid if round(q[0]) == r_oil]
                for chip in chips:
                    others = [h for h in chips if h["chip"] != chip["chip"] and h["donor_eligible"]]
                    ref = TransitionReference([sh for name, sh in shapes.items() if name != chip["chip"]])
                    arm_runs: dict[str, Any] = {}
                    for method in FIVE_METHODS:
                        arm_runs[method] = replay_five_arm(chip, ref, others, method, tol, budget, grid, reserved)
                    if not arm_runs["local"]["start_ok"]:
                        continue
                    # Record per-case snapshot at budget=2 for mechanism attribution.
                    if max_oil == 70 and tol == 0.01:
                        t_local = arm_runs["local"]["steps"][1]["target"]
                        if t_local is not None:
                            case_entry: dict[str, Any] = {
                                "chip": chip["chip"],
                                "reserved_oil": r_oil,
                                "target_um": round(float(t_local["target_um"]), 3),
                                "arms_b2": {},
                            }
                            for method in FIVE_METHODS:
                                s2 = arm_runs[method]["steps"][1]
                                tgt = s2["target"]
                                case_entry["arms_b2"][method] = {
                                    "chosen_step2_oil": round(s2["action"]["flow"][0]) if s2["action"] else None,
                                    "step2_status": s2["action"]["status"] if s2["action"] else None,
                                    "offered": bool(tgt["offered"]) if tgt else False,
                                    "hit": bool(tgt["hit"]) if tgt else False,
                                    "joint_pass": bool(tgt["offered"] and tgt["hit"]) if tgt else False,
                                    "suggested_oil": round(tgt["suggested_flow"][0]) if (tgt and tgt["suggested_flow"]) else None,
                                    "suggested_outcome": tgt["suggested_outcome"] if tgt else None,
                                }
                            case_diff_records.append(case_entry)

                    for method in FIVE_METHODS:
                        run = arm_runs[method]
                        for cap in range(2, budget + 1):
                            bucket = agg.setdefault(
                                (method, cap),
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
                                    bucket["step_statuses"][st["action"]["status"]] += 1
                            if last["censored"]:
                                bucket["censored"] += 1
                            if run["reference_um"] > 0:
                                bucket["coverages"].append(last["width_um"] / run["reference_um"])
                            tgt = last["target"]
                            if tgt is not None:
                                bucket["target_checks"] += 1
                                bucket["offered"] += int(bool(tgt["offered"]))
                                bucket["hit"] += int(bool(tgt["hit"]))
                                bucket["joint_pass"] += int(bool(tgt["offered"] and tgt["hit"]))

            formatted: dict[str, Any] = {}
            for method in FIVE_METHODS:
                formatted[method] = {}
                for cap in range(2, budget + 1):
                    b = agg[(method, cap)]
                    statuses = dict(b["step_statuses"])
                    total_exp = sum(statuses.values())
                    usable_exp = statuses.get("usable", 0)
                    formatted[method][f"budget_{cap}"] = {
                        "target_checks": b["target_checks"],
                        "offered": b["offered"],
                        "hit": b["hit"],
                        "joint_pass": b["joint_pass"],
                        "censored_runs": b["censored"],
                        "mean_range_coverage": mean(b["coverages"]) if b["coverages"] else None,
                        "exploration_usable_rate": (usable_exp / total_exp) if total_exp > 0 else None,
                        "exploration_statuses": statuses,
                    }
            grid_summaries[key] = formatted

    # Compute exact negative-transfer attribution on grid70 ±1% budget=2.
    neg_transfer_cases = [
        c for c in case_diff_records
        if c["arms_b2"]["local"]["joint_pass"] and not c["arms_b2"]["shared_size"]["joint_pass"]
    ]
    quality_rescue_cases = [
        c for c in case_diff_records
        if c["arms_b2"]["shared_quality_only"]["joint_pass"] and not c["arms_b2"]["local"]["joint_pass"]
    ]
    size_over_quality_diff = [
        c for c in case_diff_records
        if c["arms_b2"]["shared_size_quality"]["joint_pass"] != c["arms_b2"]["shared_quality_only"]["joint_pass"]
    ]

    return {
        "schema": "sjr1-four-arm-mechanism-dissection-v1",
        "hardware_operations": 0,
        "cohort_path": str(cohort_path),
        "cohort_sha256": sha256(cohort_path),
        "summaries": grid_summaries,
        "grid70_1pct_b2_case_attribution": {
            "total_scorable_cases": len(case_diff_records),
            "negative_transfer_local_pass_shared_size_fail": neg_transfer_cases,
            "quality_only_rescues_over_local": quality_rescue_cases,
            "diff_between_size_plus_quality_and_quality_only": size_over_quality_diff,
            "all_cases": case_diff_records,
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run sjr1 5-arm quality vs size transfer dissection.")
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
