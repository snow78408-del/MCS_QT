"""Strict leave-one-chip-out benchmark of Physics-Trend Decoupled Quality-Guided MPC.

Compares baseline coupled arms against decoupled Universal-Kriging (linear-trend
in log(Q1/Q2)) arms on BOTH archived offline benchmarks:
  1. 7-chip, 21-case center-hit replay across grid70/grid110 x +-1%/+-2% x B=2/B=3
     (reporting BOTH strict 1-move options and <=2-move bounded trajectory separately);
  2. Strict 15-case 6-window-hold replay (benchmark_blind_calibration_hold protocol,
     sealed_pair and full_unmeasured_grid, B=1, 2, 3).

All hyperparameters are fixed a priori (no holdout tuning). Zero hardware ops.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean, median
import sys
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.decoupled_quality_mpc import (
    DEFAULT_PHYSICS_SLOPE_MEAN,
    DEFAULT_PHYSICS_SLOPE_SD,
    DEFAULT_TARGET_QUALITY_FLOOR,
    physics_trend_belief,
    plan_bounded_oil_trajectory,
    select_decoupled_target_index,
)
from backend.pid_control.model_library.goal_calibration_design import initial_belief
from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape
from backend.pid_control.model_library.steady_specialization import SteadyNode
from backend.vision.review_dataset import sha256
from tools.benchmark_active_calibration import log_band, within_step
from tools.benchmark_blind_calibration_hold import (
    BUDGETS as HOLD_BUDGETS,
    TOLERANCE as HOLD_TOLERANCE,
    validation_windows,
)
from tools.benchmark_first_action_mpc import diameter, read
from tools.benchmark_mpc_priorities import COMMON_GRID, choose_move, stable_evidence_band, within_hold
from tools.benchmark_quality_calibration import (
    GRID,
    MAX_STEP,
    WIDTH,
    evidence_band,
    goal_check,
    quality_profiles,
    range_scores,
)
from tools.benchmark_target_range import START_FLOW, band_width, merge_bands

DEFAULT_COHORT = Path(r"E:\MCS_QT_Data\analysis\quality_calibration_20261128_v1\cohort.json")
DEFAULT_EXPERIMENTS = Path(r"E:\MCS_QT_Data\experiments")

_PRIVATE_PHYSICS_ARM = {
    "family": "decoupled",
    "slope_mean": DEFAULT_PHYSICS_SLOPE_MEAN,
    "slope_sd": DEFAULT_PHYSICS_SLOPE_SD,
    "explore_size": False,
    "explore_quality": False,
    "target_size": False,
    "target_quality_mode": "floor_gate",
}

ARM_SPECS: dict[str, dict[str, Any]] = {
    "fixed_private": {"family": "baseline"},
    "local": {"family": "baseline"},
    "shared_size": {"family": "baseline"},
    "shared_quality_only": {"family": "baseline"},
    "shared_size_quality": {"family": "baseline"},
    "decoupled_phys_fixed": {**_PRIVATE_PHYSICS_ARM, "fixed_exploration": True},
    "decoupled_phys_private": _PRIVATE_PHYSICS_ARM,
    "decoupled_uk0_local_tgt": {
        "family": "decoupled",
        "slope_mean": 0.0,
        "slope_sd": DEFAULT_PHYSICS_SLOPE_SD,
        "explore_size": False,
        "explore_quality": True,
        "target_size": False,
        "target_quality_mode": "floor_gate",
    },
    "decoupled_phys_local_tgt": {
        "family": "decoupled",
        "slope_mean": DEFAULT_PHYSICS_SLOPE_MEAN,
        "slope_sd": DEFAULT_PHYSICS_SLOPE_SD,
        "explore_size": False,
        "explore_quality": True,
        "target_size": False,
        "target_quality_mode": "floor_gate",
    },
    "decoupled_phys_size_tgt": {
        "family": "decoupled",
        "slope_mean": DEFAULT_PHYSICS_SLOPE_MEAN,
        "slope_sd": DEFAULT_PHYSICS_SLOPE_SD,
        "explore_size": False,
        "explore_quality": True,
        "target_size": True,
        "target_quality_mode": "floor_gate",
    },
    "decoupled_sym_explore_phys_tgt": {
        "family": "decoupled",
        "explore_stationary": True,
        "slope_mean": DEFAULT_PHYSICS_SLOPE_MEAN,
        "slope_sd": DEFAULT_PHYSICS_SLOPE_SD,
        "explore_size": False,
        "explore_quality": True,
        "target_size": False,
        "target_quality_mode": "floor_gate",
    },
}


def _replay_one(
    chip: dict[str, Any],
    historical_shapes: TransitionReference,
    histories: list[dict[str, Any]],
    arm: str,
    tol: float,
    budget: int,
    grid: tuple[tuple[float, float], ...],
    reserved: tuple[float, float],
    start_flow: tuple[float, float] = START_FLOW,
) -> dict[str, Any]:
    rows = {tuple(r["flow"]): r for r in chip["attempts"] if tuple(r["flow"]) in grid}
    records = {flow: SteadyNode(**row["node"]) for flow, row in rows.items() if row["state"] == "usable"}
    reference = band_width(merge_bands([b for n in records.values() if (b := evidence_band(n, tol))]))
    if start_flow not in records:
        return {"start_ok": False, "reference_um": reference, "steps": []}
    start_node = records[start_flow]

    spec = ARM_SPECS[arm]
    raw_quality = quality_profiles(histories, tol, grid)

    if spec["family"] == "baseline":
        use_size = arm in ("shared_size", "shared_size_quality")
        use_qual = arm in ("shared_quality_only", "shared_size_quality")
        explore_belief = initial_belief(start_node, grid, historical_shapes if use_size else None)
        target_belief = explore_belief
        explore_quality = raw_quality if use_qual else np.ones(len(grid))
        target_quality = explore_quality
        target_mode = "multiplicative" if use_qual else "none"
    else:
        if spec.get("explore_stationary"):
            explore_belief = initial_belief(
                start_node, grid, historical_shapes if spec["explore_size"] else None
            )
        else:
            explore_belief = physics_trend_belief(
                start_node,
                grid,
                historical_shapes if spec["explore_size"] else None,
                slope_prior_mean=spec["slope_mean"],
                slope_prior_sd=spec["slope_sd"],
            )
        target_belief = physics_trend_belief(
            start_node,
            grid,
            historical_shapes if spec["target_size"] else None,
            slope_prior_mean=spec["slope_mean"],
            slope_prior_sd=spec["slope_sd"],
        )
        explore_quality = raw_quality if spec["explore_quality"] else np.ones(len(grid))
        target_quality = explore_quality
        target_mode = spec["target_quality_mode"]

    current = grid.index(start_flow)
    reserved_index = grid.index(reserved)
    remaining = set(range(len(grid))) - {current, reserved_index}
    admitted = [start_node]
    steps: list[dict[str, Any]] = []
    censored = False

    for number in range(1, budget + 1):
        known = merge_bands([b for n in admitted if (b := evidence_band(n, tol))])
        if number > 1 and not censored:
            eligible = [i for i in sorted(remaining) if within_step(grid[current], grid[i], MAX_STEP)]
            if eligible:
                if arm == "fixed_private" or spec.get("fixed_exploration"):
                    choice = min(eligible, key=lambda i: (abs(grid[i][0] - start_flow[0]), grid[i][0]))
                else:
                    # Compatible range_scores call on sub-grid
                    scores = range_scores(explore_belief, known, eligible, explore_quality, tol)
                    choice = eligible[int(np.argmax(scores))]
                flow = grid[choice]
                row = rows.get(flow)
                status = row["state"] if row else "archive_missing"
                remaining.remove(choice)
                if status in ("archive_missing", "condition_changed", "interrupted"):
                    censored = True
                else:
                    current = choice
                if flow in records:
                    node = records[flow]
                    admitted.append(node)
                    obs_val = math.log(node.mean_ratio)
                    obs_sd = node.standard_error / node.mean_ratio
                    explore_belief = explore_belief.observe(choice, obs_val, obs_sd)
                    if target_belief is not explore_belief:
                        target_belief = target_belief.observe(choice, obs_val, obs_sd)
                action = {"flow": list(flow), "status": status}
            else:
                censored = True
                action = None
        else:
            action = {"flow": list(start_flow), "status": "usable"} if number == 1 else None

        known = merge_bands([b for n in admitted if (b := evidence_band(n, tol))])
        options_1step = (
            []
            if censored
            else [i for i in sorted(remaining | {reserved_index}) if within_step(grid[current], grid[i], MAX_STEP)]
        )
        # Bounded <=2-step reachable unmeasured options (using step-limited trajectory).
        options_2step: list[int] = []
        if not censored:
            for i in sorted(remaining | {reserved_index}):
                traj = plan_bounded_oil_trajectory(grid[current], grid[i], grid, max_step_ul_min=MAX_STEP)
                if 1 <= len(traj) <= 2:
                    options_2step.append(i)

        tgt_1 = None
        tgt_2 = None
        if reserved in records:
            target_um = diameter(records[reserved], WIDTH)
            offered = any(lo <= target_um <= hi for lo, hi in known)
            band = log_band(WIDTH, target_um, target_um * tol)
            if spec["family"] == "baseline":
                tgt_1 = goal_check(records, rows, reserved, grid, options_1step, target_belief, target_quality, known, tol)
                tgt_2 = goal_check(records, rows, reserved, grid, options_2step, target_belief, target_quality, known, tol)
            else:
                for label, opts in (("1", options_1step), ("2", options_2step)):
                    idx, meta = select_decoupled_target_index(
                        target_belief,
                        band,
                        opts,
                        target_quality,
                        grid,
                        current,
                        quality_mode=target_mode,
                        quality_floor=DEFAULT_TARGET_QUALITY_FLOOR,
                        max_step_ul_min=MAX_STEP,
                    )
                    proposed = grid[idx] if idx is not None else None
                    observed = diameter(records[proposed], WIDTH) if proposed in records else None
                    hit = observed is not None and abs(observed - target_um) <= target_um * tol
                    rec = {
                        "target_um": target_um,
                        "offered": offered,
                        "suggested_flow": proposed,
                        "observed_um": observed,
                        "hit": hit,
                        "suggested_outcome": (
                            "no_candidate"
                            if proposed is None
                            else rows[proposed]["state"]
                            if proposed in rows
                            else "archive_missing"
                        ),
                        "meta": meta,
                    }
                    if label == "1":
                        tgt_1 = rec
                    else:
                        tgt_2 = rec

        steps.append(
            {
                "budget": number,
                "action": action,
                "admitted": len(admitted),
                "width_um": band_width(known),
                "censored": censored,
                "target_1step": tgt_1,
                "target_2step": tgt_2,
            }
        )
    return {"start_ok": True, "reference_um": reference, "steps": steps}


def benchmark_21case_cohort(
    cohort: dict[str, Any], *, budget: int = 3, start_flow: tuple[float, float] = START_FLOW,
) -> dict[str, Any]:
    chips = cohort["chips"]
    shapes = {}
    for chip in chips:
        nodes = [SteadyNode(**row["node"]) for row in chip["attempts"] if row["state"] == "usable"]
        if chip["donor_eligible"] and len(nodes) >= 2:
            shapes[chip["chip"]] = HistoricalShape(nodes)

    summaries: dict[str, Any] = {}
    for max_oil in (70, 110):
        grid = tuple(q for q in GRID if q[0] <= max_oil + 0.5)
        for tol in (0.01, 0.02):
            key = f"grid{max_oil}_tol{int(round(tol * 100))}pct"
            agg: dict[tuple[str, int], dict[str, Any]] = {}
            by_chip_b3: dict[str, dict[str, dict[str, int]]] = defaultdict(
                lambda: {a: {"checks": 0, "joint_1step": 0, "joint_2step": 0} for a in ARM_SPECS}
            )
            for reserved in (q for q in grid if 30.0 <= q[0] <= 70.5 and q != start_flow):
                for chip in chips:
                    others = [h for h in chips if h["chip"] != chip["chip"] and h["donor_eligible"]]
                    ref = TransitionReference([sh for name, sh in shapes.items() if name != chip["chip"]])
                    runs = {
                        a: _replay_one(chip, ref, others, a, tol, budget, grid, reserved, start_flow)
                        for a in ARM_SPECS
                    }
                    if not runs["local"]["start_ok"]:
                        continue
                    for arm, run in runs.items():
                        for cap in range(2, budget + 1):
                            b = agg.setdefault(
                                (arm, cap),
                                {
                                    "checks": 0,
                                    "offered": 0,
                                    "hit_1step": 0,
                                    "joint_1step": 0,
                                    "hit_2step": 0,
                                    "joint_2step": 0,
                                    "censored": 0,
                                    "statuses": Counter(),
                                },
                            )
                            prefix = run["steps"][:cap]
                            last = prefix[-1]
                            for st in prefix[1:]:
                                if st["action"]:
                                    b["statuses"][st["action"]["status"]] += 1
                            if last["censored"]:
                                b["censored"] += 1
                            t1 = last["target_1step"]
                            t2 = last["target_2step"]
                            if t1 is not None:
                                b["checks"] += 1
                                b["offered"] += int(bool(t1["offered"]))
                                b["hit_1step"] += int(bool(t1["hit"]))
                                b["joint_1step"] += int(bool(t1["offered"] and t1["hit"]))
                                b["hit_2step"] += int(bool(t2 and t2["hit"]))
                                b["joint_2step"] += int(bool(t2 and t2["offered"] and t2["hit"]))
                                if cap == 3:
                                    cs = by_chip_b3[chip["chip"]][arm]
                                    cs["checks"] += 1
                                    cs["joint_1step"] += int(bool(t1["offered"] and t1["hit"]))
                                    cs["joint_2step"] += int(bool(t2 and t2["offered"] and t2["hit"]))

            formatted: dict[str, Any] = {}
            for arm in ARM_SPECS:
                formatted[arm] = {}
                for cap in range(2, budget + 1):
                    b = agg[(arm, cap)]
                    sts = dict(b["statuses"])
                    denom = sum(sts.values())
                    usable = sts.get("usable", 0)
                    formatted[arm][f"budget_{cap}"] = {
                        "checks": b["checks"],
                        "offered": b["offered"],
                        "hit_1step": b["hit_1step"],
                        "joint_1step": b["joint_1step"],
                        "hit_2step": b["hit_2step"],
                        "joint_2step": b["joint_2step"],
                        "censored_runs": b["censored"],
                        "exploration_denominator": denom,
                        "exploration_usable": usable,
                        "exploration_usable_rate": usable / denom if denom else None,
                        "exploration_statuses": sts,
                    }
            summaries[key] = {"arms": formatted, "by_chip_budget_3": dict(sorted(by_chip_b3.items()))}
    return summaries


def benchmark_15case_six_window_hold(
    cohort: dict[str, Any], experiments_root: Path, *, start_flow: tuple[float, float] = START_FLOW,
) -> dict[str, Any]:
    """Run the strict 15-case 6-window-hold benchmark comparing baselines vs decoupled arms."""
    donors = {}
    for chip in cohort["chips"]:
        eligible = [SteadyNode(**r["node"]) for r in chip["attempts"] if r["state"] == "usable"]
        if chip["donor_eligible"] and len(eligible) >= 2:
            donors[chip["chip"]] = HistoricalShape(eligible)

    hold_arms = (
        "fixed_private",
        "local",
        "shared_size",
        "shared_quality_only",
        "shared_size_quality",
        "decoupled_phys_fixed",
        "decoupled_phys_private",
        "decoupled_uk0_local_tgt",
        "decoupled_phys_local_tgt",
        "decoupled_phys_size_tgt",
        "decoupled_sym_explore_phys_tgt",
    )
    cases: list[dict[str, Any]] = []
    grid = COMMON_GRID
    anchor = grid.index(start_flow)

    for chip in cohort["chips"]:
        name = chip["chip"]
        rows = {tuple(r["flow"]): r for r in chip["attempts"]}
        windows, _ = validation_windows(experiments_root, name)
        if rows.get(start_flow, {}).get("state") != "usable" or start_flow not in windows:
            continue
        others = [other for other in cohort["chips"] if other["donor_eligible"] and other["chip"] != name]
        reference = TransitionReference([shape for group, shape in donors.items() if group != name])
        raw_quality = quality_profiles(others, HOLD_TOLERANCE, grid)

        for held in combinations([q for q in grid if q != start_flow], 2):
            targets = {}
            for flow in held:
                if rows.get(flow, {}).get("state") != "usable" or flow not in windows:
                    continue
                val = median(windows[flow])
                if within_hold(windows[flow], val, HOLD_TOLERANCE * val) and not within_hold(
                    windows[start_flow], val, HOLD_TOLERANCE * val
                ):
                    targets[flow] = val
            if not targets:
                continue

            for arm in hold_arms:
                spec = ARM_SPECS[arm]
                start_node = SteadyNode(**rows[start_flow]["node"])
                if spec["family"] == "baseline":
                    share_size = arm in ("shared_size", "shared_size_quality")
                    share_qual = arm in ("shared_quality_only", "shared_size_quality")
                    exp_belief = initial_belief(start_node, grid, reference if share_size else None)
                    tgt_belief = exp_belief
                    exp_qual = raw_quality if share_qual else np.ones(len(grid))
                    tgt_qual = exp_qual
                else:
                    if spec.get("explore_stationary"):
                        exp_belief = initial_belief(start_node, grid, reference if spec["explore_size"] else None)
                    else:
                        exp_belief = physics_trend_belief(
                            start_node,
                            grid,
                            reference if spec["explore_size"] else None,
                            slope_prior_mean=spec["slope_mean"],
                            slope_prior_sd=spec["slope_sd"],
                        )
                    tgt_belief = physics_trend_belief(
                        start_node,
                        grid,
                        reference if spec["target_size"] else None,
                        slope_prior_mean=spec["slope_mean"],
                        slope_prior_sd=spec["slope_sd"],
                    )
                    exp_qual = raw_quality if spec["explore_quality"] else np.ones(len(grid))
                    tgt_qual = exp_qual

                current = anchor
                potential = {i for i, q in enumerate(grid) if q not in held and i != anchor}
                actions = [start_flow]
                measured = [start_flow]
                blocked = False

                for budget in HOLD_BUDGETS:
                    if budget > 1 and not blocked:
                        legal = [i for i in sorted(potential) if within_step(grid[current], grid[i], MAX_STEP)]
                        if legal:
                            known = merge_bands(
                                [b for q in measured if (b := stable_evidence_band(windows.get(q, ()), HOLD_TOLERANCE))]
                            )
                            if arm == "fixed_private" or spec.get("fixed_exploration"):
                                choice = min(legal, key=lambda i: (abs(grid[i][0] - start_flow[0]), grid[i][0]))
                            else:
                                choice = legal[int(np.argmax(range_scores(exp_belief, known, legal, exp_qual, HOLD_TOLERANCE)))]
                            flow = grid[choice]
                            rec = rows.get(flow, {})
                            status = rec.get("state", "archive_missing")
                            actions.append(flow)
                            potential.remove(choice)
                            if status == "usable":
                                node = SteadyNode(**rec["node"])
                                measured.append(flow)
                                obs_val = math.log(node.mean_ratio)
                                obs_sd = node.standard_error / node.mean_ratio
                                exp_belief = exp_belief.observe(choice, obs_val, obs_sd)
                                if tgt_belief is not exp_belief:
                                    tgt_belief = tgt_belief.observe(choice, obs_val, obs_sd)
                            blocked = status in ("archive_missing", "interrupted", "condition_changed")
                            current = choice

                    bands = merge_bands(
                        [b for q in measured if (b := stable_evidence_band(windows.get(q, ()), HOLD_TOLERANCE))]
                    )
                    attempted = set(actions)
                    option_sets = {
                        "sealed_pair": held,
                        "full_unmeasured_grid": [q for q in grid if q not in attempted],
                    }
                    for flow, target in targets.items():
                        if not within_step(start_flow, flow, MAX_STEP):
                            continue
                        for scope, settings in option_sets.items():
                            cands = [grid.index(q) for q in settings if within_step(start_flow, q, MAX_STEP)]
                            if blocked or not cands:
                                selected = None
                            elif spec["family"] == "baseline":
                                selected = choose_move(
                                    tgt_belief, tgt_qual, target, HOLD_TOLERANCE * target, anchor, cands
                                )
                            else:
                                selected, _ = select_decoupled_target_index(
                                    tgt_belief,
                                    log_band(WIDTH, target, HOLD_TOLERANCE * target),
                                    cands,
                                    tgt_qual,
                                    grid,
                                    anchor,
                                    quality_mode=spec["target_quality_mode"],
                                    quality_floor=DEFAULT_TARGET_QUALITY_FLOOR,
                                    max_step_ul_min=MAX_STEP,
                                )
                            proposed = grid[selected] if selected is not None else None
                            state = rows.get(proposed, {}).get("state", "archive_missing") if proposed else "not_run"
                            avail = state == "usable" and proposed in windows
                            hit = avail and within_hold(windows[proposed], target, HOLD_TOLERANCE * target)
                            offered = any(lo <= target <= hi for lo, hi in bands)
                            cases.append(
                                {
                                    "chip": name,
                                    "sealed_settings": held,
                                    "target_flow": flow,
                                    "scope": scope,
                                    "budget": budget,
                                    "calibration_attempts": len(actions),
                                    "arm": arm,
                                    "offered": offered,
                                    "first_move_held": hit,
                                    "joint": offered and hit,
                                    "oil_water_ratio": (proposed[0] / proposed[1]) if hit else None,
                                }
                            )

    summary_rows: dict[str, Any] = {}
    for scope in ("sealed_pair", "full_unmeasured_grid"):
        summary_rows[scope] = {}
        first_qualified: dict[tuple, int] = {}
        for row in cases:
            if row["scope"] == scope and row["joint"]:
                key = row["arm"], row["chip"], row["sealed_settings"], row["target_flow"]
                first_qualified[key] = min(first_qualified.get(key, math.inf), row["calibration_attempts"])
        for budget in HOLD_BUDGETS:
            bkey = f"budget_{budget}"
            summary_rows[scope][bkey] = {}
            for arm in hold_arms:
                grp = [r for r in cases if r["scope"] == scope and r["budget"] == budget and r["arm"] == arm]
                ratios = [r["oil_water_ratio"] for r in grp if r["oil_water_ratio"] is not None]
                summary_rows[scope][bkey][arm] = {
                    "cases": len(grp),
                    "chips": len({r["chip"] for r in grp}),
                    "offered": sum(r["offered"] for r in grp),
                    "first_move_held": sum(r["first_move_held"] for r in grp),
                    "offered_and_held": sum(r["joint"] for r in grp),
                    "qualified_by_budget": sum(
                        1 for key, attempts in first_qualified.items() if key[0] == arm and attempts <= budget
                    ),
                    "mean_hit_oil_water_ratio": mean(ratios) if ratios else None,
                }
    return summary_rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Physics-Trend Decoupled Quality-Guided MPC.")
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    parser.add_argument("--experiments", type=Path, default=DEFAULT_EXPERIMENTS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-oil", type=int, choices=(40, 50), default=40)
    args = parser.parse_args(argv)

    cohort = read(args.cohort)
    start_flow = next(q for q in COMMON_GRID if round(q[0]) == args.start_oil)
    report = {
        "schema": "sjr1-decoupled-physics-trend-mpc-benchmark-v1",
        "hardware_operations": 0,
        "start_flow": start_flow,
        "cohort_path": str(args.cohort),
        "cohort_sha256": sha256(args.cohort),
        "benchmark_21case_center_hit": benchmark_21case_cohort(cohort, budget=3, start_flow=start_flow),
        "benchmark_15case_six_window_hold": benchmark_15case_six_window_hold(cohort, args.experiments, start_flow=start_flow),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
