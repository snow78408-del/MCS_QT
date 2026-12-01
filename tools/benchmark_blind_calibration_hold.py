"""Whole-chip offline check of sparse calibration against unseen stable working points."""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.goal_calibration_design import initial_belief
from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape
from backend.pid_control.model_library.steady_specialization import SteadyNode
from backend.vision.review_dataset import sha256
from tools.benchmark_active_calibration import within_step
from tools.benchmark_first_action_mpc import read
from tools.benchmark_mpc_priorities import (
    COMMON_GRID, archived_windows, choose_move, stable_evidence_band, within_hold,
)
from tools.benchmark_quality_calibration import MAX_STEP, quality_profiles, range_scores
from tools.benchmark_target_range import START_FLOW, merge_bands

TOLERANCE = .01
BUDGETS = (1, 2, 3)
METHODS = ("local", "shared_size", "shared_quality", "shared_size_quality")


def validation_windows(root, chip):
    windows, hashes = archived_windows(root, chip)
    if chip != "private_chip_20261117_02":
        return windows, hashes
    path = root / chip / "five_point_review_summary.json"
    archive = read(path)
    for source in archive["sources"]:
        if (not source["stop"]["verified"] or sha256(Path(source["summary"])) != source["summary_sha256"]
                or sha256(Path(source["measurement_file"])) != source["measurement_sha256"]):
            raise ValueError("The November 17 window evidence has changed")
        hashes[source["summary"]] = source["summary_sha256"]
        hashes[source["measurement_file"]] = source["measurement_sha256"]
    for record in archive["statistics"]:
        flow = record["readback_q1"], record["readback_q2"]
        tail = record["windows"][-6:]
        if (flow in COMMON_GRID and [w["relative_start_s"] for w in tail] == list(range(120, 180, 10))
                and sum(w["valid_frames"] for w in tail) >= 27 and all(
                    w["valid_frames"] >= 4 and w["mean_conditional_diameter_um"] is not None for w in tail)):
            windows[flow] = [w["mean_conditional_diameter_um"] for w in tail]
    hashes[str(path)] = sha256(path)
    return windows, hashes


def calibrate(rows, windows, reference, histories, reserved, method):
    """Choose measurements before the requested diameter is revealed."""
    grid = COMMON_GRID
    anchor = grid.index(START_FLOW)
    current = anchor
    start = SteadyNode(**rows[START_FLOW]["node"])
    share_size = method in ("shared_size", "shared_size_quality")
    share_quality = method in ("shared_quality", "shared_size_quality")
    belief = initial_belief(start, grid, reference if share_size else None)
    quality = quality_profiles(histories, TOLERANCE, grid) if share_quality else np.ones(len(grid))
    potential = {i for i, q in enumerate(grid) if q not in reserved and i != anchor}
    actions = [dict(flow=START_FLOW, status="usable")]
    measured = [START_FLOW]
    blocked = False
    for budget in BUDGETS:
        if budget > 1 and not blocked:
            legal = [i for i in sorted(potential) if within_step(grid[current], grid[i], MAX_STEP)]
            if legal:
                known = merge_bands([b for q in measured
                                     if (b := stable_evidence_band(windows.get(q, ()), TOLERANCE))])
                choice = legal[int(np.argmax(range_scores(belief, known, legal, quality, TOLERANCE)))]
                flow = grid[choice]
                record = rows.get(flow, {})
                status = record.get("state", "archive_missing")
                actions.append(dict(flow=flow, status=status))
                potential.remove(choice)
                if status == "usable":
                    node = SteadyNode(**record["node"])
                    measured.append(flow)
                    belief = belief.observe(choice, math.log(node.mean_ratio), node.standard_error / node.mean_ratio)
                blocked = status in ("archive_missing", "interrupted", "condition_changed")
                current = choice
        yield budget, tuple(actions), tuple(measured), belief, quality, blocked


def audit(data, experimental_root):
    donors = {}
    for chip in data["chips"]:
        eligible = [SteadyNode(**r["node"]) for r in chip["attempts"] if r["state"] == "usable"]
        if chip["donor_eligible"] and len(eligible) >= 2:
            donors[chip["chip"]] = HistoricalShape(eligible)
    cases, hashes = [], {}
    for chip in data["chips"]:
        name = chip["chip"]
        rows = {tuple(r["flow"]): r for r in chip["attempts"]}
        windows, sources = validation_windows(experimental_root, name)
        hashes.update(sources)
        if rows.get(START_FLOW, {}).get("state") != "usable" or START_FLOW not in windows:
            continue
        others = [other for other in data["chips"] if other["donor_eligible"] and other["chip"] != name]
        reference = TransitionReference([shape for group, shape in donors.items() if group != name])
        anchor = COMMON_GRID.index(START_FLOW)
        for held in combinations([q for q in COMMON_GRID if q != START_FLOW], 2):
            targets = {}
            for flow in held:
                if rows.get(flow, {}).get("state") != "usable" or flow not in windows:
                    continue
                value = median(windows[flow])
                if (within_hold(windows[flow], value, TOLERANCE * value)
                        and not within_hold(windows[START_FLOW], value, TOLERANCE * value)):
                    targets[flow] = value
            if not targets:
                continue
            for method in METHODS:
                for budget, actions, measured, belief, quality, blocked in calibrate(
                        rows, windows, reference, others, held, method):
                    bands = merge_bands([b for q in measured
                                         if (b := stable_evidence_band(windows.get(q, ()), TOLERANCE))])
                    # Give both arms one frozen validation panel. Also run a
                    # policy check with every prespecified unmeasured candidate.
                    attempted = {step["flow"] for step in actions}
                    option_sets = {
                        "sealed_pair": held,
                        "full_unmeasured_grid": [q for q in COMMON_GRID if q not in attempted],
                    }
                    for flow, target in targets.items():
                        if not within_step(START_FLOW, flow, MAX_STEP):
                            continue
                        for scope, settings in option_sets.items():
                            candidates = [COMMON_GRID.index(q) for q in settings if within_step(START_FLOW, q, MAX_STEP)]
                            selected = None if blocked else choose_move(
                                belief, quality, target, TOLERANCE * target, anchor, candidates)
                            proposed = COMMON_GRID[selected] if selected is not None else None
                            state = rows.get(proposed, {}).get("state", "archive_missing") if proposed else "not_run"
                            available = state == "usable" and proposed in windows
                            hit = available and within_hold(windows[proposed], target, TOLERANCE * target)
                            cases.append(dict(chip=name, scope=scope, panel=held, target_source=flow, target_um=target,
                                              method=method, budget=budget, attempted=len(actions),
                                              calibration_trace=actions, qualified_nodes=len(measured),
                                              offered=any(low <= target <= high for low, high in bands),
                                              suggested=proposed, outcome=state, hold_evidence_available=available,
                                              first_move_held=hit,
                                              oil_water_ratio=proposed[0] / proposed[1] if hit else None))
    return cases, hashes


def summarize(cases):
    rows = []
    for scope in ("sealed_pair", "full_unmeasured_grid"):
        for budget in BUDGETS:
            for method in METHODS:
                group = [r for r in cases if r["scope"] == scope and r["budget"] == budget and r["method"] == method]
                rows.append(dict(scope=scope, budget=budget, method=method, cases=len(group),
                                 chip_groups=len({r["chip"] for r in group}),
                                 first_move_held=sum(r["first_move_held"] for r in group),
                                 offered_and_held=sum(r["offered"] and r["first_move_held"] for r in group),
                                 scored_hold=sum(r["hold_evidence_available"] for r in group),
                                 outcome_counts=Counter(r["outcome"] for r in group)))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--experiments", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    cases, sources = audit(read(args.cohort), args.experiments)
    report = dict(cohort_sha256=sha256(args.cohort), script_sha256=sha256(Path(__file__)),
                  hold_sources=sources, tolerance_fraction=TOLERANCE, hardware_operations=0,
                  comparisons=summarize(cases), cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
