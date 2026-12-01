"""Replay bounded target tracking with archived holds and ordered control priorities."""
from __future__ import annotations

import argparse
from collections import Counter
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
from tools.benchmark_active_calibration import log_band, within_step
from tools.benchmark_first_action_mpc import diameter, read
from tools.benchmark_quality_calibration import GRID, MAX_STEP, METHODS, WIDTH, quality_profiles, replay
from tools.benchmark_target_range import START_FLOW


COMMON_GRID = GRID[:5]
CONFIRM_WINDOWS = 6
MAX_TRACKING_MOVES = 3
PROBABILITY_EQUIVALENCE = .05


def archived_windows(experiments: Path, chip: str) -> tuple[dict, dict]:
    root = experiments / chip
    specs = {
        "private_chip_20261120_170615": [
            ("capture_pending_review.json", "stages"),
            ("capture_pending_review_60_70.json", "stages"),
        ],
        "private_chip_20261120_new_chip_02": [
            ("capture_40_30_50/measurement_review_inputs.json", "stage_reports"),
            ("capture_60_70/measurement_review_inputs.json", "stage_reports"),
        ],
        "private_chip_20261127_chapter4_new_02": [
            ("capture_30_50_40/measurement_review_inputs.json", "stages"),
            ("capture_60_70/measurement_review_inputs.json", "stages"),
        ],
    }
    windows, sources = {}, {}
    for name, key in specs.get(chip, []):
        path = root / name
        source = read(path)
        rows = source[key]
        sources[str(path)] = sha256(path)
        for row in rows.values() if isinstance(rows, dict) else rows:
            if "tail_windows" in row:
                flow = row["actual_readbacks_ul_min"]
                tail = sorted(row["tail_windows"], key=lambda window: -window["seconds_before_end"])
                if [window["seconds_before_end"] for window in tail] != [60, 50, 40, 30, 20, 10]:
                    continue
                values = [window["median_um"] for window in tail]
                counts = [window["valid"] for window in tail]
            elif "actual_flows" in row:
                flow = row["actual_flows"]
                values, counts = row["tail_window_means_um"], row["tail_valid_frame_counts"]
            else:
                flow = [row["q1"], row["q2"]]
                values, counts = row["tail_means_um"], row["tail_valid_frames"]
            matches = [q for q in COMMON_GRID if abs(q[0] - flow[0]) < .5 and abs(q[1] - flow[1]) < .01]
            if (len(matches) == 1 and len(values) == len(counts) == CONFIRM_WINDOWS
                    and all(v is not None and math.isfinite(v) for v in values)
                    and min(counts) >= 4 and sum(counts) >= 27):
                windows[matches[0]] = values
    return windows, sources


def within_hold(windows, target, tolerance):
    return len(windows) == CONFIRM_WINDOWS and all(abs(v - target) <= tolerance for v in windows)


def stable_evidence_band(windows, relative_tolerance):
    """Find the target values supported by every qualified optical hold window."""
    if len(windows) != CONFIRM_WINDOWS:
        return None
    low = max(windows) / (1 + relative_tolerance)
    high = min(windows) / (1 - relative_tolerance)
    return (low, high) if low <= high else None


def choose_move(belief, quality, target, tolerance, current, candidates):
    """Each candidate costs one move. Prefer lower oil ratio for comparable target predictions."""
    if not candidates:
        return None
    scores = belief.band_probabilities(log_band(WIDTH, target, tolerance)) * quality
    best = max(scores[i] for i in candidates)
    equivalent = [i for i in candidates if scores[i] >= max(.95 * best, best - PROBABILITY_EQUIVALENCE)]
    return min(equivalent, key=lambda i: (COMMON_GRID[i][0] / COMMON_GRID[i][1],
                                          COMMON_GRID[i][0], -scores[i],
                                          abs(COMMON_GRID[i][0] - COMMON_GRID[current][0])))


def tracking(prefix, rows, windows, reference, histories, method, target, relative_tolerance):
    records = {q: SteadyNode(**row["node"]) for q, row in rows.items() if row["state"] == "usable"}
    band = target * relative_tolerance
    belief = initial_belief(records[START_FLOW], COMMON_GRID, reference if method != "local" else None)
    quality = (quality_profiles(histories, relative_tolerance, COMMON_GRID) if method == "shared_size_quality"
               else np.ones(len(COMMON_GRID)))
    current = COMMON_GRID.index(START_FLOW)
    blocked = set()
    for step in prefix:
        if step["action"] is None:
            continue
        flow = tuple(step["action"]["flow"])
        if flow in records:
            record = records[flow]
            current = COMMON_GRID.index(flow)
            if flow != START_FLOW:
                belief = belief.observe(current, math.log(record.mean_ratio), record.standard_error / record.mean_ratio)
        elif flow in rows and step["action"]["status"] == "measurement_unresolved":
            current = COMMON_GRID.index(flow)
            blocked.add(current)
    actions = []
    calibrated_flows = {tuple(step["action"]["flow"]) for step in prefix if step["action"]
                        and step["action"]["status"] == "usable"}
    reason = "not_offered" if not any(lo <= target <= hi for lo, hi in prefix[-1]["bands_um"]) else "move_budget"
    if prefix[-1]["censored"]:
        reason = "calibration_archive_censored"
    reached = False
    if reason == "move_budget":
        for move_number in range(MAX_TRACKING_MOVES + 1):
            flow = COMMON_GRID[current]
            if flow in records and within_hold(windows.get(flow, []), target, band):
                reached = True
                reason = "archived_60s_hold"
                break
            if (flow in records and flow not in windows and abs(diameter(records[flow], WIDTH) - target) <= band):
                reason = "hold_evidence_missing"
                break
            if move_number == MAX_TRACKING_MOVES:
                break
            blocked.add(current)
            candidates = [i for i, q in enumerate(COMMON_GRID) if i not in blocked and i != current
                          and within_step(flow, q, MAX_STEP)]
            next_index = choose_move(belief, quality, target, band, current, candidates)
            if next_index is None:
                reason = "no_reachable_candidate"
                break
            proposal = COMMON_GRID[next_index]
            row = rows.get(proposal)
            status = row["state"] if row else "archive_missing"
            actions.append(dict(flow=proposal, status=status, attempted_correction=bool(move_number)))
            if status != "usable":
                reason = status
                break
            node = records[proposal]
            belief = belief.observe(next_index, math.log(node.mean_ratio), node.standard_error / node.mean_ratio)
            current = next_index
    terminal = COMMON_GRID[current]
    final_values = windows.get(terminal, []) if reached else []
    return dict(held=reached, reason=reason, actions=actions, feedback_corrections=max(0, len(actions) - 1),
                independent_flow_hold=reached and terminal not in calibrated_flows,
                modeled_flow_changes=len(actions), final_flow=terminal if reached else None,
                final_oil_water_ratio=terminal[0] / terminal[1] if reached else None,
                sixty_second_hold_oil_ul=terminal[0] if reached else None,
                held_median_um=median(final_values) if final_values else None,
                calibration_attempts=sum(step["action"] is not None for step in prefix),
                usable_calibration_nodes=prefix[-1]["admitted"])


def compare_successes(cases):
    matches = {}
    for row in cases:
        if not row["reserved_hold_available"] or row["method"] == "shared_size":
            continue
        key = row["tolerance"], row["nominal_budget"], row["chip"], row["reserved"]
        matches.setdefault(key, {})[row["method"]] = row
    report = []
    for tolerance in (.02, .01):
        for cap in (2, 3, 4):
            same = [arms for key, arms in matches.items() if key[:2] == (tolerance, cap)]
            tied = [(a["local"], a["shared_size_quality"]) for a in same
                    if a["local"]["held"] and a["shared_size_quality"]["held"]]
            correction = Counter()
            ratio = Counter()
            for local, shared in tied:
                diff = shared["feedback_corrections"] - local["feedback_corrections"]
                correction["same" if diff == 0 else "shared_lower" if diff < 0 else "local_lower"] += 1
                if diff == 0:
                    diff = shared["final_oil_water_ratio"] - local["final_oil_water_ratio"]
                    ratio["same" if abs(diff) < 1e-9 else "shared_lower" if diff < 0 else "local_lower"] += 1
            report.append(dict(tolerance=tolerance, nominal_budget=cap, both_held=len(tied),
                               correction_comparison=dict(correction), ratio_if_corrections_tied=dict(ratio)))
    return report


def recorded_dual_hold(experiments):
    source = experiments / "private_chip_20261127_chapter4_new_03" / "dual_paired_repeat_result.json"
    original = read(source)
    target = original["protocol"]["target_um"]
    results = {}
    for name, arm in original["arms"].items():
        tail = arm["final_minute_window_fluctuation"]
        q1, q2 = arm["transactions"][-1]["after"]
        low, high = tail["range_um"]
        results[name] = dict(archived_hold_under_original_protocol=arm["target_achieved_and_held"],
                             six_window_range_um=tail["range_um"], valid_windows=tail["valid_cycles"],
                             actual_restarts=arm["actual_restarts"], final_readback=[q1, q2],
                             final_oil_water_ratio=q1 / q2, oil_ul_per_min=q1,
                             rescored_tail={str(p): target * (1 - p) <= low <= high <= target * (1 + p)
                                            if tail["valid_cycles"] == CONFIRM_WINDOWS else None
                                            for p in (.02, .01)})
    return dict(source=str(source), source_sha256=sha256(source), target_um=target, arms=results)


def evaluate(data, experiments):
    report, sources = [], {}
    donors = {}
    for chip in data["chips"]:
        nodes = [SteadyNode(**row["node"]) for row in chip["attempts"] if row["state"] == "usable"]
        if chip["donor_eligible"] and len(nodes) >= 2:
            donors[chip["chip"]] = HistoricalShape(nodes)
    for chip in data["chips"]:
        name = chip["chip"]
        observations, window_sources = archived_windows(experiments, name)
        sources.update(window_sources)
        rows = {tuple(row["flow"]): row for row in chip["attempts"]}
        if START_FLOW not in rows or rows[START_FLOW]["state"] != "usable":
            continue
        def band_from_hold(node, tolerance):
            return stable_evidence_band(observations.get(node.flow, []), tolerance)

        others = [c for c in data["chips"] if c["donor_eligible"] and c["chip"] != name]
        reference = TransitionReference([shape for tag, shape in donors.items() if tag != name])
        anchor = diameter(SteadyNode(**rows[START_FLOW]["node"]), WIDTH)
        for tolerance in (.02, .01):
            for reserved in COMMON_GRID:
                if reserved == START_FLOW or reserved not in rows or rows[reserved]["state"] != "usable":
                    continue
                target = diameter(SteadyNode(**rows[reserved]["node"]), WIDTH)
                if abs(anchor - target) <= target * tolerance:
                    continue
                support = within_hold(observations.get(reserved, []), target, target * tolerance)
                for method in METHODS:
                    calibration = replay(chip, reference, others, method, tolerance, 4, COMMON_GRID, reserved,
                                         band_for_node=band_from_hold)
                    for cap in (2, 3, 4):
                        outcome = tracking(calibration["steps"][:cap], rows, observations, reference, others,
                                           method, target, tolerance)
                        report.append(dict(chip=name, tolerance=tolerance, nominal_budget=cap, reserved=reserved,
                                           target_um=target, reserved_hold_available=support, method=method, **outcome))
    return report, sources


def summarize(cases):
    report = []
    for tolerance in (.02, .01):
        for cap in (2, 3, 4):
            for method in METHODS:
                group = [r for r in cases if r["tolerance"] == tolerance and r["nominal_budget"] == cap
                         and r["method"] == method]
                complete = [r for r in group if r["reserved_hold_available"]]
                success = [r for r in complete if r["held"]]
                report.append(dict(tolerance=tolerance, nominal_budget=cap, method=method,
                                   out_of_band_archived_targets=len(group), comparable_hold_cases=len(complete),
                                   held=len(success), with_zero_corrections=sum(r["feedback_corrections"] == 0 for r in success),
                                   held_on_independent_setting=sum(r["independent_flow_hold"] for r in success),
                                   median_oil_water_ratio=median(r["final_oil_water_ratio"] for r in success) if success else None,
                                   median_oil_ul_for_hold=median(r["sixty_second_hold_oil_ul"] for r in success) if success else None,
                                   comparable_reasons=dict(Counter(r["reason"] for r in complete))))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--experiments", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    cases, sources = evaluate(read(args.cohort), args.experiments)
    payload = dict(cohort_sha256=sha256(args.cohort), script_sha256=sha256(Path(__file__)), sources=sources,
                   common_grid=COMMON_GRID, hold_window_seconds=60, max_modeled_tracking_moves=MAX_TRACKING_MOVES,
                   probability_equivalence=PROBABILITY_EQUIVALENCE, hardware_operations=0,
                   scope="Reassembled archived endpoints. Offered target bands and holds require six archived "
                         "optical windows at an admitted detached-droplet setting. The proposed flow "
                         "sequence, corrections and oil for the hold are replayed, without physical transactions.",
                   summaries=summarize(cases), paired=compare_successes(cases),
                   existing_dual_flow_run=recorded_dual_hold(args.experiments), cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
