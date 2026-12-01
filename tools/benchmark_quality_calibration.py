"""Whole-chip replay of size and measurement-quality transfer at relative tolerances."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.goal_calibration_design import initial_belief
from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape, _coordinates
from backend.pid_control.model_library.steady_specialization import SteadyNode
from backend.vision.plug_geometry import DEFAULT_END_CORRECTION_WIDTHS, effective_area_px2
from backend.vision.review_dataset import sha256
from tools.benchmark_active_calibration import log_band, within_step
from tools.benchmark_first_action_mpc import diameter, forecast_diameter, read
from tools.benchmark_target_range import START_FLOW, band_width, merge_bands


METHODS = ("local", "shared_size", "shared_size_quality")
GRID = tuple((10000. / round(10000. / q), 20.) for q in range(30, 111, 10))
MAX_STEP = 22.
WIDTH = 50.
_QUALITY_LENGTH = .10
_QUALITY_UNKNOWN = .65
_NORMAL_QUANTILES = np.asarray([-1.2815515655, -.5244005127, 0., .5244005127, 1.2815515655])


def evidence_band(node: SteadyNode, tolerance: float) -> tuple[float, float] | None:
    log_ratio = math.log(node.mean_ratio)
    spread = 1.96 * node.standard_error / node.mean_ratio
    low, high = (forecast_diameter(log_ratio + sign * spread, WIDTH) for sign in (-1, 1))
    if low is None or high is None or high / (1 + tolerance) >= low / (1 - tolerance):
        return None
    return high / (1 + tolerance), low / (1 - tolerance)


def quality_profiles(histories: list[dict], tolerance: float, grid=GRID) -> np.ndarray:
    """Each historical chip contributes at most one local score per candidate."""
    probabilities = []
    coords = _coordinates(np.asarray(grid))
    for history in histories:
        observations = [(tuple(row["flow"]), row["state"] == "usable"
                         and evidence_band(SteadyNode(**row["node"]), tolerance) is not None)
                        for row in history["attempts"]
                        if row["state"] in ("usable", "measurement_unresolved", "unstable", "no_droplets")]
        if not observations:
            continue
        known = _coordinates(np.asarray([q for q, _ in observations]))
        distance = np.linalg.norm(coords[:, None, :] - known[None, :, :], axis=2)
        similarity = np.exp(-.5 * (distance / _QUALITY_LENGTH)**2)
        support = similarity.max(axis=1)
        local = similarity @ [usable for _, usable in observations] / np.maximum(similarity.sum(axis=1), 1e-12)
        probabilities.append((support, local))
    if not probabilities:
        return np.full(len(grid), _QUALITY_UNKNOWN)
    support, local = np.asarray(probabilities).transpose(1, 0, 2)
    return (_QUALITY_UNKNOWN + np.sum(support * local, axis=0)) / (1 + support.sum(axis=0))


def range_scores(belief, known, eligible, quality, relative_tolerance):
    log_lengths = belief.means[:, eligible, None] + belief.predictive_sd()[:, eligible, None] * _NORMAL_QUANTILES
    volume_constant = 6. * effective_area_px2(WIDTH, WIDTH) * WIDTH / math.pi
    predicted = np.cbrt(volume_constant * np.maximum(np.exp(log_lengths) - DEFAULT_END_CORRECTION_WIDTHS, 0.))
    low, high = predicted / (1 + relative_tolerance), predicted / (1 - relative_tolerance)
    gain = high - low
    for old_low, old_high in known:
        gain -= np.maximum(np.minimum(high, old_high) - np.maximum(low, old_low), 0.)
    return quality[eligible] * (belief.weights @ gain.mean(axis=-1))


def goal_check(records, rows, reserved, grid, options, belief, quality, known, relative_tolerance):
    if reserved not in records:
        return None
    target = diameter(records[reserved], WIDTH)
    proposed = None
    if options:
        probability = belief.band_probabilities(log_band(WIDTH, target, target * relative_tolerance))
        proposed = grid[max(options, key=lambda i: probability[i] * quality[i])]
    observed = diameter(records[proposed], WIDTH) if proposed in records else None
    return dict(target_um=target, offered=any(lo <= target <= hi for lo, hi in known),
                suggested_flow=proposed, observed_um=observed,
                hit=observed is not None and abs(observed - target) <= target * relative_tolerance,
                suggested_outcome=("no_candidate" if proposed is None else
                                   rows[proposed]["state"] if proposed in rows else "archive_missing"))


def replay(chip, historical_shapes, histories, method, relative_tolerance, budget, grid, reserved,
           *, band_for_node=evidence_band):
    rows = {tuple(r["flow"]): r for r in chip["attempts"]}
    rows = {flow: row for flow, row in rows.items() if flow in grid}
    anchor = rows.get(START_FLOW)
    records = {flow: SteadyNode(**row["node"]) for flow, row in rows.items() if row["state"] == "usable"}
    reference = band_width(merge_bands([b for n in records.values() if (b := band_for_node(n, relative_tolerance))]))
    if START_FLOW not in records:
        return dict(start_ok=False, start_status=anchor["state"] if anchor else "archive_missing",
                    reference_um=reference, steps=[], target=None, stop="start_unavailable")
    public = historical_shapes if method != "local" else None
    belief = initial_belief(records[START_FLOW], grid, public)
    quality = (quality_profiles(histories, relative_tolerance, grid) if method == "shared_size_quality"
               else np.ones(len(grid)))
    current = grid.index(START_FLOW)
    reserved_index = grid.index(reserved)
    remaining = set(range(len(grid))) - {current, reserved_index}
    admitted = [records[START_FLOW]]
    steps = []
    stop = "budget"
    censored = False
    for number in range(1, budget + 1):
        known = merge_bands([b for n in admitted if (b := band_for_node(n, relative_tolerance))])
        if number > 1 and not censored:
            eligible = [i for i in sorted(remaining) if within_step(grid[current], grid[i], MAX_STEP)]
            if eligible:
                choice = eligible[int(np.argmax(range_scores(belief, known, eligible, quality, relative_tolerance)))]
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
                # Only historical quality is the tested difference. This row's own
                # outcome is recorded when sampled and never used as a prior label.
                action = {"flow": flow, "status": status}
            else:
                censored = True
                stop = "no_reachable_setting"
                action = None
        else:
            action = {"flow": START_FLOW, "status": "usable"} if number == 1 else None
        known = merge_bands([b for n in admitted if (b := band_for_node(n, relative_tolerance))])
        options = ([] if censored else [i for i in sorted(remaining | {reserved_index})
                                       if within_step(grid[current], grid[i], MAX_STEP)])
        steps.append(dict(budget=number, action=action, admitted=len(admitted),
                          bands_um=known, width_um=band_width(known), censored=censored,
                          target=goal_check(records, rows, reserved, grid, options, belief,
                                            quality, known, relative_tolerance)))
    return dict(start_ok=True, start_status="usable", reference_um=reference, steps=steps, stop=stop)


def benchmark(cohort, budget, grid=GRID, reserved=GRID[4]):
    chips = cohort["chips"]
    shapes = {}
    for chip in chips:
        nodes = [SteadyNode(**row["node"]) for row in chip["attempts"] if row["state"] == "usable"]
        if chip["donor_eligible"] and len(nodes) >= 2:
            shapes[chip["chip"]] = HistoricalShape(nodes)
    results = []
    for tolerance in (.02, .01):
        for chip in chips:
            others = [h for h in chips if h["chip"] != chip["chip"] and h["donor_eligible"]]
            reference = TransitionReference([shape for name, shape in shapes.items() if name != chip["chip"]])
            for method in METHODS:
                results.append(dict(chip=chip["chip"], method=method, tolerance_fraction=tolerance,
                                    **replay(chip, reference, others, method, tolerance, budget, grid, reserved)))
    return results


def summarize(rows, budget):
    result = []
    for tolerance in (.02, .01):
        for method in METHODS:
            cohort = [row for row in rows if row["method"] == method and row["tolerance_fraction"] == tolerance]
            started = [row for row in cohort if row["start_ok"]]
            for cap in range(1, budget + 1):
                prefixes = [row["steps"][:cap] for row in started]
                coverage = [prefix[-1]["width_um"] / row["reference_um"]
                            for row, prefix in zip(started, prefixes) if row["reference_um"] > 0]
                actions = Counter(step["action"]["status"] for prefix in prefixes for step in prefix if step["action"])
                targets = [prefix[-1]["target"] for prefix in prefixes if prefix[-1]["target"]]
                result.append(dict(tolerance_fraction=tolerance, method=method, budget=cap,
                                   total_chip_tasks=len(cohort), started=len(started),
                                   attempts_by_status=dict(actions), censored_chips=sum(p[-1]["censored"] for p in prefixes),
                                   mean_covered_archive_fraction=mean(coverage) if coverage else None,
                                   scorable_range_chips=len(coverage), reserved_targets=len(targets),
                                   reserved_targets_offered=sum(t["offered"] for t in targets),
                                   reserved_targets_offered_and_hit=sum(t["offered"] and t["hit"] for t in targets),
                                   reserved_target_action_outcomes=dict(Counter(t["suggested_outcome"] for t in targets)),
                                   full_budget_chip_count=sum(sum(step["action"] is not None for step in p) == cap
                                                              for p in prefixes)))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=5)
    parser.add_argument("--max-oil", type=int, choices=(70, 110), default=110)
    parser.add_argument("--reserved-oil", type=int, choices=(30, 50, 60, 70), default=70)
    args = parser.parse_args(argv)
    if args.budget < 2:
        parser.error("--budget must be at least 2")
    data = read(args.cohort)
    grid = tuple(q for q in GRID if q[0] <= args.max_oil + .5)
    reserved, = [q for q in grid if round(q[0]) == args.reserved_oil]
    rows = benchmark(data, args.budget, grid, reserved)
    result = dict(cohort_sha256=sha256(args.cohort), script_sha256=sha256(Path(__file__)),
                  grid_ul_min=grid, chip_count=len(data["chips"]), fixed_holdout_flow=reserved,
                  relative_tolerances=[.02, .01], summaries=summarize(rows, args.budget),
                  cases=rows, hardware_operations=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
