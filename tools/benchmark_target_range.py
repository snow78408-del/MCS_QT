"""Discover target diameter bands without seeing a target or held-out chip labels."""
from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.goal_calibration_design import CalibrationBelief, initial_belief
from backend.pid_control.model_library.local_transition_goal import Flow, TransitionReference
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape
from backend.pid_control.model_library.steady_specialization import SteadyNode, _verify_generation
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter
from backend.vision.review_dataset import sha256
from tools.benchmark_active_calibration import METHODS, log_band, within_step
from tools.benchmark_first_action_mpc import diameter, forecast_diameter, read


Band = tuple[float, float]
START_FLOW = (40., 20.)
_MEAN_ERROR_MULTIPLIER = 1.96


def merge_bands(bands: list[Band]) -> list[Band]:
    merged: list[Band] = []
    for low, high in sorted(bands):
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
        else:
            merged.append((low, high))
    return merged


def observed_band(node: SteadyNode, width: float, tolerance: float) -> Band | None:
    """A target band supported by one archived mean and its quoted standard error."""
    center = math.log(node.mean_ratio)
    uncertainty = _MEAN_ERROR_MULTIPLIER * node.standard_error / node.mean_ratio
    low, high = (forecast_diameter(center + sign * uncertainty, width) for sign in (-1, 1))
    if low is None or high is None or high - low >= 2 * tolerance:
        return None
    # A target in this interval stays within tolerance of the full mean-error band.
    return high - tolerance, low + tolerance


def supported_bands(nodes: list[SteadyNode], width: float, tolerance: float) -> list[Band]:
    bands = [observed_band(node, width, tolerance) for node in nodes]
    return merge_bands([band for band in bands if band is not None])


def band_width(bands: list[Band]) -> float:
    return sum(high - low for low, high in bands)


def choose_range_index(belief: CalibrationBelief, eligible: list[int], known: list[Band],
                       width: float, tolerance: float) -> int:
    """Rank by expected new target-band width, before revealing any test target."""
    if not known:
        return max(eligible, key=lambda i: float(belief.weights @ belief.predictive_sd()[:, i]))
    # Integral of P(a potential target is covered by the next measurement) over
    # already covered diameters. The smaller the overlap, the larger the gain.
    quadrature_x, quadrature_w = np.polynomial.legendre.leggauss(16)
    points, weights = [], []
    for low, high in known:
        points.extend((low + high) / 2 + (high - low) / 2 * quadrature_x)
        weights.extend((high - low) / 2 * quadrature_w)
    diameter_edges = np.stack((np.maximum(np.asarray(points) - tolerance, 1e-6),
                               np.asarray(points) + tolerance))
    bounds = np.array([[math.log(plug_length_px_from_equivalent_diameter(d, width, width) / width)
                        for d in edge] for edge in diameter_edges])
    means = belief.means[:, eligible, None]
    sd = belief.predictive_sd()[:, eligible, None]
    masses = ndtr((bounds[1] - means) / sd) - ndtr((bounds[0] - means) / sd)
    expected_overlap = belief.weights @ (masses @ np.asarray(weights))
    return eligible[int(np.argmin(expected_overlap))]


def replay(nodes: dict[Flow, SteadyNode], reference: TransitionReference, held: tuple[Flow, ...],
           method: str, width: float, tolerance: float, max_step: float, budget: int) -> list[dict]:
    grid = sorted(nodes)
    current = grid.index(START_FLOW)
    belief = initial_belief(nodes[START_FLOW], grid, reference if method == "active_shared" else None)
    held_indices = [grid.index(q) for q in held]
    available = set(range(len(grid))) - {current, *held_indices}
    fixed = sorted(available, key=lambda i: (math.hypot(*(math.log(q / r)
                    for q, r in zip(grid[i], START_FLOW))), grid[i]))
    observed = [nodes[START_FLOW]]
    result = []
    for cap in range(1, budget + 1):
        eligible = [i for i in fixed if i in available and within_step(grid[current], grid[i], max_step)]
        if cap > 1 and eligible:
            known = supported_bands(observed, width, tolerance)
            choice = (eligible[0] if method == "fixed_local" else
                      choose_range_index(belief, eligible, known, width, tolerance))
            latest = nodes[grid[choice]]
            observed.append(latest)
            belief = belief.observe(choice, math.log(latest.mean_ratio), latest.standard_error / latest.mean_ratio)
            available.remove(choice)
            current = choice
        known = supported_bands(observed, width, tolerance)
        # These labels are used only to score a frozen prefix and never enter observations.
        challenges = []
        unresolved = sorted(available | set(held_indices))
        reachable = [i for i in unresolved if within_step(grid[current], grid[i], max_step)]
        for flow in held:
            target = diameter(nodes[flow], width)
            proposed = None
            if reachable:
                probabilities = belief.band_probabilities(log_band(width, target, tolerance))
                proposed = grid[max(reachable, key=lambda i: probabilities[i])]
            challenges.append(dict(flow=list(flow), target_um=target,
                                   in_supported_target_bands=any(low <= target <= high for low, high in known),
                                   proposed_flow=list(proposed) if proposed else None,
                                   hit=proposed is not None and abs(diameter(nodes[proposed], width) - target) <= tolerance))
        result.append(dict(node_budget=cap, measured_flows=[list(node.flow) for node in observed],
                           observed_um=[diameter(node, width) for node in observed], nodes_measured=len(observed),
                           supported_target_bands_um=known, covered_width_um=band_width(known), heldout=challenges))
    return result


def summarize(runs: list[dict], budget: int) -> list[dict]:
    report = []
    for method in METHODS:
        subset = [run for run in runs if run["method"] == method]
        for cap in range(1, budget + 1):
            per_chip = defaultdict(list)
            checks = []
            for run in subset:
                row = run["prefixes"][cap - 1]
                per_chip[run["chip"]].append(row["covered_width_um"] / run["reference_bandwidth_um"])
                checks.extend(row["heldout"])
            if per_chip:
                coverage = {chip: mean(values) for chip, values in per_chip.items()}
                report.append(dict(method=method, node_budget=cap, runs=len(subset), per_chip_coverage=coverage,
                                   chip_equal_coverage=mean(coverage.values()), heldout_targets=len(checks),
                                   heldout_targets_inside_supported_bands=sum(c["in_supported_target_bands"] for c in checks),
                                   heldout_first_move_hits=sum(c["hit"] for c in checks),
                                   heldout_supported_and_hit=sum(c["in_supported_target_bands"] and c["hit"]
                                                                 for c in checks)))
    return report


def benchmark(framework: dict, width: float, tolerance: float, max_step: float,
              budget: int, max_holdouts: int = 2) -> dict:
    _verify_generation(framework, "shared-steady-framework-v1")
    tasks = defaultdict(dict)
    for raw in framework["training_records"]:
        node = SteadyNode(**raw)
        tasks[node.chip][node.flow] = node
    shapes = {chip: HistoricalShape(list(nodes.values())) for chip, nodes in sorted(tasks.items())}
    runs, excluded, per_chip = [], [], {}
    for chip, nodes in sorted(tasks.items()):
        if START_FLOW not in nodes:
            excluded.append(chip)
            continue
        complete = supported_bands(list(nodes.values()), width, tolerance)
        total_width = band_width(complete)
        if total_width <= 0:
            excluded.append(chip)
            continue
        reference = TransitionReference([shape for donor, shape in shapes.items() if donor != chip])
        flows = sorted(q for q in nodes if q != START_FLOW)
        sizes = [diameter(node, width) for node in nodes.values()]
        per_chip[chip] = dict(start_um=diameter(nodes[START_FLOW], width), reference_bands_um=complete,
                              archived_center_span_um=[min(sizes), max(sizes)], archived_settings=len(nodes))
        for holdout_count in range(min(max_holdouts, len(flows)) + 1):
            if holdout_count > 2 and len(flows) - holdout_count < 2:
                continue
            for held in combinations(flows, holdout_count):
                for method in METHODS:
                    runs.append(dict(chip=chip, method=method, reserved_flows=[list(q) for q in held],
                                     reference_bandwidth_um=total_width, prefixes=replay(
                                         nodes, reference, held, method, width, tolerance, max_step, budget)))
    return dict(start_flow_ul_min=START_FLOW, eligible_chip_groups=len(per_chip), excluded_at_start=excluded,
                reference_width_um=width, tolerance_um=tolerance, max_step_ul_min=max_step,
                quality_scope=framework["quality_scope"], cohort=per_chip, runs=runs,
                no_holdouts=summarize([r for r in runs if not r["reserved_flows"]], budget),
                with_holdouts=summarize([r for r in runs if 0 < len(r["reserved_flows"]) <= 2], budget),
                sparse_archive_stress=summarize([r for r in runs if len(r["reserved_flows"]) > 2], budget),
                holdout_design="Enumerate holdout sets up to the requested cap. Stress cases with more than two "
                               "held-out settings must leave at least two selectable settings after the start. Held "
                               "out settings do not train the tested chip model. Multiple runs reuse the same chips.",
                reference_scope="Union of target bands supported by archived optical means with the quoted standard "
                                "error. The archived settings are visible; their outcomes are hidden until sampled.",
                hardware_operations=0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-nodes", type=int, default=5)
    parser.add_argument("--max-held-out", type=int, default=2)
    args = parser.parse_args(argv)
    if args.max_nodes < 1:
        parser.error("--max-nodes must be positive")
    if args.max_held_out < 0:
        parser.error("--max-held-out must be nonnegative")
    raw = read(args.shared)
    report = benchmark(raw.get("framework", raw), 50., .50, 22., args.max_nodes, args.max_held_out)
    report.update(schema="historical-target-range-v1", cohort_sha256=sha256(args.shared),
                  script_sha256=sha256(Path(__file__)), max_held_out=args.max_held_out)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: report[k] for k in ("eligible_chip_groups", "no_holdouts", "with_holdouts")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
