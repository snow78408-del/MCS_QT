"""Compare steady target-directed calibration budgets on held-out historical chips."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.goal_calibration_design import (
    LOCAL_LENGTH_LOG_FLOW, LOCAL_SCALE_LOG_LENGTH, NEXT_MEASUREMENT_DISCOUNT,
    OBSERVATION_FLOOR_LOG, choose_calibration_index, initial_belief,
)
from backend.pid_control.model_library.local_transition_goal import Flow, TransitionReference
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape
from backend.pid_control.model_library.steady_specialization import SteadyNode, _verify_generation
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter
from backend.vision.review_dataset import sha256
from tools.benchmark_first_action_mpc import diameter, read


METHODS = ("fixed_local", "active_local", "active_shared")


def log_band(width: float, target: float, tolerance: float) -> tuple[float, float]:
    lower = math.log(plug_length_px_from_equivalent_diameter(target - tolerance, width, width) / width)
    upper = math.log(plug_length_px_from_equivalent_diameter(target + tolerance, width, width) / width)
    return lower, upper


def within_step(first: Flow, second: Flow, limit: float) -> bool:
    return max(abs(a - b) for a, b in zip(first, second)) <= limit + 1e-7


def replay_session(nodes: dict[Flow, SteadyNode], start: Flow, target: float, reference: TransitionReference | None,
                   method: str, *, width: float, tolerance: float, max_step: float, action_limit: int,
                   reserved: Flow | None = None) -> dict:
    if method not in METHODS or action_limit < 1 or not 0. < tolerance < target or not 0. < min(width, max_step):
        raise ValueError("A known design, positive budget, geometry and flow bounds are required")
    # The chooser sees flow addresses up front. Labels are revealed by the replay
    # only after the chooser commits to a setting.
    grid = sorted(nodes)
    current = grid.index(start)
    belief = initial_belief(nodes[start], grid, reference if method == "active_shared" else None)
    neighbors = [[j for j, second in enumerate(grid) if j != i and within_step(first, second, max_step)]
                 for i, first in enumerate(grid)]
    available = set(range(len(grid))) - {current}
    if reserved is not None:
        available.remove(grid.index(reserved))
    planned = sorted(available, key=lambda i: (math.hypot(*(math.log(q / r) for q, r in zip(grid[i], start))),
                                               grid[i]))
    band = log_band(width, target, tolerance)
    trace = []
    stop_reason = "budget_exhausted"
    for action in range(action_limit):
        eligible = [i for i in neighbors[current] if i in available]
        if not eligible:
            stop_reason = "no_new_reachable_archived_setting"
            break
        if method == "fixed_local":
            choice = next(i for i in planned if i in eligible)
        else:
            successors = ({i: [j for j in neighbors[i] if j in available] for i in eligible}
                          if action + 1 < action_limit else {})
            choice = choose_calibration_index(belief, band, eligible, successors)
        flow = grid[choice]
        node = nodes[flow]
        observation = diameter(node, width)
        trace.append(dict(flow=list(flow), observed_um=observation, in_band=abs(observation - target) <= tolerance))
        belief = belief.observe(choice, math.log(node.mean_ratio), node.standard_error / node.mean_ratio)
        current = choice
        available.remove(choice)
        if trace[-1]["in_band"]:
            stop_reason = "target_band_observed"
            break
    hit = bool(trace and trace[-1]["in_band"])
    second_goal = None
    if reserved is not None and hit:
        # The independent goal was invisible during calibration. Evaluate a
        # single prediction at an unmeasured setting with the frozen posterior.
        second_target = diameter(nodes[reserved], width)
        available.add(grid.index(reserved))
        eligible = [i for i in neighbors[current] if i in available]
        second_goal = dict(target_um=second_target, target_source_flow=list(reserved),
                           chosen_flow=None, first_move_hit=False)
        if eligible:
            choice = choose_calibration_index(belief, log_band(width, second_target, tolerance), eligible, {})
            flow = grid[choice]
            observation = diameter(nodes[flow], width)
            second_goal.update(chosen_flow=list(flow), observed_um=observation,
                               first_move_hit=abs(observation - second_target) <= tolerance)
    return dict(reached=hit, additional_nodes_to_target=len(trace) if hit else None,
                nodes_sampled_before_target_check=1 + len(trace) - int(hit),
                labeled_nodes_total=1 + len(trace), actions_replayed=len(trace),
                stop_reason=stop_reason, trace=trace, second_goal=second_goal)


def summarize(rows: list[dict], action_limit: int) -> dict:
    result = {}
    for method in METHODS:
        cases = [r for r in rows if r["method"] == method]
        per_chip = {}
        for chip in sorted({r["chip"] for r in cases}):
            group = [r for r in cases if r["chip"] == chip]
            hits = [r["additional_nodes_to_target"] for r in group if r["reached"]]
            per_chip[chip] = dict(cases=len(group), reached_by_extra_nodes=[
                sum(hit <= budget for hit in hits) for budget in range(1, action_limit + 1)])
        result[method] = dict(cases=len(cases), reached_by_extra_nodes=[
            sum(chip["reached_by_extra_nodes"][budget] for chip in per_chip.values())
            for budget in range(action_limit)], per_chip=per_chip,
            first_targets_without_hit=sum(not r["reached"] for r in cases),
            second_goals_eligible=sum(r["second_goal"] is not None for r in cases),
            second_goals_hit=sum(r["second_goal"]["first_move_hit"] for r in cases if r["second_goal"] is not None))
    return result


def paired(rows: list[dict], baseline: str) -> dict:
    both = shared_earlier = local_earlier = same = shared_only = local_only = neither = 0
    second_cases = second_shared_hits = second_local_hits = 0
    by_case = defaultdict(dict)
    for row in rows:
        by_case[row["case"]][row["method"]] = row
    for outcomes in by_case.values():
        shared_row, local_row = outcomes["active_shared"], outcomes[baseline]
        shared = shared_row["additional_nodes_to_target"]
        local = local_row["additional_nodes_to_target"]
        if shared is None or local is None:
            shared_only += shared is not None
            local_only += local is not None
            neither += shared is None and local is None
        else:
            both += 1
            shared_earlier += shared < local
            local_earlier += local < shared
            same += local == shared
            shared_second, local_second = shared_row["second_goal"], local_row["second_goal"]
            if shared_second is not None and local_second is not None:
                second_cases += 1
                second_shared_hits += shared_second["first_move_hit"]
                second_local_hits += local_second["first_move_hit"]
    return dict(both_hit=both, shared_fewer_nodes=shared_earlier, baseline_fewer_nodes=local_earlier,
                equal_nodes=same, shared_only_hit=shared_only, baseline_only_hit=local_only, neither_hit=neither,
                second_goal_pairs=second_cases, shared_second_goal_hits=second_shared_hits,
                baseline_second_goal_hits=second_local_hits)


def benchmark(framework: dict, manifest: dict, action_limit: int) -> dict:
    _verify_generation(framework, "shared-steady-framework-v1")
    if manifest["frozen_framework"] != framework["generation"]:
        raise ValueError("Replay cases must reference the supplied framework")
    width, tolerance, max_step = (manifest[k] for k in ("reference_width_um", "tolerance_um", "max_step_ul_min"))
    tasks = defaultdict(dict)
    for raw in framework["training_records"]:
        node = SteadyNode(**raw)
        tasks[node.chip][node.flow] = node
    shapes = {chip: HistoricalShape(list(nodes.values())) for chip, nodes in sorted(tasks.items())}
    references = {chip: TransitionReference([shape for donor, shape in shapes.items() if donor != chip])
                  for chip in shapes}
    main, reserve_runs = [], []
    cases = [row for row in manifest["cases"] if row["method"] == "local_only" and row["calibration_budget"] == 1]
    for case_number, case in enumerate(cases, 1):
        chip = case["chip"]
        nodes = tasks[chip]
        start, target_source = tuple(case["start"]), tuple(case["hidden_target_source_flow"])
        target = case["target_um"]
        if (not math.isclose(diameter(nodes[target_source], width), target, abs_tol=1e-9)
                or abs(diameter(nodes[start], width) - target) <= tolerance):
            raise ValueError("Target and out-of-band start must match the frozen historical case")
        other = next((q for q in sorted(nodes) if q != target_source and within_step(start, q, max_step)
                      and abs(diameter(nodes[q], width) - target) > 2 * tolerance
                      and abs(diameter(nodes[q], width) - diameter(nodes[start], width)) > tolerance), None)
        for method in METHODS:
            meta = dict(case=case_number, chip=chip, method=method, start=list(start), target_um=target,
                        target_source_flow=list(target_source))
            params = dict(width=width, tolerance=tolerance, max_step=max_step, action_limit=action_limit)
            main.append(dict(**meta, **replay_session(nodes, start, target, references[chip], method, **params)))
            if other is not None:
                reserve_runs.append(dict(**meta, reserved_flow=list(other), **replay_session(
                    nodes, start, target, references[chip], method, reserved=other, **params)))
    return dict(model_settings=dict(local_length=LOCAL_LENGTH_LOG_FLOW, local_scale=LOCAL_SCALE_LOG_LENGTH,
                                    noise_floor=OBSERVATION_FLOOR_LOG, future_action_discount=NEXT_MEASUREMENT_DISCOUNT),
                total_cases=len(cases), reference_width_um=width, tolerance_um=tolerance, max_step_ul_min=max_step,
                validation_scope="Steady archived endpoints. No runtime holding or confirmed pump transactions.",
                budget_scope="One common measured start. Each new measurement after the start counts once, including "
                             "the archived target check. A miss can update the model. No held-out labels guide actions.",
                flow_grid_scope="Each replay grid consists of the archived settings, supported by available optical "
                                "measurements. Flow addresses are known, sizes are withheld until measured.",
                cases=main, results=summarize(main, action_limit),
                paired_active=paired(main, "active_local"), paired_fixed=paired(main, "fixed_local"),
                independent_second_target_cases=reserve_runs,
                independent_second_target_results=summarize(reserve_runs, action_limit),
                independent_second_target_paired=paired(reserve_runs, "active_local"),
                hardware_operations=0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--max-extra-nodes", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.max_extra_nodes < 1:
        parser.error("--max-extra-nodes must be positive")
    shared, manifest = read(args.shared), read(args.cases)
    result = benchmark(shared.get("framework", shared), manifest, args.max_extra_nodes)
    result.update(schema="historical-active-calibration-v1", max_extra_nodes=args.max_extra_nodes,
                  shared_sha256=sha256(args.shared), cases_sha256=sha256(args.cases),
                  code_sha256={str(path.relative_to(Path(__file__).resolve().parents[1])): sha256(path)
                               for path in (Path(__file__).resolve(), Path(__file__).resolve().parents[1]
                                            / "backend/pid_control/model_library/goal_calibration_design.py")})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps({k: result[k] for k in ("results", "paired_active", "independent_second_target_results")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
