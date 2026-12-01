"""Replay steady target inversion on whole-chip held-out historical measurements."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.models import digest
from backend.pid_control.model_library.local_transition_goal import (
    LocalTransitionGoalModel, TransitionReference, choose_local_transition_goal,
)
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape, SteadyGoalModel, choose_first_goal
from backend.pid_control.model_library.steady_specialization import SteadyNode, _verify_generation
from backend.vision.plug_geometry import DEFAULT_END_CORRECTION_WIDTHS, equivalent_sphere_diameter_px
from backend.vision.review_dataset import sha256


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def diameter(node: SteadyNode, width_um: float) -> float:
    return equivalent_sphere_diameter_px(width_um * node.mean_ratio, width_um, width_um)


def model_pair(calibration, historical_shapes):
    return {"local_only": SteadyGoalModel(calibration),
            "shared_candidates": SteadyGoalModel(calibration, historical_shapes)}


def forecast_diameter(center_log: float, width: float) -> float | None:
    ratio = np.exp(center_log)
    if ratio <= DEFAULT_END_CORRECTION_WIDTHS:
        return None
    return equivalent_sphere_diameter_px(width * ratio, width, width)


def replay_proposals(calibration, reference, grid, start, target, width, tolerance, max_step):
    args = dict(start=start, target_um=target, width_um=width,
                max_step_ul_min=max_step, tolerance_um=tolerance)
    flows = np.asarray(grid)
    for method, model in model_pair(calibration, reference.shapes).items():
        center, _, count = model.predict(flows)
        forward = {q: forecast_diameter(value, width) for q, value, n in zip(grid, center, count) if n}
        yield method, choose_first_goal(model, grid, **args), forward
    model = LocalTransitionGoalModel(calibration, reference)
    forecasts = model.scenarios(start, grid)
    forward = {q: forecast_diameter(max(items, key=lambda item: item.weight).center_log, width)
               for q, items in forecasts.items() if items}
    yield "local_transition_experts", choose_local_transition_goal(model, grid, **args), forward


def benchmark(framework: dict, width: float, tolerance: float, max_step: float, *,
              starts: tuple[tuple[float, float], ...] = (),
              relative_tolerance: float | None = None) -> list[dict]:
    _verify_generation(framework, "shared-steady-framework-v1")
    tasks = defaultdict(list)
    for row in framework["training_records"]:
        node = SteadyNode(**row)
        tasks[node.chip].append(node)
    shapes = {chip: HistoricalShape(nodes) for chip, nodes in tasks.items()}
    results = []
    for chip, nodes in sorted(tasks.items()):
        historical_shapes = [shape for name, shape in sorted(shapes.items()) if name != chip]
        if not historical_shapes:
            continue
        reference = TransitionReference(historical_shapes)
        measured = {n.flow: diameter(n, width) for n in nodes}
        for start in sorted(nodes, key=lambda n: n.flow):
            if starts and start.flow not in starts:
                continue
            nearby = sorted((n for n in nodes if n is not start),
                            key=lambda n: (np.linalg.norm(np.log(np.asarray(n.flow) / start.flow)), n.flow))
            grid = [n.flow for n in [start, *nearby]
                    if max(abs(a-b) for a,b in zip(n.flow,start.flow)) <= max_step+1e-7]
            for target_flow in grid:
                if target_flow == start.flow:
                    continue
                recent = [n for n in nearby if n.flow != target_flow]
                target = measured[target_flow]
                band = target * relative_tolerance if relative_tolerance is not None else tolerance
                # Keep the exact same cases at both budgets, including the
                # constraint that the target is outside all calibration bands.
                if not recent or any(abs(measured[n.flow] - target) <= band for n in (start, recent[0])):
                    continue
                for budget, calibration in ((1, [start]), (2, [start,recent[0]])):
                    # The solver gets the requested size and replayable settings,
                    # never the setting from which the target was obtained.
                    for method, proposal, forward in replay_proposals(
                            calibration, reference, grid, start.flow, target, width, band, max_step):
                        q = tuple(proposal["flow"]) if proposal["flow"] is not None else None
                        archive_error = abs(measured[q] - target) if q else None
                        probe = proposal.get("calibration_probe_flow")
                        probe_error = abs(measured[tuple(probe)] - target) if probe is not None else None
                        at_target_flow = forward.get(target_flow)
                        results.append(dict(chip=chip, historical_chips=[m.chip for m in historical_shapes],
                            method=method, calibration_budget=budget, calibration=[list(n.flow) for n in calibration],
                            replayable_settings=len(grid), replayable_flows=grid, start=list(start.flow),
                            start_um=measured[start.flow], target_um=target, tolerance_um=band,
                            hidden_target_source_flow=list(target_flow),
                            proposal=proposal, observed_at_proposal_um=measured[q] if q else None,
                            actual_archived_error_um=archive_error,
                            archived_probe_error_um=probe_error,
                            archived_probe_hit=probe_error is not None and probe_error <= band,
                            predicted_at_hidden_flow_um=at_target_flow,
                            reversed_at_hidden_flow=(None if at_target_flow is None else bool(
                                (at_target_flow - measured[start.flow]) * (target - measured[start.flow]) < 0)),
                            first_move_hit=bool(proposal["one_move_supported"] and proposal.get("moves")==1
                                                and archive_error is not None and archive_error <= band)))
    return results


def summarize(results: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in results:
        groups[row["calibration_budget"],row["method"]].append(row)
    report = []
    for (budget, method), rows in sorted(groups.items()):
        per_chip = {}
        for chip in sorted({r["chip"] for r in rows}):
            same = [r for r in rows if r["chip"]==chip]
            per_chip[chip] = dict(cases=len(same), first_move_hits=sum(r["first_move_hit"] for r in same),
                nominated_moves=sum(r["proposal"]["one_move_supported"] and r["proposal"].get("moves")==1 for r in same))
        errs = [r["actual_archived_error_um"] for r in rows if r["actual_archived_error_um"] is not None]
        predicted = [r for r in rows if r["predicted_at_hidden_flow_um"] is not None]
        report.append(dict(calibration_budget=budget, method=method, per_chip=per_chip,
            cases=len(rows), hits=sum(r["first_move_hit"] for r in rows),
            nominated_moves=sum(x["nominated_moves"] for x in per_chip.values()),
            hidden_flow_covered=len(predicted),
            hidden_flow_reversed=sum(r["reversed_at_hidden_flow"] for r in predicted),
            hidden_flow_median_absolute_error_um=median(abs(r["predicted_at_hidden_flow_um"] - r["target_um"])
                                                       for r in predicted) if predicted else None,
            calibration_probes_suggested=sum(bool(r["proposal"].get("calibration_probe_flow")) for r in rows),
            archived_probe_hits=sum(r["archived_probe_hit"] for r in rows),
            first_move_hit_fraction_chip_equal=mean(x["first_move_hits"]/x["cases"] for x in per_chip.values()),
            archived_mean_error_um=mean(errs) if errs else None))
    return report


def summarize_directions(results: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in results:
        size_direction = "increase" if row["target_um"] > row["start_um"] else "decrease"
        key = tuple(row["start"]), size_direction, row["calibration_budget"], row["method"]
        groups[key].append(row)
    return [dict(start=flow, target_size_direction=direction, budget=budget, method=method,
                 cases=len(rows), chips=len({r["chip"] for r in rows}),
                 first_move_hits=sum(r["first_move_hit"] for r in rows),
                 targets_with_both_oil_directions=sum(
                     any(q[0] < flow[0] for q in r["replayable_flows"])
                     and any(q[0] > flow[0] for q in r["replayable_flows"]) for r in rows),
                 targets_with_water_options=sum(any(q[1] != flow[1] for q in r["replayable_flows"])
                                                for r in rows))
            for (flow, direction, budget, method), rows in sorted(groups.items())]


def current_chip_example(framework, private, target, width, tolerance, max_step, holdout=None):
    bundled = private["models"][0]
    _verify_generation(bundled["model"], "private-steady-specialization-v1")
    nodes = [SteadyNode(**node) for node in bundled["model"]["training_records"]]
    if any(sha256(Path(bundled["source_files"][sha])) != sha for node in nodes for sha in node.source_sha256):
        raise ValueError("The current-chip calibration image changed")
    nodes = sorted(nodes, key=lambda n: n.flow, reverse=True)
    start = nodes[0].flow
    lower = min(n.flow[0] for n in nodes)
    # The archived pump profile on this chip used k=10000 for channel 1.
    # Limit this numerical demonstration to the observed fixed-water slice.
    ticks = range(int(np.ceil(10000./start[0]-1e-8)), int(np.floor(10000./lower+1e-8))+1)
    grid = [(10000./i, start[1]) for i in ticks]
    tasks = defaultdict(list)
    for raw in framework["training_records"]:
        n = SteadyNode(**raw)
        if n.chip != private["chip"]:
            tasks[n.chip].append(n)
    shapes = [HistoricalShape(group) for _,group in sorted(tasks.items())]
    reference = TransitionReference(shapes)
    outcomes = {method: proposal for method, proposal, _ in replay_proposals(
        nodes, reference, grid, start, target, width, tolerance, max_step)}
    evidence = None
    if holdout:
        q = tuple(holdout["readback"])
        if (holdout["chip"] != private["chip"] or q in {n.flow for n in nodes}
                or not holdout["automatically_qualified_pending_original_review"]
                or not holdout["confirmed_detached_droplets_in_originals"]):
            raise ValueError("A qualified held-out setting on the current chip is required")
        observed = holdout["conditional_diameter_um"]
        evidence = dict(flow_ul_min=q, observed_um=observed, predictions={})
        for method, _, forward in replay_proposals(nodes, reference, [q], start, target, width, tolerance, max_step):
            predicted = forward.get(q)
            if predicted is not None:
                evidence["predictions"][method] = dict(diameter_um=predicted, error_um=abs(predicted-observed))
    return dict(chip=private["chip"], target_um=target, tolerance_um=tolerance, start=list(start),
        measured_calibration_nodes=[asdict(n) for n in nodes],
        flow_domain="recorded fixed-water slice used only for inverse demonstration",
        outcomes_by_model=outcomes,
        independent_forward_check=evidence,actual_outcome_at_calculated_flow=None,hardware_operations=0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--private-example", type=Path)
    parser.add_argument("--private-holdout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-width-um", type=float, default=50.)
    parser.add_argument("--tolerance-um", type=float, default=.5)
    parser.add_argument("--relative-tolerance", type=float,
                        help="Fraction of each target diameter, overriding --tolerance-um for historical replay.")
    parser.add_argument("--start", nargs=2, type=float, metavar=("OIL", "WATER"), action="append",
                        help="Use this exact archived starting flow. Repeat to compare multiple anchors.")
    parser.add_argument("--max-step", type=float, default=22.)
    parser.add_argument("--example-target-um", type=float, default=78.60)
    parser.add_argument("--example-tolerance-um", type=float, default=.35)
    args = parser.parse_args(argv)
    if args.private_holdout and not args.private_example:
        parser.error("--private-holdout requires --private-example")
    if args.relative_tolerance is not None and not 0 < args.relative_tolerance < 1:
        parser.error("--relative-tolerance must be strictly between zero and one")
    raw = read(args.shared)
    framework = raw.get("framework",raw)
    starts = tuple(tuple(q) for q in (args.start or []))
    rows = benchmark(framework, args.reference_width_um, args.tolerance_um, args.max_step,
                     starts=starts, relative_tolerance=args.relative_tolerance)
    example = (current_chip_example(framework,read(args.private_example),args.example_target_um,
               args.reference_width_um,args.example_tolerance_um,args.max_step,
               read(args.private_holdout) if args.private_holdout else None) if args.private_example else None)
    report = dict(schema="historical-first-action-replay-v2", source_sha256=sha256(args.shared),
        frozen_framework=framework["generation"], historical_chips=framework["training_chips"],
        normalized_source_domain=framework["measurement_domain"], quality_scope=framework["quality_scope"],
        reference_width_um=args.reference_width_um,
        tolerance_um=args.tolerance_um if args.relative_tolerance is None else None,
        relative_tolerance=args.relative_tolerance, starts=starts, max_step_ul_min=args.max_step,
        code_sha256={str(path.relative_to(Path(__file__).resolve().parents[1])):sha256(path) for path in (
            Path(__file__).resolve(), Path(__file__).resolve().parents[1] /
            "backend/pid_control/model_library/steady_goal_transfer.py", Path(__file__).resolve().parents[1] /
            "backend/pid_control/model_library/local_transition_goal.py")},
        private_example_sha256=sha256(args.private_example) if args.private_example else None,
        private_holdout_sha256=sha256(args.private_holdout) if args.private_holdout else None,
        target_design="Same cases with one or two calibration nodes; outside all calibration diameter bands. "
                      "Withheld measured diameter is supplied as goal; its setting is one of several common archived "
                      "options and hidden from the solver. The additional calibration setting is picked by flow distance alone.",
        result_scope="Historical steady optical replay grid only; independent restart and transient response data absent.",
        local_expert_score_scope="Peer residuals exclude the entire test chip. In-band scores are model-based. "
                                "A suggested probe uses one additional calibration. Its archived endpoint is scored "
                                "separately from direct MPC hits. No follow-up action or physical pump operation occurs.",
        match_scale_log=.02, events_are_new_pump_transactions=False,
        case_manifest_sha256=digest([dict(chip=r["chip"],start=r["start"],
            target_source=r["hidden_target_source_flow"],budget=r["calibration_budget"])
            for r in rows if r["method"]=="local_only"]),
        results=summarize(rows), directional_results=summarize_directions(rows),
        current_chip_inverse_example=example, cases=rows,
        physical_target_tracking_verified=False,hardware_operations=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(report["results"],ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
