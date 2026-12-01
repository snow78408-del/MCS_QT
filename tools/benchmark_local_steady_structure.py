"""Replay the same private fits with and without transferred steady shapes."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.models import digest
from backend.pid_control.model_library.steady_specialization import (
    OfflineSteadyMPC, SteadyNode, specialize, train_framework,
)
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from backend.vision.review_dataset import sha256


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check_sources(archive: dict) -> None:
    for source, expected in archive["source_sha256"].items():
        if sha256(Path(source)) != expected:
            raise ValueError(f"Archived source changed: {source}")


def cohort_tasks(cohort: dict) -> dict[str, list[SteadyNode]]:
    tasks = {}
    for chip in cohort["chips"]:
        if not chip["donor_eligible"]:
            continue
        usable = [
            replace(SteadyNode(**row["node"]), flow=tuple(row["recorded_flow"]))
            for row in chip["attempts"]
            if row["state"] == "usable" and row["node"] and row["recorded_flow"][1] == 20.
        ]
        if len(usable) >= 2:
            tasks[chip["chip"]] = sorted(usable, key=lambda n: n.flow[0])
    return tasks


def controllers(framework: dict, nodes: list[SteadyNode]) -> dict[str, OfflineSteadyMPC]:
    # Use the same fixed algorithmic kernel in both arms. Only the shared arm
    # has the historical records needed to determine a normalized shape.
    common = {k: v for k, v in framework.items() if k != "generation"}
    common.update(kernel_scale=.25, ridge=.02)
    neutral = dict(common, training_records=[], training_chips=[], training_tasks=[])
    neutral["generation"] = digest(neutral)
    common["generation"] = digest(common)
    return {
        "private_only": OfflineSteadyMPC(specialize(neutral, nodes), adaptive=False),
        "public_structure": OfflineSteadyMPC(specialize(common, nodes, use_local_structure=True),
                                              adaptive=False),
    }


def comparison(nodes: list[SteadyNode], flow, observed: float, width: float,
               framework: dict, scope: str) -> dict:
    fitted = controllers(framework, nodes)
    structure = fitted["public_structure"].model["local_structure"]
    result = dict(
        chip=nodes[0].chip, scope=scope, flow=flow, observed_um=observed,
        calibration_flows=[n.flow for n in nodes], local_structure=structure, predictions={},
    )
    for method, controller in fitted.items():
        ratio, _ = controller.predict_steady_for_flow(flow)
        predicted = equivalent_sphere_diameter_px(ratio * width, width, width)
        relative_error = predicted / observed - 1.
        result["predictions"][method] = dict(
            predicted_um=predicted, signed_error_um=predicted - observed,
            within_one_percent=abs(relative_error) <= .01,
        )
    result["probe_on_scored_flow"] = fitted["public_structure"].recommend_calibration_probe(
        [flow], current_flow=nodes[0].flow)
    return result


def summaries(rows: list[dict]) -> dict:
    report = {}
    for scope in sorted({r["scope"] for r in rows}):
        selected = [r for r in rows if r["scope"] == scope]
        report[scope] = dict(
            chips=len({r["chip"] for r in selected}), points=len(selected),
            changed=sum(abs(r["predictions"]["private_only"]["predicted_um"]
                            - r["predictions"]["public_structure"]["predicted_um"]) > 1e-8
                        for r in selected),
            methods={
                method: dict(mae_um=mean(abs(r["predictions"][method]["signed_error_um"]) for r in selected),
                             within_one_percent=sum(r["predictions"][method]["within_one_percent"]
                                                    for r in selected))
                for method in ("private_only", "public_structure")
            },
        )
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", required=True, type=Path)
    parser.add_argument("--reference-replay", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--width-um", required=True, type=float,
                        help="Explicit optical conversion width for the supplementary fixed-water replay.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.width_um) or args.width_um <= 0:
        parser.error("width must be positive")

    cohort = read(args.cohort)
    reference = read(args.reference_replay)
    check_sources(cohort)
    check_sources(reference)
    tasks = cohort_tasks(cohort)
    fits = {f["fit"]: f for f in reference["fits"]}
    rows = []
    for case in reference["rows"]:
        fit = fits[case["fit"]]
        private = [SteadyNode(**row) for row in fit["models"]["private_only"]["training_records"]]
        shared = train_framework([nodes for chip, nodes in tasks.items() if chip != case["chip"]])
        result = comparison(private, case["flow"], case["observed_um"], fit["width_um"],
                            shared, case["scope"])
        rows.append(dict(result, observation_source=case["source"]))

    for chip, points in tasks.items():
        shared = train_framework([nodes for key, nodes in tasks.items() if key != chip])
        for before, held, after in zip(points, points[1:], points[2:]):
            width = args.width_um
            observed = equivalent_sphere_diameter_px(held.mean_ratio * width, width, width)
            result = comparison([before, after], held.flow, observed, width, shared,
                                "two_neighbor_nodes_retrospective")
            rows.append(dict(result, observation_source=str(args.cohort)))

    summary = summaries(rows)
    output = dict(
        schema="local-steady-structure-replay-v1", hardware_operations=0,
        source_sha256={str(path): sha256(path) for path in (args.cohort, args.reference_replay)},
        donor_chips=sorted(tasks), width_um=args.width_um, physical_accuracy_independently_validated=False,
        retrospective_size_scope="conditional optical equivalent diameter at the declared common width",
        closed_loop_validated=False, summary=summary, rows=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(output, handle, ensure_ascii=False, allow_nan=False, indent=2)
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
