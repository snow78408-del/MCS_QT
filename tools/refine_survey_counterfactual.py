"""Counterfactual control refinement; original replay and source records stay intact."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.survey_counterfactual import ConditionalSurveyPath, score_hold_windows
from tools.review_survey_geometry import read, write, digest
from tools.survey_repair_study import simulate


def run(study: Path) -> None:
    output = study / "refined_control_v3"
    output.mkdir(exist_ok=False)
    data = read(study / "conditional_private_range.json")
    high = [p for p in data["points"] if p["q1"] >= 90.0]
    path = ConditionalSurveyPath(
        tuple(p["q1"] for p in high),
        tuple(p["assumed_equivalent_diameter_um"] for p in high),
        20.0,
        str(study / "conditional_private_range.json"),
    )
    protocol = read(study / "simulation_protocol.json")
    scenarios = protocol["scenarios"] + [
        dict(name="matched_dynamics", tau_s=30.0, delay_s=10.0, gain=1.0, bias_um=0.0, noise_um=0.1)
    ]
    write(
        output / "protocol.json",
        dict(
            source_range_sha256=digest(study / "conditional_private_range.json"),
            controller_source_sha256=digest(Path("backend/pid_control/predictive_feedback.py")),
            actual_measurement_accepted=False,
            private_establishment_assumed=True,
            real_hardware_used=False,
            inner_target_zone_fraction=0.3,
            reason="keep nominal output inside inner30percent of tolerance band, retaining noise margin",
            time_budget="each next observation reserves4s transaction and30s stop within480s",
            score="time-weighted120s; unknown gaps and missing measurements reduce band fraction; >=90percent for truth and measurement",
            scenarios=scenarios,
            targets=protocol["targets_um"],
            starts=[90.0, 110.0],
            seed_policy="same seeds for paired first3 scenarios; declared new seeds for matched dynamics",
            development_only=True,
            new_independent_physical_validation=False,
        ),
    )
    baseline = []
    for row in read(study / "simulation_summary.json"):
        result = read(study / f"{row['name']}.json")
        baseline.append(
            dict(
                name=row["name"], score=score_hold_windows(result["windows"], result["elapsed_s"], result["target_um"])
            )
        )
    write(output / "baseline_strict_rescore.json", baseline)
    summaries = []
    for si, scenario in enumerate(scenarios):
        for start in (90.0, 110.0):
            for ti, target in enumerate(protocol["targets_um"]):
                result = simulate(
                    path,
                    data["points"],
                    scenario,
                    start,
                    target,
                    1000 + 100 * si + int(start) + ti,
                    relative_zone_fraction=0.3,
                )
                name = f"{scenario['name']}_start{int(start)}_target{ti}"
                write(output / f"{name}.json", result)
                summaries.append(dict(name=name, **{k: v for k, v in result.items() if k != "windows"}))
        print(f"refined scenario {scenario['name']}: {len(summaries)} runs", flush=True)
    write(output / "summary.json", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    run(parser.parse_args().study)
