"""Frozen, paired offline optimization of a reviewed fixed-Q2 survey model."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import warnings

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.survey_counterfactual import ConditionalSurveyPath
from backend.pid_control.survey_dynamics import (
    SurveySimulationProfile,
    fit_survey_dynamics,
    validate_survey_dynamics,
)
from tools.survey_repair_study import ConditionalPlant, simulate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def calibration(path, scenario, seed, holds):
    plant = ConditionalPlant(path, scenario, 100.0, seed)
    commands = [dict(time_s=0.0, q1=100.0)]
    samples = []
    for flow, seconds in holds:
        if flow != plant.q:
            assert abs(flow - plant.q) <= 2
            plant.commit(flow)
            commands.append(dict(time_s=plant.now, q1=plant.q))
        for _ in range(seconds // 10):
            start, end, measured, _ = plant.advance(10.0)
            # Fitting sees only actual input times and observed window means.
            samples.append(dict(start_s=start, end_s=end, measured_um=measured))
    volume = plant.delivery + [55.0, 10.0]
    assert max(volume) <= 1000 and plant.now + 30 <= 480
    return dict(
        samples=samples,
        commands=commands,
        elapsed_with_stop_s=plant.now + 30,
        volume_with_stop_upper_ul=volume.tolist(),
        real_hardware_used=False,
    )


def summary(results):
    groups = []
    for scenario in sorted({r["scenario"]["name"] for r in results}):
        for start in (90.0, 100.0, 110.0):
            rows = [r for r in results if r["scenario"]["name"] == scenario and r["start_q1"] == start]
            groups.append(
                dict(
                    scenario=scenario,
                    start_q1=start,
                    cases=len(rows),
                    passed=sum(r["conditional_success"] for r in rows),
                )
            )
    return dict(
        cases=len(results),
        passed=sum(r["conditional_success"] for r in results),
        groups=groups,
        mean_transactions=float(np.mean([r["transactions"] for r in results])),
        mean_abs_final_error_um=float(np.mean([abs(r["last_true_um"] - r["target_um"]) for r in results])),
        failures=dict(Counter(k for r in results for k in r["failed_criteria"])),
    )


def run(args):
    args.output.mkdir(exist_ok=False)
    previous = args.analysis_root / "one_target_fit_simulation_v1"
    proto = read(previous / "fit_protocol.json")
    points = read(previous / "source_points.json")
    high = [p for p in points if p["q1"] >= 90]
    path = ConditionalSurveyPath(
        tuple(p["q1"] for p in high),
        tuple(p["assumed_equivalent_diameter_um"] for p in high),
        20.0,
        str(previous / "source_points.json"),
    )
    def steady(q):
        return path.diameter(q, 20.0)
    scenarios = proto["scenarios"]
    baseline = SurveySimulationProfile(noise_contract="relative_window_proxy_percent")
    profiles = dict(
        explicit_mean=SurveySimulationProfile(),
        identified=SurveySimulationProfile(),
        identified_smooth=SurveySimulationProfile(
            observer_noise_floor_um=0.05,
            observer_bias_walk_um=0.015,
            observer_transient_std_um=0.1,
            transaction_penalty_um2=0.03,
            move_weight=0.05,
            inner_zone_fraction=0.15,
        ),
        identified_conservative=SurveySimulationProfile(
            observer_noise_floor_um=0.1,
            observer_bias_walk_um=0.03,
            observer_transient_std_um=0.2,
            transaction_penalty_um2=0.05,
            move_weight=0.08,
            inner_zone_fraction=0.1,
        ),
    )
    sources = [
        Path(__file__),
        Path("tools/survey_repair_study.py"),
        Path("backend/pid_control/survey_dynamics.py"),
        Path("backend/pid_control/predictive_feedback.py"),
        Path("backend/pid_control/model_observer.py"),
        previous / "fit_protocol.json",
        previous / "source_points.json",
    ]
    bindings = {str(p.resolve()): digest(p) for p in sources}
    protocol = dict(
        schema="survey-optimization-paired-v1",
        input_day="2026-11-12",
        analysis_day="2026-11-13",
        target_band_half_width_um=0.5,
        hold_seconds=120,
        required_hold_fraction=0.9,
        calibration_only_uses_observed_means=True,
        candidates={k: asdict(v) for k, v in profiles.items()},
        unit_pair_seeds="51000+1000*repeat+100*scenario_index+integer_start, repeats0..9, matches prior120",
        selection_seeds="151000+1000*repeat+100*scenario_index+integer_start, repeats0..2",
        validation_seeds="251000+1000*repeat+100*scenario_index+integer_start, repeats0..9",
        range_seeds="351000+10000*target_index+1000*repeat+100*scenario_index+integer_start, repeats0..4",
        range_targets_um=[72.0, 72.5, 73.0, 73.5, 74.0, 74.5],
        selection_rule="max pass count, then worst group fraction, then fewer transactions, then less final error",
        range_display_rule="per target >=90percent total, nominal all pass, each scenario/start >=4/5; discrete synthetic evidence only",
        source_sha256=bindings,
        physical_measurement_accepted=False,
        actual_device_operations=0,
    )
    write(args.output / "protocol_before_run.json", protocol)
    fits = {}
    for si, scenario in enumerate(scenarios):
        training = calibration(path, scenario, 71000 + si, [(100, 60), (102, 70), (100, 70), (98, 70), (100, 120)])
        validation = calibration(path, scenario, 81000 + si, [(100, 60), (98, 120), (100, 120)])
        fit = fit_survey_dynamics(training["samples"], training["commands"], steady)
        check = validate_survey_dynamics(fit, validation["samples"], validation["commands"], steady)
        fits[scenario["name"]] = dict(fit=fit, validation=check)
        write(
            args.output / f"dynamics_{scenario['name']}.json",
            dict(training=training, validation=validation, fit=fit, check=check),
        )
    write(args.output / "identified_dynamics.json", fits)
    results_dir = args.output / "cases"
    results_dir.mkdir()
    warning_counts = Counter()

    def execute(stage, tag, scenario, start, target, seed, profile):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = simulate(path, points, scenario, start, target, seed, profile=profile)
        warning_counts.update(f"{w.category.__name__}: {w.message}" for w in caught)
        assert (
            result["elapsed_with_stop_reserve_s"] <= 480 + 1e-9
            and max(result["commanded_volume_upper_ul"]) <= 1000 + 1e-9
        )
        assert result["actual_device_operations"] == 0
        assert all(w["flow_q2"] == 20 and 90 <= w["flow_q1"] <= 110 for w in result["windows"])
        assert all(
            abs(b["flow_q1"] - a["flow_q1"]) <= 2 + 1e-7 for a, b in zip(result["windows"], result["windows"][1:])
        )
        name = f"{stage}_{tag}_{scenario['name']}_q{int(start)}_d{target:g}_seed{seed}"
        write(results_dir / f"{name}.json", result)
        return dict(
            name=name,
            seed=seed,
            variant=tag,
            scenario=scenario,
            start_q1=start,
            target_um=target,
            conditional_success=result["conditional_success"],
            strict_hold=result["strict_hold"],
            transactions=result["transactions"],
            last_true_um=result["windows"][-1]["scoring_true_um"],
            final_q1=result["final_q1"],
            elapsed_with_stop_reserve_s=result["elapsed_with_stop_reserve_s"],
            commanded_volume_upper_ul=result["commanded_volume_upper_ul"],
            failed_criteria=[
                k
                for k in ("source_coverage_fraction", "true_band_fraction", "measured_band_fraction")
                if result["strict_hold"][k] < 0.9
            ],
        )

    def adapted(name, scenario):
        chosen = profiles[name]
        fit = fits[scenario["name"]]
        if name != "explicit_mean" and fit["validation"]["conditional_fit_usable"]:
            chosen = replace(chosen, **{k: fit["fit"][k] for k in ("tau_s", "delay_s", "gain_scale")})
        return chosen

    paired = []
    old = {
        (r["seed"], r["start_q1"]): r
        for r in read(args.analysis_root / "target74_repeated_20261113_v1/simulation_summary.json")
    }
    for tag, profile in (
        ("legacy", replace(baseline, noise_contract="legacy_um_as_cv")),
        ("corrected_units", baseline),
        ("explicit_mean", profiles["explicit_mean"]),
    ):
        rows = []
        for ri in range(10):
            for si, scenario in enumerate(scenarios):
                for start in (90.0, 100.0, 110.0):
                    seed = 51000 + 1000 * ri + 100 * si + int(start)
                    row = execute("unit_pair", tag, scenario, start, 74.0, seed, profile)
                    if tag == "legacy":
                        prior = old[(seed, start)]
                        assert row["conditional_success"] == prior["conditional_success"]
                        assert abs(row["final_q1"] - prior["final_q1"]) < 1e-8
                        assert row["transactions"] == prior["transactions"]
                    rows.append(row)
            print(
                json.dumps(
                    dict(
                        stage="unit_pair", variant=tag, round=ri + 1, passed=sum(r["conditional_success"] for r in rows)
                    )
                ),
                flush=True,
            )
        write(args.output / f"paired_{tag}.json", rows)
        paired.append(dict(variant=tag, **summary(rows)))
    write(args.output / "unit_pair_summary.json", paired)
    pilot = []
    for name in profiles:
        rows = []
        for ri in range(3):
            for si, scenario in enumerate(scenarios):
                for start in (90.0, 100.0, 110.0):
                    rows.append(
                        execute(
                            "pilot",
                            name,
                            scenario,
                            start,
                            74.0,
                            151000 + 1000 * ri + 100 * si + int(start),
                            adapted(name, scenario),
                        )
                    )
        s = dict(variant=name, **summary(rows))
        pilot.append(s)
        write(args.output / f"pilot_{name}.json", rows)
        print(json.dumps(dict(stage="pilot", variant=name, passed=s["passed"], cases=s["cases"])), flush=True)
    selected = max(
        pilot,
        key=lambda r: (
            r["passed"],
            min(g["passed"] / g["cases"] for g in r["groups"]),
            -r["mean_transactions"],
            -r["mean_abs_final_error_um"],
        ),
    )["variant"]
    write(
        args.output / "selection_frozen_before_validation.json",
        dict(selected=selected, pilot=pilot, selection_seeds_distinct_from_validation=True, physical_validated=False),
    )
    validation_rows = []
    for tag in ("corrected_units", selected):
        rows = []
        for ri in range(10):
            for si, scenario in enumerate(scenarios):
                for start in (90.0, 100.0, 110.0):
                    rows.append(
                        execute(
                            "validation",
                            tag,
                            scenario,
                            start,
                            74.0,
                            251000 + 1000 * ri + 100 * si + int(start),
                            baseline if tag == "corrected_units" else adapted(tag, scenario),
                        )
                    )
            print(
                json.dumps(
                    dict(
                        stage="validation",
                        variant=tag,
                        round=ri + 1,
                        passed=sum(r["conditional_success"] for r in rows),
                    )
                ),
                flush=True,
            )
        write(args.output / f"validation_{tag}.json", rows)
        validation_rows.append(dict(variant=tag, **summary(rows)))
    write(args.output / "validation_summary.json", validation_rows)
    range_summary = []
    for ti, target in enumerate(protocol["range_targets_um"]):
        for tag in ("corrected_units", selected):
            rows = []
            for ri in range(5):
                for si, scenario in enumerate(scenarios):
                    for start in (90.0, 100.0, 110.0):
                        rows.append(
                            execute(
                                "range",
                                tag,
                                scenario,
                                start,
                                target,
                                351000 + 10000 * ti + 1000 * ri + 100 * si + int(start),
                                baseline if tag == "corrected_units" else adapted(tag, scenario),
                            )
                        )
            s = dict(target_um=target, variant=tag, **summary(rows))
            s["conditional_display_criterion_passed"] = bool(
                s["passed"] / s["cases"] >= 0.9
                and all(g["passed"] == g["cases"] for g in s["groups"] if g["scenario"] == "matched")
                and all(g["passed"] >= 4 for g in s["groups"])
            )
            range_summary.append(s)
            write(args.output / f"range_{tag}_d{target:g}.json", rows)
            print(
                json.dumps(dict(stage="range", target=target, variant=tag, passed=s["passed"], cases=s["cases"])),
                flush=True,
            )
    write(args.output / "range_summary.json", range_summary)
    write(args.output / "numerical_warning_counts.json", dict(warning_counts))
    assert all(digest(Path(p)) == h for p, h in bindings.items())
    write(
        args.output / "completion.json",
        dict(
            completed=True,
            paired=paired,
            selected=selected,
            validation=validation_rows,
            range=range_summary,
            hardware_operations=0,
            physical_measurement_accepted=False,
            source_bindings_verified=True,
            case_count=360 + 144 + 240 + 720,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
