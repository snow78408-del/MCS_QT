"""Paired diameter-band MPC evaluation with long-run production and restart counts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.orchestrator.mpc_target import TargetTrackingSettings
from backend.pid_control.model_library.offline_control import SimulationCase
from backend.vision.review_dataset import sha256
from tools.benchmark_adaptive_predictive import cases, run_case, write
from tools.benchmark_target_attainment import evaluate_target, PROFILE


def candidate_profiles() -> list[dict]:
    reference = dict(PROFILE, name="reference_absolute", diameter_deadband=1.0, transaction_penalty_um2=0.3)
    band = dict(PROFILE, name="production_band", relative_tolerance=0.05, transaction_penalty_um2=0.3)
    channel = dict(
        band,
        name="production_channel",
        learning=dict(
            channel_coefficients=True,
            minimum_windows=8,
            maximum_windows=24,
            update_interval_s=20.0,
            maximum_relative_step=0.3,
            validation_improvement_fraction=0.1,
            forgetting_time_s=180.0,
        ),
    )
    return [reference, band, channel]


def scenario_cases(seed: int, randomized: int) -> list[SimulationCase]:
    worlds = cases() + [
        SimulationCase(
            "biphasic_recovery",
            "verification",
            restart_um=3.0,
            restart_tau_s=14.0,
            restart_rebound_um=-1.7,
            restart_rebound_tau_s=65.0,
            curvature=0.0,
        ),
        SimulationCase(
            "biphasic_slow",
            "verification",
            restart_um=3.5,
            restart_tau_s=10.0,
            restart_rebound_um=-2.0,
            restart_rebound_tau_s=80.0,
            tau_second_s=(35.0, 50.0),
            curvature=0.0,
        ),
    ]
    rng = np.random.default_rng(seed)
    for index in range(randomized):
        worlds.append(
            SimulationCase(
                f"random_{seed}_{index}",
                "verification",
                tau_first_s=tuple(rng.uniform(5.0, 18.0, 2)),
                tau_second_s=tuple(rng.uniform(20.0, 65.0, 2)),
                transport_delay_s=float(rng.uniform(5.0, 22.0)),
                q1_gain=float(rng.uniform(-0.25, -0.09)),
                q2_gain=float(rng.uniform(0.3, 0.85)),
                curvature=float(rng.uniform(0.0, 0.007)),
                restart_um=float(rng.uniform(-1.0, 1.0)),
                restart_tau_s=float(rng.uniform(20.0, 65.0)),
                drift_um_per_s=float(rng.uniform(-0.001, 0.001)),
                missing_period_ends_s=(180, 540, 870) if index % 2 else (),
            )
        )
    return worlds


def score_run(result: dict) -> dict:
    policy = TargetTrackingSettings(relative_tolerance=0.05, maximum_cv_percent=None)
    goal = evaluate_target(result, policy)
    rows = result["windows"]
    long_policy = TargetTrackingSettings(
        relative_tolerance=0.05,
        maximum_cv_percent=None,
        acquisition_timeout_s=rows[-1]["end_s"] - rows[0]["start_s"] - policy.hold_s,
    )
    long_goal = evaluate_target(result, long_policy)
    target = rows[0]["target_um"]
    tolerance = 0.05 * target
    baseline = result["baseline_measured_um"]
    initial_inside = abs(baseline - target) <= tolerance
    qualified = goal["outcome"]["first_qualified_at"]
    tail = [r for r in rows if r["end_s"] > rows[-1]["end_s"] - 600.0]
    truth = float(np.mean([r["scoring_abs_error_um"] <= tolerance for r in tail]))
    measured = sum(
        r["measurement_um"] is not None and abs(r["measurement_um"] - target) <= tolerance for r in tail
    ) / len(tail)
    goal_pass = goal["outcome"]["phase"] == "succeeded"
    hold_truth = goal["scoring_truth_hold_fraction"]
    genuine = goal_pass and hold_truth is not None and hold_truth >= 0.9 and truth >= 0.9 and measured >= 0.9
    long_truth = long_goal["scoring_truth_hold_fraction"]
    long_pass = (
        long_goal["outcome"]["phase"] == "succeeded"
        and long_truth is not None
        and long_truth >= 0.9
        and truth >= 0.9
        and measured >= 0.9
    )
    return dict(
        target_um=target,
        tolerance_um=tolerance,
        initial_in_band=initial_inside,
        goal=goal["outcome"],
        long_run_goal=long_goal["outcome"],
        long_run_hold_truth_fraction=long_truth,
        long_run_production_passed=long_pass,
        tail_windows=len(tail),
        tail_truth_band_fraction=truth,
        tail_measured_band_fraction=measured,
        first_hold_truth_fraction=hold_truth,
        sustained_production_passed=genuine,
        active_production_passed=genuine and not initial_inside,
        transactions_after_first_qualification=sum(
            r["transaction_committed"] for r in rows if qualified is not None and r["end_s"] > qualified
        ),
        mean_absolute_error_um=float(np.mean([r["scoring_abs_error_um"] for r in rows])),
        frozen_prediction_rmse_um=result["summary"]["forecast_rmse_um"],
        transactions=result["summary"]["transactions"],
        parameter_updates=result["summary"]["parameter_updates"],
    )


def aggregate(rows: list[dict]) -> dict:
    active = [r for r in rows if not r["production"]["initial_in_band"]]
    return dict(
        runs=len(rows),
        sustained_passed=sum(r["production"]["sustained_production_passed"] for r in rows),
        long_run_passed=sum(r["production"]["long_run_production_passed"] for r in rows),
        initially_outside=len(active),
        active_sustained_passed=sum(r["production"]["active_production_passed"] for r in active),
        mean_transactions=float(np.mean([r["production"]["transactions"] for r in rows])),
        mean_transactions_after_qualification=float(
            np.mean([r["production"]["transactions_after_first_qualification"] for r in rows])
        ),
        mean_absolute_error_um=float(np.mean([r["production"]["mean_absolute_error_um"] for r in rows])),
        mean_prediction_rmse_um=float(np.mean([r["production"]["frozen_prediction_rmse_um"] for r in rows])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--cases-file", type=Path, help="pre-registered synthetic SimulationCase array")
    parser.add_argument("--seeds", type=int, nargs="+", default=[611])
    parser.add_argument("--generation-seed", type=int, default=610)
    parser.add_argument("--randomized", type=int, default=2)
    parser.add_argument("--targets", type=float, nargs="+", default=[71.0, 80.0])
    parser.add_argument("--duration", type=int, default=1200)
    parser.add_argument("--restart-profile", type=Path, required=True)
    args = parser.parse_args()
    if (
        not 600 <= args.duration <= 1800
        or args.duration % 10
        or not 0 <= args.randomized <= 20
        or len(set(args.seeds)) != len(args.seeds)
        or any(not np.isfinite(t) or t <= 0 for t in args.targets)
    ):
        parser.error("bounded virtual duration, distinct seeds and positive targets required")
    args.output.mkdir(parents=True, exist_ok=False)
    profiles = json.loads(args.profiles.read_text(encoding="utf-8")) if args.profiles else candidate_profiles()
    recovery = json.loads(args.restart_profile.read_text(encoding="utf-8"))
    if recovery.get("synthetic_test_only") is not True:
        parser.error("this synthetic comparison requires its declared synthetic recovery prior")
    if args.cases_file is not None:
        if args.randomized:
            parser.error("explicit cases require --randomized 0")
        worlds = [SimulationCase(**values) for values in json.loads(args.cases_file.read_text(encoding="utf-8"))]
        if not 1 <= len(worlds) <= 30 or len({case.name for case in worlds}) != len(worlds):
            parser.error("one to thirty uniquely named registered cases required")
    else:
        worlds = scenario_cases(args.generation_seed, args.randomized)
    files = [
        Path(__file__),
        Path("tools/benchmark_adaptive_predictive.py"),
        Path("tools/benchmark_target_attainment.py"),
        Path("backend/pid_control/adaptive_predictive.py"),
        Path("backend/pid_control/offline_recovery.py"),
        Path("backend/pid_control/response_path.py"),
        Path("backend/pid_control/historical_adapter.py"),
        Path("backend/pid_control/model_observer.py"),
        Path("backend/pid_control/predictive_feedback.py"),
        Path("backend/pid_control/restart_response.py"),
        Path("backend/orchestrator/mpc_target.py"),
        Path("backend/pid_control/model_library/offline_control.py"),
    ]
    frozen = args.output / "frozen_source"
    frozen.mkdir()
    for path in files:
        shutil.copyfile(path, frozen / path.name)
    write(
        args.output / "protocol.json",
        dict(
            schema="diameter-production-benchmark-v1",
            profiles=profiles,
            cases=[asdict(c) for c in worlds],
            registered_cases_sha256=sha256(args.cases_file) if args.cases_file else None,
            seeds=args.seeds,
            targets_um=args.targets,
            duration_s=args.duration,
            evaluation=asdict(TargetTrackingSettings(relative_tolerance=0.05, maximum_cv_percent=None)),
            tail_duration_s=600.0,
            minimum_tail_band_fraction=0.9,
            source_sha256={str(p.resolve()): sha256(p) for p in files},
            recovery_prior_sha256=sha256(args.restart_profile),
            recovery_used_only_for_biphasic_cohort=True,
            synthetic_test_only=True,
            actual_device_operations=0,
        ),
    )
    summaries = []
    for profile in profiles:
        directory = args.output / profile["name"]
        directory.mkdir()
        selected = []
        for world in worlds:
            effective = dict(profile)
            if world.name.startswith("biphasic"):
                effective["restart_model"] = recovery["model"]
            for target in args.targets:
                for seed in args.seeds:
                    result = run_case(world, seed, "parameter_adaptive_mpc", args.duration, effective, target_um=target)
                    production = score_run(result)
                    strict = evaluate_target(result)
                    two_percent = evaluate_target(
                        result, TargetTrackingSettings(relative_tolerance=0.02, maximum_cv_percent=None)
                    )
                    result.update(
                        production=production,
                        strict_one_um_replay=strict["outcome"],
                        two_percent_replay=two_percent["outcome"],
                    )
                    name = f"{world.name}_{target:g}_{seed}"
                    write(directory / f"{name}.json", result)
                    row = dict(
                        name=name,
                        case=world.name,
                        seed=seed,
                        target_um=target,
                        profile=profile["name"],
                        production=production,
                        strict_one_um_passed=strict["outcome"]["phase"] == "succeeded",
                        two_percent_passed=two_percent["outcome"]["phase"] == "succeeded",
                    )
                    summaries.append(row)
                    selected.append(row)
        write(directory / "summary.json", dict(profile=profile, aggregate=aggregate(selected), runs=selected))
        print(json.dumps(dict(profile=profile["name"], **aggregate(selected))), flush=True)
    write(args.output / "summary.json", summaries)


if __name__ == "__main__":
    main()
