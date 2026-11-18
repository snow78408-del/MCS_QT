"""Offline MPC arrival and hold checks from an initially off-target workpoint."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.orchestrator.mpc_target import MPCTargetTracker, TargetTrackingSettings
from backend.pid_control.model_library.offline_control import SimulationCase
from backend.vision.review_dataset import sha256
from tools.benchmark_adaptive_predictive import cases, run_case, write


PROFILE = dict(
    mpc=dict(horizon=6, minimum_prediction_horizon_s=160.0, move_weight=0.3),
    learning=dict(minimum_windows=6, maximum_relative_step=0.1, validation_improvement_fraction=0.1),
)


def evaluate_target(result: dict, settings: TargetTrackingSettings | None = None) -> dict:
    rows = result["windows"]
    target = rows[0]["target_um"]
    # The baseline is measured before any control move. The independent plant
    # starts at a declared 75 um, while the first period is separately noisy.
    tracker = MPCTargetTracker(target, result["baseline_measured_um"], 60.0, settings)
    history = []
    committed_at = None
    transaction = 0
    for index, row in enumerate(rows):
        if tracker.phase in {"succeeded", "timed_out"}:
            break
        valid = committed_at is None or row["start_s"] >= committed_at + 5.0
        period = dict(
            window_start=row["start_s"],
            window_end=row["end_s"],
            source_start=row["start_s"] + 0.01,
            source_end=row["end_s"] - 0.01,
            mean_um=row["measurement_um"],
            cv_percent=1.5,
            invalid_fraction=0.0,
            max_source_gap_s=0.1,
            valid_frames=100,
            complete=True,
            measurement_valid=valid,
            q1=row["current_flows"][0],
            q2=row["current_flows"][1],
        )
        outcome = tracker.observe(period, now=row["end_s"])
        history.append(dict(end_s=row["end_s"], outcome=outcome))
        if tracker.phase in {"succeeded", "timed_out"}:
            break
        if row["transaction_committed"]:
            transaction += 1
            committed_at = row["end_s"]
            after = rows[index + 1]["current_flows"]
            tracker.record_transaction(f"committed-{transaction}", committed_at, row["current_flows"], after)
    outcome = tracker.advance(min(rows[-1]["end_s"], tracker.deadline))
    hold_start = outcome["hold_started_at"]
    scored = [r for r in rows if hold_start is not None and hold_start < r["end_s"] <= hold_start + 120.0]
    return dict(
        outcome=outcome,
        history=history,
        scoring_truth_hold_fraction=float(np.mean([r["scoring_abs_error_um"] <= tracker.tolerance_um for r in scored]))
        if scored
        else None,
        measurement_quality_source="declared synthetic window quality, independent of camera qualification",
        synthetic_test_only=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[481, 482, 483])
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--penalties", type=float, nargs="+")
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--restart-cases-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = [
        Path(__file__),
        Path("tools/benchmark_adaptive_predictive.py"),
        Path("backend/orchestrator/mpc_target.py"),
        Path("backend/pid_control/adaptive_predictive.py"),
        Path("backend/pid_control/predictive_feedback.py"),
        Path("backend/pid_control/model_library/offline_control.py"),
        Path("backend/pid_control/restart_response.py"),
        Path("backend/pid_control/restart_identification.py"),
        Path("backend/pid_control/model_observer.py"),
        Path("backend/orchestrator/steady_window.py"),
        Path("tools/fit_restart_response.py"),
    ]
    frozen = args.output / "frozen_source"
    frozen.mkdir()
    for path in source:
        shutil.copyfile(path, frozen / path.name)
    worlds = [c for c in cases() if not args.development_only or c.split == "development"]
    if args.restart_cases_only:
        worlds = [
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
                "biphasic_slow_delivery",
                "verification",
                restart_um=3.5,
                restart_tau_s=10.0,
                restart_rebound_um=-2.0,
                restart_rebound_tau_s=80.0,
                tau_second_s=(35.0, 50.0),
                curvature=0.0,
            ),
        ]
    targets = [72.5, 77.0]
    profiles = [
        dict(name="previous", mpc={}, learning={}),
        dict(PROFILE, name="selected"),
        dict(PROFILE, name="tracking_penalty", tracking=dict(move_weight=2.0)),
    ]
    if args.penalties:
        profiles = [
            dict(PROFILE, name=f"transaction_{penalty:g}", transaction_penalty_um2=penalty)
            for penalty in args.penalties
        ]
    if args.profiles:
        profiles = json.loads(args.profiles.read_text(encoding="utf-8"))
    profiles = [dict(profile, diameter_deadband=1.0) for profile in profiles]
    write(
        args.output / "protocol.json",
        dict(
            cases=[asdict(c) for c in worlds],
            targets_um=targets,
            profiles=profiles,
            seeds=args.seeds,
            acquisition_timeout_s=300.0,
            hold_s=120.0,
            tolerance_um=1.0,
            source_sha256={str(p.resolve()): sha256(p) for p in source},
            synthetic_test_only=True,
            actual_device_operations=0,
        ),
    )
    summaries = []
    for profile in profiles:
        for world in worlds:
            for target in targets:
                for seed in args.seeds:
                    result = run_case(world, seed, "parameter_adaptive_mpc", 600, profile, target_um=target)
                    assessment = evaluate_target(result)
                    result["target_tracking"] = assessment
                    name = f"{profile['name']}_{world.name}_{target:g}_{seed}"
                    write(args.output / f"{name}.json", result)
                    summary = dict(
                        name=name,
                        profile=profile["name"],
                        case=world.name,
                        target_um=target,
                        seed=seed,
                        outcome=assessment["outcome"],
                        scoring_truth_hold_fraction=assessment["scoring_truth_hold_fraction"],
                        control_summary=result["summary"],
                    )
                    summaries.append(summary)
        selected = [r for r in summaries if r["profile"] == profile["name"]]
        print(
            json.dumps(
                dict(
                    profile=profile["name"],
                    runs=len(selected),
                    succeeded=sum(r["outcome"]["phase"] == "succeeded" for r in selected),
                    active_arrivals=sum(
                        r["outcome"]["phase"] == "succeeded" and r["outcome"]["active_arrival_proven"] for r in selected
                    ),
                )
            ),
            flush=True,
        )
    write(args.output / "summary.json", summaries)


if __name__ == "__main__":
    main()
