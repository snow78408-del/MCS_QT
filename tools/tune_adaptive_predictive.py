"""Development-only offline tuning followed by frozen independent scenario checks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.models import digest
from backend.pid_control.model_library.offline_control import SimulationCase
from backend.vision.review_dataset import sha256
from tools.benchmark_adaptive_predictive import cases, run_case, write


def candidates() -> list[dict]:
    proposals = [dict(name="previous_profile", mpc={}, learning={})]
    learning = [
        ("gentle", dict(minimum_windows=8, maximum_relative_step=0.05, validation_improvement_fraction=0.1)),
        ("faster", dict(minimum_windows=6, maximum_relative_step=0.1, validation_improvement_fraction=0.1)),
        (
            "conservative",
            dict(
                minimum_windows=12,
                maximum_relative_step=0.1,
                update_interval_s=60.0,
                validation_improvement_fraction=0.2,
            ),
        ),
        (
            "short_memory",
            dict(minimum_windows=8, maximum_windows=24, maximum_relative_step=0.1, forgetting_time_s=180.0),
        ),
    ]
    controllers = [
        dict(horizon=6, minimum_prediction_horizon_s=120.0, move_weight=0.1),
        dict(horizon=8, minimum_prediction_horizon_s=160.0, move_weight=0.1),
        dict(horizon=8, minimum_prediction_horizon_s=240.0, move_weight=0.1),
        dict(horizon=6, minimum_prediction_horizon_s=160.0, move_weight=0.3),
    ]
    for name, settings in learning:
        for mpc in controllers:
            proposals.append(
                dict(
                    name=f"{name}_n{mpc['horizon']}_t{mpc['minimum_prediction_horizon_s']:g}_w{mpc['move_weight']:g}",
                    mpc=mpc,
                    learning=settings,
                )
            )
    for name, settings in learning[:2]:
        for walk in (0.15, 0.3):
            proposals.append(
                dict(
                    name=f"{name}_biaswalk{walk:g}",
                    mpc=dict(horizon=6, minimum_prediction_horizon_s=160.0, move_weight=0.1),
                    learning=settings,
                    observer=dict(bias_walk_std_um_per_10s=walk),
                )
            )
    return [dict(p, profile_id=digest(p)) for p in proposals]


def score(rows: list[dict]) -> dict:
    holds = [h for r in rows for h in r["phase_holds"]]
    complete = sum(h["complete_measured_hold"] for h in holds)
    times = [h["first_measured_60s_hold_s"] if h["first_measured_60s_hold_s"] is not None else 180.0 for h in holds]
    mae = float(np.mean([r["mae_um"] for r in rows]))
    transactions = float(np.mean([r["transactions"] for r in rows]))
    hold_time = float(np.mean(times))
    objective = mae + 1.5 * (1 - complete / len(holds)) + 0.002 * hold_time + 0.001 * transactions
    return dict(
        objective=objective,
        mae_um=mae,
        completed_holds=complete,
        holds=len(holds),
        mean_hold_time_with_180s_failure_cost=hold_time,
        mean_transactions=transactions,
        mean_decision_p50_ms=float(np.mean([r["decision_compute_p50_ms"] for r in rows])),
        mean_decision_p95_ms=float(np.mean([r["decision_compute_p95_ms"] for r in rows])),
        mean_total_compute_s=float(np.mean([r["elapsed_compute_s"] for r in rows])),
        parameter_updates=sum(r["parameter_updates"] for r in rows),
    )


def evaluate(output, stage, profile, worlds, seeds, method="parameter_adaptive_mpc"):
    directory = output / stage / profile["profile_id"]
    directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for world in worlds:
        for seed in seeds:
            result = run_case(world, seed, method, 600, profile)
            write(directory / f"{world.name}_{seed}.json", result)
            rows.append(result["summary"])
    result = dict(
        profile_id=profile["profile_id"],
        profile=profile,
        stage=stage,
        seeds=seeds,
        cases=[w.name for w in worlds],
        method=method,
        score=score(rows),
        runs=rows,
    )
    write(directory / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    files = [
        Path(__file__),
        root / "tools/benchmark_adaptive_predictive.py",
        root / "backend/pid_control/adaptive_predictive.py",
        root / "backend/pid_control/predictive_feedback.py",
        root / "backend/pid_control/model_library/offline_control.py",
    ]
    (args.output / "frozen_source").mkdir()
    for path in files:
        shutil.copyfile(path, args.output / "frozen_source" / path.name)
    profiles = candidates()
    development = [c for c in cases() if c.split == "development"]
    verification = [c for c in cases() if c.split == "verification"] + [
        SimulationCase(
            "new_mixed_transport",
            "verification",
            tau_first_s=(12.0, 18.0),
            tau_second_s=(25.0, 38.0),
            transport_delay_s=15.0,
            q1_gain=-0.16,
            q2_gain=0.58,
            curvature=0.002,
            restart_um=0.25,
        ),
        SimulationCase(
            "new_drift_restart",
            "verification",
            tau_second_s=(22.0, 35.0),
            drift_um_per_s=0.003,
            restart_um=0.8,
            restart_tau_s=45.0,
            curvature=0.003,
        ),
    ]
    write(
        args.output / "protocol.json",
        dict(
            schema="offline-adaptive-mpc-tuning-v1",
            profiles=profiles,
            development_cases=[asdict(c) for c in development],
            verification_cases=[asdict(c) for c in verification],
            first_round_seeds=[431],
            second_round_seeds=[432, 433],
            verification_seeds=[451, 452, 453],
            selection="development MAE +1.5 hold-failure fraction +.002 capped hold time +.001 transactions",
            failure_hold_time_cost_s=180.0,
            stage_two_top_profiles=4,
            known_verification_cases_previously_inspected=True,
            new_verification_cases=2,
            source_sha256={str(p): sha256(p) for p in files},
            synthetic_test_only=True,
            hardware_requested=False,
        ),
    )
    first = []
    for i, profile in enumerate(profiles):
        result = evaluate(args.output, "round1", profile, development, [431])
        first.append(result)
        print(
            json.dumps(
                dict(
                    stage="round1", profile=profile["name"], completed=i + 1, total=len(profiles), score=result["score"]
                )
            ),
            flush=True,
        )
    ranked = sorted(first, key=lambda r: (r["score"]["objective"], r["profile_id"]))
    top = [r["profile"] for r in ranked[:4]]
    if profiles[0]["profile_id"] not in {p["profile_id"] for p in top}:
        top.append(profiles[0])
    second = []
    for profile in top:
        result = evaluate(args.output, "round2", profile, development, [432, 433])
        second.append(result)
        print(json.dumps(dict(stage="round2", profile=profile["name"], score=result["score"])), flush=True)
    winner = min(second, key=lambda r: (r["score"]["objective"], r["profile_id"]))
    selected = winner["profile"]
    write(
        args.output / "selected_profile.json",
        dict(
            profile=selected,
            selected_before_verification=True,
            selection_stage="round2",
            training_case_names=[c.name for c in development],
            selection_score=winner["score"],
            source_code_sha256=sha256(root / "backend/pid_control/adaptive_predictive.py"),
        ),
    )
    variants = [
        ("fixed_mpc", dict(name="fixed", profile_id="fixed_mpc")),
        ("state_feedback_mpc", dict(name="state_feedback", profile_id="state_feedback_mpc")),
        ("parameter_adaptive_mpc", dict(profiles[0], profile_id="previous_adaptive")),
        ("parameter_adaptive_mpc", dict(selected, profile_id="selected_adaptive")),
    ]
    verified = []
    for method, profile in variants:
        result = evaluate(args.output, "verification", profile, verification, [451, 452, 453], method)
        verified.append(result)
        print(json.dumps(dict(stage="verification", profile=profile["name"], score=result["score"])), flush=True)
    write(args.output / "round1_summary.json", first)
    write(args.output / "round2_summary.json", second)
    write(args.output / "verification_summary.json", verified)
    write(
        args.output / "completion.json",
        dict(
            first_round_runs=sum(len(r["runs"]) for r in first),
            second_round_runs=sum(len(r["runs"]) for r in second),
            verification_runs=sum(len(r["runs"]) for r in verified),
            selected_profile=selected,
            synthetic_test_only=True,
            hardware_requested=False,
        ),
    )


if __name__ == "__main__":
    main()
