"""Target-free private calibration followed by multi-start arbitrary-target MPC."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.historical_adapter import HistoricalResponseAdapter, flow_features
from backend.orchestrator.mpc_target import TargetTrackingSettings
from backend.pid_control.model_library.offline_control import ORIGIN, SimulationCase, TwoLagPlant, synthetic_anchor
from backend.vision.review_dataset import sha256
from tools.benchmark_adaptive_predictive import controller_for, initialize, run_case, write
from tools.benchmark_production_band import score_run
from tools.benchmark_target_attainment import evaluate_target


ADAPTATION_FLOWS = [(60.0, 22.0), *[(a, b) for a in (50.0, 60.0, 70.0) for b in (20.0, 22.5, 25.0)]]
VALIDATION_FLOWS = [(55.0, 21.0), (55.0, 24.0), (65.0, 21.0), (65.0, 24.0)]
START_FLOWS = [(50.0, 20.0), ORIGIN, (70.0, 25.0)]
TARGET_FRACTIONS = (0.0, 0.1637, 0.3331, 0.5, 0.6813, 0.8479, 1.0)


def declared_families() -> list[SimulationCase]:
    return [SimulationCase("small_chip", "verification", reference_diameter_um=55.0,
                           q1_gain=-0.65, q2_gain=1.8, nonlinear_shape_um=0.8, restart_um=-0.3),
            SimulationCase("middle_chip", "verification", reference_diameter_um=85.0,
                           q1_gain=-1.0, q2_gain=2.8, nonlinear_shape_um=1.3, restart_um=-0.5),
            SimulationCase("large_chip", "verification", reference_diameter_um=120.0,
                           q1_gain=-1.4, q2_gain=3.8, nonlinear_shape_um=1.8, restart_um=-0.7)]


def capture_node(case: SimulationCase, seed: int, flow, noise_seed: int) -> dict:
    plant = TwoLagPlant(case, seed, noise_seed=noise_seed)
    rows = []
    transactions = 0
    volume = np.zeros(2)
    while np.max(abs(plant.command - flow)) > 1e-8:
        next_flow = plant.domain.next_step(plant.command, flow)
        # The production controller uses a two-unit transaction limit.
        delta = next_flow - plant.command
        next_flow = plant.command + delta * min(1.0, 2.0 / max(abs(delta)))
        plant.commit(next_flow)
        transactions += 1
        observation = plant.advance(10)
        volume += observation.commanded_volume_ul
    settled_at = plant.time_s
    for _ in range(18):
        observation = plant.advance(10)
        volume += observation.commanded_volume_ul
        rows.append(dict(start_s=observation.start_s, end_s=observation.end_s, diameter_um=observation.mean_um))
    means = np.array([row["diameter_um"] for row in rows[-6:]])
    return dict(flow=list(map(float, flow)), mean_um=float(np.mean(means)), tail_range_um=float(np.ptp(means)),
                windows=rows, held_after_final_transaction_s=plant.time_s - settled_at,
                synthetic_source=f"{case.name}:physical-seed-{seed}:noise-{noise_seed}",
                acquisition_s=plant.time_s, transactions=transactions, commanded_volume_ul=volume.tolist(),
                synthetic_only=True)


def fit_target_free_model(adaptation: list[dict], validation: list[dict]) -> dict:
    """Fit diameter response; neither the design nor fitting accepts a target."""
    sources = [row["synthetic_source"] for row in adaptation + validation]
    if (len(adaptation) < 7 or len(validation) < 3 or len(sources) != len(set(sources))
            or any(row.get("synthetic_only") is not True for row in adaptation + validation)):
        raise ValueError("distinct, explicitly synthetic adaptation and held-out captures required")
    reference = next(row for row in adaptation if np.allclose(row["flow"], ORIGIN))
    anchor = synthetic_anchor(reference["mean_um"])
    base = flow_features(ORIGIN, True)
    x = np.array([flow_features(row["flow"], True) - base for row in adaptation])
    y = np.log([anchor.length_for_target(row["mean_um"]) / anchor.length_px for row in adaptation])
    scale = np.maximum(np.linalg.norm(x, axis=0), 1e-8)
    z = x / scale
    if np.linalg.matrix_rank(z, tol=1e-7) != 5:
        raise ValueError("two-dimensional quadratic response is not identifiable from these captures")
    coefficients = np.linalg.solve(z.T @ z + 1e-5 * np.eye(5), z.T @ y) / scale
    model = dict(output_unit="candidate_axial_strip_px", quadratic=True,
                 coefficients=coefficients.tolist(), tau_s=40.0, delay_s=10.0)
    points = [row["flow"] for row in adaptation]
    adapter = HistoricalResponseAdapter(model, points, anchor.measurement_domain)
    checked = []
    for row in validation:
        prediction = adapter.predict(anchor, row["flow"])["conditional_diameter_um"]
        checked.append(dict(source=row["synthetic_source"], flow=row["flow"], predicted_um=prediction,
                            observed_um=row["mean_um"], relative_error=abs(prediction - row["mean_um"]) / row["mean_um"]))
    stable = all(row["tail_range_um"] <= max(0.3, 0.005 * row["mean_um"]) for row in adaptation + validation)
    return dict(nominal_model=model, support_points=points,
                accepted_for_offline_study=stable and all(row["relative_error"] <= 0.02 for row in checked),
                validation=checked, fitted_without_targets=True, measured_reference_um=reference["mean_um"],
                adaptation_sources=[row["synthetic_source"] for row in adaptation],
                validation_sources=[row["synthetic_source"] for row in validation],
                sampled_diameter_span_um=[min(row["mean_um"] for row in adaptation), max(row["mean_um"] for row in adaptation)],
                whole_chip_range_verified=False, synthetic_only=True, formal_mpc_qualified=False)


def calibrate(case: SimulationCase, seed: int) -> dict:
    adaptation = [capture_node(case, seed, q, seed + 1000 + index) for index, q in enumerate(ADAPTATION_FLOWS)]
    validation = [capture_node(case, seed, q, seed + 2000 + index) for index, q in enumerate(VALIDATION_FLOWS)]
    return dict(fit=fit_target_free_model(adaptation, validation), adaptation=adaptation, validation=validation,
                total_acquisition_s=sum(row["acquisition_s"] for row in adaptation + validation),
                total_transactions=sum(row["transactions"] for row in adaptation + validation),
                total_commanded_volume_ul=np.sum([row["commanded_volume_ul"] for row in adaptation + validation], axis=0).tolist())


def profile_for(fitted: dict) -> dict:
    return dict(nominal_model=fitted["nominal_model"], support_points=fitted["support_points"],
                measured_baseline_anchor=True, relative_tolerance=0.05, relative_zone_fraction=0.8,
                transaction_penalty_um2=0.3,
                mpc=dict(horizon=6, minimum_prediction_horizon_s=160.0, move_weight=0.3),
                learning=dict(minimum_windows=6, maximum_relative_step=0.1, validation_improvement_fraction=0.1))


def score_schedule(result: dict) -> list[dict]:
    """Restart each request's arrival test at the actual target-change time."""
    scored = []
    start = 60.0
    for cutoff, target in result["target_schedule"]:
        rows = [dict(row) for row in result["windows"] if row["start_s"] >= start and row["end_s"] <= cutoff]
        prior = [row for row in result["windows"] if row["end_s"] <= start and row["measurement_um"] is not None]
        baseline = prior[-1]["measurement_um"] if prior else result["baseline_measured_um"]
        shift = start - 60.0
        for row in rows:
            row["start_s"] -= shift
            row["end_s"] -= shift
        phase = dict(windows=rows, baseline_measured_um=baseline)
        goal = evaluate_target(phase, TargetTrackingSettings(relative_tolerance=0.05, maximum_cv_percent=None,
                               acquisition_timeout_s=cutoff - start - 120.0))
        tail = rows[-12:]
        fraction = float(np.mean([row["scoring_abs_error_um"] <= target * 0.05 for row in tail]))
        measured_fraction = float(np.mean([row["measurement_um"] is not None
                                   and abs(row["measurement_um"] - target) <= target * 0.05 for row in tail]))
        passed = (goal["outcome"]["phase"] == "succeeded" and goal["scoring_truth_hold_fraction"] is not None
                  and goal["scoring_truth_hold_fraction"] >= 0.9 and fraction >= 0.9 and measured_fraction >= 0.9)
        scored.append(dict(target_um=target, phase_start_s=start, phase_end_s=cutoff, baseline_um=baseline,
                           initially_outside_band=abs(baseline - target) > target * 0.05,
                           goal=goal, final_120s_true_band_fraction=fraction,
                           final_120s_measured_band_fraction=measured_fraction,
                           actual_transactions=sum(row["transaction_committed"] for row in rows), passed=passed))
        start = cutoff
    return scored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--family", choices=[case.name for case in declared_families()], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[901, 902])
    parser.add_argument("--duration", type=int, default=1200)
    args = parser.parse_args()
    if not 600 <= args.duration <= 1800 or args.duration % 10 or len(set(args.seeds)) != len(args.seeds):
        parser.error("bounded duration and distinct seeds required")
    args.output.mkdir(parents=True, exist_ok=False)
    case = next(case for case in declared_families() if case.name == args.family)
    files = [Path(__file__), Path("tools/benchmark_adaptive_predictive.py"), Path("tools/benchmark_production_band.py"),
             Path("backend/pid_control/predictive_feedback.py"), Path("backend/pid_control/adaptive_predictive.py"),
             Path("backend/pid_control/target_scope.py"), Path("backend/pid_control/model_library/offline_control.py"),
             Path("backend/pid_control/historical_adapter.py"), Path("backend/pid_control/model_observer.py")]
    frozen = args.output / "frozen_source"
    frozen.mkdir()
    for path in files:
        shutil.copyfile(path, frozen / path.name)
    write(args.output / "protocol.json", dict(case=asdict(case), seeds=args.seeds, starts=START_FLOWS,
          target_fractions=TARGET_FRACTIONS, duration_s=args.duration, target_relative_tolerance=0.05,
          sequence_fractions=[0.07, 0.94, 0.41, 0.18], sequence_phase_s=600,
          source_sha256={str(path.resolve()): sha256(path) for path in files},
          calibration_design_contains_no_target=True, targets_not_used_for_fitting=True,
          synthetic_only=True, actual_device_operations=0))
    summaries = []
    for seed in args.seeds:
        calibration = calibrate(case, seed)
        write(args.output / f"calibration_{seed}.json", calibration)
        fit = calibration["fit"]
        if not fit["accepted_for_offline_study"]:
            raise ValueError(f"held-out forward model validation failed: {case.name}, {seed}")
        profile = profile_for(fit)
        write(args.output / f"profile_{seed}.json", profile)
        probe = TwoLagPlant(case, seed, noise_seed=seed + 3000)
        controller = controller_for("parameter_adaptive_mpc", profile)
        initialize(controller, probe, measured_anchor=True)
        nominal_span = controller.assess_target_scope(fit["measured_reference_um"])["nominal_sampled_diameter_range_um"]
        targets = [float(nominal_span[0] + fraction * (nominal_span[1] - nominal_span[0])) for fraction in TARGET_FRACTIONS]
        write(args.output / f"requests_{seed}.json", dict(targets_um=targets, nominal_model_span_um=nominal_span,
              sampling_note="targets derived only from fitted predictor, not plant truth"))
        for start_index, flow in enumerate(START_FLOWS):
            for target_index, target in enumerate(targets):
                result = run_case(case, seed, "parameter_adaptive_mpc", args.duration, profile, target_um=target,
                                  initial_flow=flow, noise_seed=seed + 10000 + start_index * 100 + target_index)
                result["production"] = score_run(result)
                result["target_request"] = dict(target_um=target, source="arbitrary floating-point request",
                                                calibration_fitted_before_request=True)
                name = f"seed{seed}_start{start_index}_target{target_index}"
                write(args.output / (name + ".json"), result)
                summaries.append(dict(name=name, target_um=target, initial_flow=flow, production=result["production"]))
        sequential_targets = [float(nominal_span[0] + fraction * (nominal_span[1] - nominal_span[0]))
                              for fraction in (0.07, 0.94, 0.41, 0.18)]
        schedule = tuple((600.0 * (index + 1), target) for index, target in enumerate(sequential_targets))
        sequence = run_case(case, seed, "parameter_adaptive_mpc", 2400, profile, target_schedule=schedule,
                            initial_flow=START_FLOWS[-1], noise_seed=seed + 20000)
        sequence["phase_scores"] = score_schedule(sequence)
        write(args.output / f"sequence_{seed}.json", sequence)
        print(json.dumps(dict(family=case.name, seed=seed, runs=len(START_FLOWS) * len(targets),
                              targets_um=targets)), flush=True)
    write(args.output / "summary.json", summaries)


if __name__ == "__main__":
    main()
