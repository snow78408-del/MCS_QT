"""Compare the actual MPC solver with feedback parameter learning offline."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.adaptive_predictive import AdaptivePredictiveMPC, ParameterLearningSettings
from backend.pid_control.config import PIDConfig
from backend.pid_control.control_audit import controller_state
from backend.pid_control.historical_adapter import HistoricalResponseAdapter
from backend.pid_control.model_library.offline_control import ORIGIN, SimulationCase, TwoLagPlant, synthetic_anchor
from backend.pid_control.models import PIDInput
from backend.pid_control.model_observer import ModelObserverSettings, OutputModelObserver
from backend.pid_control.restart_response import RestartResidualModel
from backend.pid_control.predictive_feedback import PredictiveFeedbackController, ResidualFeedbackSettings
from backend.vision.review_dataset import sha256


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def cases():
    return [
        SimulationCase("gain_mismatch", "development", q1_gain=-0.24, q2_gain=0.8, restart_um=0.0, curvature=0.0),
        SimulationCase(
            "slow_mismatch",
            "development",
            tau_second_s=(40.0, 55.0),
            transport_delay_s=10.0,
            restart_um=0.0,
            curvature=0.0,
        ),
        SimulationCase("offset_drift", "development", drift_um_per_s=0.004, restart_um=0.0, curvature=0.0),
        SimulationCase(
            "restart_hysteresis", "verification", hysteresis_um=0.8, restart_um=1.2, restart_tau_s=55.0, curvature=0.01
        ),
        SimulationCase(
            "gain_change_dropout",
            "verification",
            switch_at_s=300.0,
            switched_q2_gain=-0.25,
            missing_period_ends_s=(140, 150, 410),
            restart_um=-0.5,
        ),
        SimulationCase(
            "slow_high_gain", "verification", q1_gain=-0.2, q2_gain=0.7, tau_second_s=(35.0, 50.0), restart_um=0.0
        ),
    ]


def target_at(stamp):
    return 77.0 if stamp <= 240.0 else 73.0 if stamp <= 420.0 else 76.0


def controller_for(method, profile=None, *, initial_flow=ORIGIN):
    profile = profile or {}
    nominal = profile.get("nominal_model", dict(
        output_unit="candidate_axial_strip_px", quadratic=False, coefficients=[-0.4, 0.2], tau_s=30.0, delay_s=10.0))
    adapter = HistoricalResponseAdapter(
        nominal,
        profile.get("support_points", [(50.0, 20.0), (70.0, 20.0), (50.0, 25.0), (70.0, 25.0)]),
        "synthetic-offline-v1",
    )
    values = dict(
        horizon=8,
        proportional=0.0,
        integral_per_second=0.0,
        restart_exclusion_s=5.0,
        move_weight=0.1,
        minimum_prediction_horizon_s=160.0,
    )
    profile = profile or {}
    values.update(profile.get("mpc", {}))
    settings = ResidualFeedbackSettings(**values)
    cls = AdaptivePredictiveMPC if method == "parameter_adaptive_mpc" else PredictiveFeedbackController
    kwargs = (
        dict(parameter_settings=ParameterLearningSettings(**profile.get("learning", {})))
        if method == "parameter_adaptive_mpc"
        else {}
    )
    if profile.get("recovery"):
        if method != "parameter_adaptive_mpc":
            raise ValueError("offline diagnostic recovery requires parameter-adaptive MPC")
        from backend.pid_control.offline_recovery import OfflineRecoveryMPC, RecoverySettings

        cls = OfflineRecoveryMPC
        kwargs.update(offline_only=True, recovery_settings=RecoverySettings(**profile["recovery"]))
    if profile.get("tracking"):
        kwargs["tracking_settings"] = ResidualFeedbackSettings(**dict(values, **profile["tracking"]))
    kwargs["transaction_penalty_um2"] = profile.get("transaction_penalty_um2", 0.0)
    kwargs["target_relative_tolerance"] = profile.get("relative_tolerance")
    kwargs["global_workpoint_search"] = profile.get("global_workpoint_search", False)
    kwargs['relative_zone_fraction']=profile.get('relative_zone_fraction',.8)
    if profile.get("restart_model"):
        kwargs["restart_model"] = RestartResidualModel(**profile["restart_model"])
    result = cls(
        PIDConfig(
            q1_min=50.0,
            q1_max=70.0,
            q2_min=20.0,
            q2_max=25.0,
            total_flow_max=95.0,
            max_flow_change_per_cycle=2.0,
            diameter_deadband=profile.get("diameter_deadband", 0.5),
        ),
        adapter,
        synthetic_anchor(flows=initial_flow),
        10.0,
        experiment_id="offline-adaptive-comparison",
        model_source="declared-synthetic-prior",
        experimental_authorized=True,
        model_feedback=method != "fixed_mpc",
        feedback_settings=settings,
        error_gears=False,
        **kwargs,
    )
    if profile.get("observer"):
        if result.model_observer is None:
            raise ValueError("observer settings require state feedback")
        result.model_observer = OutputModelObserver(ModelObserverSettings(**profile["observer"]))
    return result


def initialize(controller, plant, *, measured_anchor=False):
    periods = []
    delivered = np.zeros(2)
    flows = tuple(plant.command)
    for i in range(6):
        observed = plant.advance(10)
        delivered += observed.commanded_volume_ul
        value = observed.mean_um
        periods.append(
            dict(
                index=i,
                epoch=1,
                q1=flows[0],
                q2=flows[1],
                complete=True,
                mean_um=value,
                cv_percent=1.5,
                invalid_fraction=0.0,
                valid_frames=100,
                mean_length_px=controller.anchor.length_for_target(value),
                window_start=observed.start_s,
                window_end=observed.end_s,
                source_start=observed.start_s + 0.01,
                source_end=observed.end_s - 0.01,
                max_source_gap_s=0.1,
            )
        )
    baseline = dict(periods=periods, mean_length_px=float(np.mean([p["mean_length_px"] for p in periods])))
    if measured_anchor:
        controller.anchor = replace(controller.anchor, length_px=float(baseline["mean_length_px"]),
                                    source="measured synthetic baseline; target not used")
    controller.initialize_baseline(baseline, flows)
    return delivered


def run_case(case, seed, method, duration, profile=None, target_um=None, *, target_schedule=None,
             initial_flow=None, noise_seed=None):
    if target_um is not None and (isinstance(target_um, bool) or not np.isfinite(target_um) or target_um <= 0):
        raise ValueError("positive finite fixed target required")
    if target_schedule is not None:
        schedule = np.asarray(target_schedule, float)
        if (target_um is not None or schedule.ndim != 2 or schedule.shape[1] != 2
                or not len(schedule) or not np.isfinite(schedule).all() or np.any(schedule <= 0)
                or np.any(np.diff(schedule[:, 0]) <= 0) or schedule[-1, 0] < duration):
            raise ValueError("ordered positive target schedule covering the run required")
    profile = dict(profile or {})
    if profile.get("recovery"):
        profile["recovery"] = dict(profile["recovery"], deadline_s=float(duration))
    initial = ORIGIN if initial_flow is None else initial_flow
    plant = TwoLagPlant(case, seed, initial_flow=initial, noise_seed=noise_seed)
    controller = controller_for(method, profile, initial_flow=initial)
    delivered = initialize(controller, plant, measured_anchor=initial_flow is not None or profile.get("measured_baseline_anchor", False))
    baseline_measured = float(controller.baseline_output)
    logs = []
    transactions = 0
    begun = time.perf_counter()
    for index in range((duration - 60) // 10):
        predicted = controller.predict_model_window(plant.time_s, plant.time_s + 10.0)
        nominal = controller.predict_window(plant.time_s, plant.time_s + 10.0)
        observation = plant.advance(10)
        delivered += observation.commanded_volume_ul
        if target_schedule is not None:
            target = float(next(value for cutoff, value in target_schedule if observation.end_s <= cutoff))
        else:
            target = target_at(observation.end_s) if target_um is None else float(target_um)
        current = plant.command.copy()
        row = dict(
            start_s=observation.start_s,
            end_s=observation.end_s,
            target_um=target,
            measurement_um=observation.mean_um,
            forecast_before_observation_um=predicted,
            nominal_forecast_before_observation_um=nominal,
            current_flows=current.tolist(),
            parameter_version=getattr(controller, "parameter_version", 0),
            source_period=dict(epoch=1, index=index, window_start=observation.start_s,
                window_end=observation.end_s, q1=float(current[0]), q2=float(current[1])),
            controller=controller_state(controller), controller_state_committed=False,
        )
        if observation.mean_um is None:
            row.update(status="missing_measurement_hold", planned_flows=[], transaction_committed=False)
        else:
            item = PIDInput(
                target,
                observation.mean_um,
                *current,
                10.0,
                index + 1,
                True,
                True,
                droplet_count=20,
                measurement_noise_est=2.0,
                integration_dt=10.0,
            )
            decision_begun = time.perf_counter()
            candidate, command = controller.propose_at(
                item, window_start=observation.start_s, window_end=observation.end_s, decision_at=observation.end_s
            )
            row["decision_compute_ms"] = (time.perf_counter() - decision_begun) * 1000.0
            row.update(
                status=command.reason,
                freeze=command.freeze_feedback,
                suggested_stop=command.suggested_stop,
                planned_flows=[list(q) for q in candidate.last_plan],
                prediction_um=list(command.mpc_prediction_um),
                transaction_committed=False,
                proposed_controller=controller_state(candidate),
            )
            if not command.freeze_feedback and not command.suggested_stop:
                proposal = np.array([command.q1, command.q2])
                if np.max(abs(proposal - current)) > 0.01:
                    plant.commit(proposal)
                    transactions += 1
                    candidate.commit_applied(f"offline-commit-{transactions}", observation.end_s, proposal)
                    row["transaction_committed"] = True
                    row['verified_flows_ul_min'] = plant.command.tolist()
                controller = candidate
                row['controller_state_committed'] = True
            row['committed_controller'] = controller_state(controller)
            row["parameters_after_feedback"] = dict(
                coefficients=controller.adapter.coefficients.tolist(),
                tau_s=controller.adapter.tau,
                version=getattr(controller, "parameter_version", 0),
                diagnostic=getattr(controller, "last_parameter_diagnostic", None),
            )
            if hasattr(controller, "recovery_phase"):
                row["diagnostic_recovery"] = controller.evidence["diagnostic_recovery"]
        # Scoring truth is released only after prediction, learning and action.
        row["scoring_true_mean_um"] = observation.true_mean_um
        row["scoring_abs_error_um"] = abs(observation.true_mean_um - target)
        logs.append(row)
        if row.get("suggested_stop"):
            break
    errors = [r["scoring_abs_error_um"] for r in logs]
    forecasts = [r["forecast_before_observation_um"] - r["scoring_true_mean_um"] for r in logs]
    phase_holds = []
    phases = [(60.0, 240.0, 77.0), (240.0, 420.0, 73.0), (420.0, float(duration), 76.0)]
    if target_um is not None:
        phases = [(60.0, float(duration), float(target_um))]
    if target_schedule is not None:
        phases = [(float(begin), float(end), float(target)) for begin, (end, target)
                  in zip([60.0, *schedule[:-1, 0]], schedule)]
    for begin, end, target in phases:
        if end <= begin or end > duration:
            continue
        group = [r for r in logs if end - 60.0 < r["end_s"] <= end and r["target_um"] == target]
        valid = [r for r in group if r["measurement_um"] is not None]
        phase = [r for r in logs if begin < r["end_s"] <= end and r["target_um"] == target]
        first_hold = None
        for i in range(5, len(phase)):
            block = phase[i - 5 : i + 1]
            if all(r["measurement_um"] is not None and abs(r["measurement_um"] - target) <= 1.0 for r in block):
                first_hold = block[-1]["end_s"] - begin
                break
        phase_holds.append(
            dict(
                target_um=target,
                start_s=end - 60.0,
                end_s=end,
                expected_windows=6,
                available_windows=len(group),
                valid_measurement_windows=len(valid),
                true_within_1um_windows=sum(r["scoring_abs_error_um"] <= 1.0 for r in group),
                measured_within_1um_windows=sum(abs(r["measurement_um"] - target) <= 1.0 for r in valid),
                first_measured_60s_hold_s=first_hold,
                complete_measured_hold=len(valid) == 6 and all(abs(r["measurement_um"] - target) <= 1.0 for r in valid),
            )
        )
    summary = dict(
        case=case.name,
        split=case.split,
        seed=seed,
        method=method,
        mae_um=float(np.mean(errors)),
        final_120s_mae_um=float(np.mean(errors[-12:])),
        within_1um_fraction=float(np.mean(np.array(errors) <= 1.0)),
        maximum_error_um=float(max(errors)),
        forecast_rmse_um=float(np.sqrt(np.mean(np.square(forecasts)))),
        transactions=transactions,
        commanded_volume_ul=delivered.tolist(),
        phase_holds=phase_holds,
        completed_windows=len(logs),
        stop_requests=sum(r.get("suggested_stop", False) for r in logs),
        parameter_updates=getattr(controller, "parameter_version", 0),
        final_coefficients=controller.adapter.coefficients.tolist(),
        final_tau_s=controller.adapter.tau,
        decision_compute_p50_ms=float(
            np.median([r["decision_compute_ms"] for r in logs if "decision_compute_ms" in r])
        ),
        decision_compute_p95_ms=float(
            np.percentile([r["decision_compute_ms"] for r in logs if "decision_compute_ms" in r], 95)
        ),
        elapsed_compute_s=time.perf_counter() - begun,
        control_authorized=False,
    )
    result = dict(summary=summary, windows=logs, evidence=controller.evidence, baseline_measured_um=baseline_measured,
        controller_runtime=controller_state(controller))
    if target_schedule is not None:
        result["target_schedule"] = schedule.tolist()
    if initial_flow is not None:
        result["initial_flow"] = list(map(float, initial_flow))
        result["baseline_anchor_measured_without_target"] = True
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[421, 422])
    parser.add_argument("--duration", type=int, default=600)
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    if not 240 <= args.duration <= 900 or args.duration % 10 or not 1 <= len(set(args.seeds)) == len(args.seeds) <= 5:
        parser.error("240..900 whole ten-second duration and one to five distinct seeds required")
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    code = [
        Path(__file__),
        root / "backend/pid_control/adaptive_predictive.py",
        root / "backend/pid_control/predictive_feedback.py",
        root / "backend/pid_control/model_library/offline_control.py",
    ]
    (args.output / "frozen_source").mkdir()
    for path in code:
        shutil.copyfile(path, args.output / "frozen_source" / path.name)
    worlds = [c for c in cases() if not args.development_only or c.split == "development"]
    methods = ["fixed_mpc", "state_feedback_mpc", "parameter_adaptive_mpc"]
    write(
        args.output / "protocol.json",
        dict(
            source_sha256={str(p): sha256(p) for p in code},
            cases=[asdict(c) for c in worlds],
            methods=methods,
            seeds=args.seeds,
            duration_s=args.duration,
            plant="independent raw-flow polynomial, two actuator lags, transport, restart, noise and dropout",
            controller="actual PredictiveFeedbackController SLSQP receding-horizon solve",
            learning="bounded gain multiplier and time constant, earlier fit and later-window check",
            target_sequence_um=[77.0, 73.0, 76.0],
            synthetic_test_only=True,
            hardware_requested=False,
        ),
    )
    results = []
    for case in worlds:
        for seed in args.seeds:
            for method in methods:
                result = run_case(case, seed, method, args.duration)
                write(args.output / f"{case.name}_{seed}_{method}.json", result)
                results.append(result["summary"])
                print(json.dumps(result["summary"]), flush=True)
    write(args.output / "summary.json", results)
    write(args.output / "completion.json", dict(runs=len(results), synthetic_test_only=True, hardware_requested=False))


if __name__ == "__main__":
    main()
