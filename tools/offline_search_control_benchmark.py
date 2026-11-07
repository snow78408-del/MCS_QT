"""Finite synthetic BO, input-history MPC tuning and recovery scenarios; no IO devices."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.optimization import BayesianOptimizationConfig, OptimizationObservation, SafeBayesianOptimizer
from backend.optimization.constrained_search import QualityConstrainedOptimizer
from backend.pid_control.input_history import AppliedInput, CommittedInputHistory
from backend.pid_control.mpc import DiameterMPCController, MPCSettings
from backend.pid_control.config import PIDConfig
from backend.pid_control.models import PIDInput
from backend.orchestrator.recovery import RecoveryEvidence, recovery_decision
from tools.benchmark_mpc_updates import synthetic_record
from tools.endpoint_precision_review import write, sha


def search_trial(kind: str, seed: int) -> dict:
    cls = SafeBayesianOptimizer if kind == "baseline" else QualityConstrainedOptimizer
    cfg = BayesianOptimizationConfig(target_diameter_um=70., q1_min=40., q1_max=100., q2_min=10., q2_max=25.,
        measured_response_delay_ms=1000., settling_time_ms=2000., response_delay_source="synthetic_offline_fixture",
        diameter_absolute_tolerance_um=.5, maximum_observations=24, acquisition_candidates=256, random_seed=seed)
    optimizer = cls(cfg, initial_point=(90., 20.))
    rng = np.random.default_rng(seed)
    trace = []
    for i in range(24):
        candidate = optimizer.ask()
        q1, q2 = candidate.q1, candidate.q2
        diameter = 70. + .14 * (q1 - 65.) - .4 * (q2 - 20.) + rng.normal(0, .08)
        cv = 2. + 9. * expit((q1 - 70.) / 2.)
        invalid = .02
        observation = OptimizationObservation(candidate.candidate_id, q1, q2, diameter, 10., float(cv), 30,
            invalid_fraction=invalid, period_count=3, diameter_standard_error_um=.03,
            maximum_period_cv_percent=float(cv + .2), maximum_period_invalid_fraction=invalid,
            minimum_period_diameter_um=diameter-.05, maximum_period_diameter_um=diameter+.05)
        optimizer.tell(observation)
        trace.append(dict(q1=q1, q2=q2, diameter=diameter, cv=float(cv), hard_target_pass=not optimizer.target_rejection_reason(observation)))
        if optimizer.status().completed or optimizer.status().failed:
            break
    return dict(kind=kind, seed=seed, completed=optimizer.status().completed, observations=len(trace),
                unstable_windows=sum(r["cv"] + .2 > cfg.maximum_diameter_cv_percent for r in trace), trace=trace,
                confirmed=optimizer.status().confirmed_operating_point.to_dict() if optimizer.status().confirmed_operating_point else None)


def mpc_trial(settings: MPCSettings, scenario: str, seed: int) -> dict:
    controller = DiameterMPCController(PIDConfig(control_mode="MPC", max_flow_change_per_cycle=1.), synthetic_record(), 7.5, settings)
    rng = np.random.default_rng(seed)
    history = CommittedInputHistory()
    history.commit(AppliedInput("initial", -1000., 50., 20.))
    q, x, diameter = np.array([50., 20.]), np.zeros(2), 60.
    tau = np.array([6., 9.]) if scenario == "slow_half_gain" else np.array([1.2, 1.8])
    delays = np.array([12., 18.]) if scenario == "delay_mismatch" else np.array([1., 1.5])
    gain = .5 if scenario == "slow_half_gain" else 1.
    sigma = .8 if "noise" in scenario else 0.
    rows = []
    for i in range(32):
        time_s = i * controller.sample_period_s
        target = 62. if i < 16 else 59.
        item = PIDInput(target, diameter + rng.normal(0, sigma), *q, controller.sample_period_s, i+1,
            not (scenario == "dropouts" and i % 11 == 6), True, droplet_count=10,
            measurement_noise_est=100*sigma/max(diameter, 1.))
        command = controller.update_input(item)
        previous = q.copy()
        q = np.array([command.q1, command.q2])
        if not command.freeze_feedback:
            history.commit(AppliedInput(str(i), time_s, *q))
        if (np.any(q < [40.-1e-7, 10.-1e-7]) or np.any(q > [60.+1e-7, 25.+1e-7])
                or q.sum() > 80.+1e-7 or q[0]-q[1] < .2-1e-7 or max(abs(q-previous)) > 1.+1e-7):
            raise ValueError("Synthetic controller violated a flow constraint")
        dt = controller.sample_period_s / 30
        for step in range(30):
            now = time_s + (step+1)*dt
            delayed = [history.at(now - delays[j]) for j in range(2)]
            desired = gain * np.array([-.4 * np.log(delayed[0].q1/50.), .2*np.log(delayed[1].q2/20.)])
            x = desired + (x - desired) * np.exp(-dt/tau)
            diameter = 60.*np.exp(x.sum()) + (.01*now if scenario == "noise_drift" else 0.)
        rows.append(dict(frame=i+1, target=target, true_diameter=float(diameter), q1=float(q[0]), q2=float(q[1]),
                         frozen=command.freeze_feedback, movement=float(abs(q-previous).sum())))
    return dict(scenario=scenario, seed=seed, true_mae_um=float(np.mean([abs(r["true_diameter"]-r["target"]) for r in rows])),
                movement=sum(r["movement"] for r in rows), freeze_count=sum(r["frozen"] for r in rows), trace=rows)


def run(a):
    if a.output.exists():
        raise ValueError("Refusing overwrite")
    a.output.mkdir(parents=True)
    snapshot = a.output/"source_snapshot"; snapshot.mkdir()
    for p in [Path(__file__), *[Path(__file__).resolve().parents[1]/p for p in (
        "backend/optimization/constrained_search.py", "backend/pid_control/input_history.py", "backend/orchestrator/recovery.py")]]:
        shutil.copyfile(p, snapshot/p.name)
    search = []
    for seed in range(10):
        for kind in ("baseline", "quality_constrained"):
            search.append(search_trial(kind, seed))
    write(a.output / "search.json", dict(synthetic_only=True, real_search_executed=False, runs=search,
          summary=[dict(kind=k, completed=sum(r["completed"] for r in search if r["kind"] == k),
                        runs=10, mean_observations=float(np.mean([r["observations"] for r in search if r["kind"] == k])),
                        mean_unstable_windows=float(np.mean([r["unstable_windows"] for r in search if r["kind"] == k])))
                   for k in ("baseline", "quality_constrained")]))
    print("Synthetic constrained BO: 20 searches complete", flush=True)
    scenarios = ("nominal", "noise", "noise_drift", "slow_half_gain", "delay_mismatch", "dropouts")
    settings = [MPCSettings(horizon=h, move_weight=m) for h in (5, 10, 15) for m in (.03, .1, .3)]
    training = []
    for index, setting in enumerate(settings):
        for scenario in scenarios:
            for seed in (7, 17):
                training.append(dict(candidate=index, **mpc_trial(setting, scenario, seed)))
        print(f"MPC candidate {index+1}/{len(settings)} simulated", flush=True)
    # Minimise worst-scenario mean error plus a fixed small movement cost.
    costs = [max(np.mean([r["true_mae_um"]+.005*r["movement"] for r in training
                          if r["candidate"] == i and r["scenario"] == s]) for s in scenarios)
             for i in range(len(settings))]
    selected = int(np.argmin(costs))
    test = []
    for label, setting in (("default", MPCSettings()), ("training_selected", settings[selected])):
        for scenario in scenarios:
            for seed in (107, 117, 127):
                test.append(dict(version=label, **mpc_trial(setting, scenario, seed)))
    summary = [dict(version=v, scenario=s, true_mae_um=float(np.mean([r["true_mae_um"] for r in test if r["version"] == v and r["scenario"] == s])),
                    movement=float(np.mean([r["movement"] for r in test if r["version"] == v and r["scenario"] == s])))
               for s in scenarios for v in ("default", "training_selected")]
    write(a.output / "mpc_tuning.json", dict(synthetic_only=True, production_authorized=False,
          candidate_settings=[asdict(s) for s in settings], training_costs=costs, selected=selected,
          selection="Worst synthetic training scenario MAE + .005*total movement; held-out seeds not used",
          training_runs=training, held_out_runs=test, summary=summary,
          note="Synthetic delays, gains and drift are assumptions; not current chip identification or real MPC improvement."))
    cases = [RecoveryEvidence(), RecoveryEvidence(operator_stopped=True), RecoveryEvidence(actuator_fault=True),
             RecoveryEvidence(geometry_valid=False), RecoveryEvidence(measurement_valid=False, invalid_windows=4),
             RecoveryEvidence(model_covers_point=False), RecoveryEvidence(mismatch_windows=4),
             RecoveryEvidence(mismatch_windows=4, search_budget_remaining=False)]
    write(a.output / "recovery.json", [dict(evidence=asdict(e), decision=recovery_decision(e)) for e in cases])
    write(a.output / "provenance.json", dict(hardware_requested=False, formal_calibration_exported=False,
        implementation_sha256=sha(Path(__file__)), baseline_controller_sha256=sha(Path(__file__).resolve().parents[1]/"backend/pid_control/mpc.py"),
        dependency_sha256={p:sha(Path(__file__).resolve().parents[1]/p) for p in (
            "backend/optimization/constrained_search.py", "backend/pid_control/input_history.py", "backend/orchestrator/recovery.py")}))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
