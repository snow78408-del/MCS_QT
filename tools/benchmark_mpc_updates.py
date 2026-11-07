"""Paired synthetic MPC regression; no device objects or real calibration export."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.calibration import PlantCalibrationRecord
from backend.pid_control.config import PIDConfig
from backend.pid_control.models import PIDInput
from backend.pid_control import mpc as updated


def synthetic_record():
    return PlantCalibrationRecord(
        schema_version=3, calibration_id="synthetic-benchmark-NOT-A-DEVICE-RECORD",
        created_at="2026-11-07T00:00:00+00:00", plant_id="simulation", chip_id="simulation",
        fluid_id="simulation", pump_model="mock", syringe_profile="mock",
        response_delay_median_ms=1000., response_delay_uncertainty_ms=100.,
        diameter_sensitivity_um_per_output=2., q1_control_sign=-1., q2_control_sign=1.,
        q1_output_gain=2., q2_output_gain=1., q1_min=40., q1_max=60., q2_min=10., q2_max=25.,
        total_flow_max=80., measurement_region="generation", channel_height_um=50., channel_width_um=50.,
        baseline_q1=50., baseline_q2=20., baseline_diameter_um=60.,
        q1_log_diameter_sensitivity=-.4, q2_log_diameter_sensitivity=.2,
        response_time_constant_ms=1200., controller_kp=.5, controller_ki=.01,
        continuous_phase_oil="simulation", model_fit_method="robust_fopdt_grid",
        validation_sample_count=20, validation_mae_um=.1, validated_for_pi=True, validated_for_mpc=True,
    )


def trial(module, scenario, seed):
    cfg = PIDConfig(control_mode="MPC", max_flow_change_per_cycle=1.)
    ctl = module.DiameterMPCController(cfg, synthetic_record(), 7.5,
        module.MPCSettings(use_measurement_cv=True) if module is updated else None)
    rng = np.random.default_rng(seed)
    noises = rng.normal(size=40)
    sigma = .8 if "noise" in scenario else 0.
    bias = 1. if "bias" in scenario else 0.
    flows, diameter = np.array([50., 20.]), 60. + bias
    trace, iterations = [], []
    original = module.minimize

    def counted(*a, **kw):
        result = original(*a, **kw)
        iterations.append(int(getattr(result, "nit", 0)))
        return result

    module.minimize = counted
    try:
        for i in range(40):
            target = 62. if i < 20 else 59.
            measurement = diameter + sigma * noises[i]
            item = PIDInput(target, measurement, *flows, ctl.sample_period_s, i + 1,
                not (scenario == "dropouts" and i % 11 == 6), True, droplet_count=10,
                measurement_noise_est=100. * sigma / max(diameter, 1.))
            previous = flows.copy()
            start = time.perf_counter()
            cmd = ctl.update_input(item)
            elapsed = time.perf_counter() - start
            flows = np.array([cmd.q1, cmd.q2])
            assert np.all(flows >= [40. - 1e-7, 10. - 1e-7])
            assert np.all(flows <= [60. + 1e-7, 25. + 1e-7])
            assert sum(flows) <= 80. + 1e-7 and flows[0] - flows[1] >= .2 - 1e-7
            assert np.max(abs(flows - previous)) <= 1. + 1e-7
            nominal = 60 * (flows[0] / 50) ** -.4 * (flows[1] / 20) ** .2
            equilibrium = 60 + .5 * (nominal - 60) if scenario == "slow_half_gain" else nominal
            equilibrium += bias
            tau = 6. if scenario == "slow_half_gain" else 1.2
            diameter = equilibrium + (diameter - equilibrium) * np.exp(-(ctl.sample_period_s - 1.) / tau)
            trace.append(dict(frame=i + 1, target_um=target, measurement_um=measurement,
                true_diameter_um=float(diameter), q1=float(flows[0]), q2=float(flows[1]),
                frozen=cmd.freeze_feedback, reason=cmd.reason, offset_um=ctl.offset_um,
                milliseconds=elapsed * 1000, movement=float(sum(abs(flows - previous)))))
    finally:
        module.minimize = original
    return dict(scenario=scenario, seed=seed,
        true_mae_um=float(np.mean([abs(x["true_diameter_um"] - x["target_um"]) for x in trace])),
        settled_true_mae_um=float(np.mean([abs(x["true_diameter_um"] - x["target_um"])
                                          for x in trace if 10 <= x["frame"] <= 20 or x["frame"] >= 30])),
        total_flow_movement=sum(x["movement"] for x in trace), freeze_count=sum(x["frozen"] for x in trace),
        solver_iterations=sum(iterations), mean_update_ms=float(np.mean([x["milliseconds"] for x in trace])),
        trace=trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite benchmark")
    name = "backend.pid_control._benchmark_before"
    spec = importlib.util.spec_from_file_location(name, args.baseline)
    baseline = importlib.util.module_from_spec(spec)
    sys.modules[name] = baseline
    spec.loader.exec_module(baseline)
    rows = []
    for scenario in ["nominal", "bias", "noise", "noise_bias", "slow_half_gain", "dropouts"]:
        for seed in [7, 17, 27, 37, 47]:
            for label, module in [("before", baseline), ("updated", updated)]:
                rows.append(dict(version=label, **trial(module, scenario, seed)))
        print(f"{scenario}: paired runs complete", flush=True)
    summary = []
    for scenario in sorted({r["scenario"] for r in rows}):
        for version in ["before", "updated"]:
            group = [r for r in rows if r["version"] == version and r["scenario"] == scenario]
            summary.append(dict(scenario=scenario, version=version, runs=len(group), **{
                key: float(np.mean([r[key] for r in group])) for key in ["true_mae_um", "settled_true_mae_um",
                    "total_flow_movement", "freeze_count", "solver_iterations", "mean_update_ms"]}))
    args.output.mkdir(parents=True)
    result = dict(synthetic_only=True, hardware_requested=False, formal_calibration_exported=False,
        cases=len(rows), baseline_sha256=hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        updated_sha256=hashlib.sha256(Path(updated.__file__).read_bytes()).hexdigest(),
        limitations="Synthetic FOPDT/log model only; shared synthetic noise across pairs. Coefficients and delays not identified from current chip; no before/after real-control claim.",
        updated_explicit_settings={"use_measurement_cv": True},
        summary=summary, runs=rows)
    (args.output / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
