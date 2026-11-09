"""Screen new target values and test actual BO/MPC on an explicit synthetic plant."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.optimization import BayesianOptimizationConfig, OptimizationObservation, SafeBayesianOptimizer
from backend.pid_control.config import PIDConfig
from backend.pid_control.models import PIDInput
from backend.pid_control.mpc import DiameterMPCController
from tools.benchmark_mpc_updates import synthetic_record
from tools.full_vision_replay import read, write, sha


def target_support(frames, target: float) -> list[dict]:
    if not np.isfinite(target) or target <= 0:
        raise ValueError("Invalid target")
    result = []
    for frame in frames:
        values = [d for d in frame["conditional_diameters_um"] if abs(d-target) <= 1.]
        if len(values) >= 3:
            result.append(dict(id=frame["id"], q1=frame["q1"], time_s=frame["time_s"],
                image_sha256=frame["image_sha256"], diameters_um=values))
    return result


def simulate(target: float, seed: int) -> dict:
    # Deliberately synthetic and never saved to the formal calibration archive.
    model = replace(synthetic_record(), baseline_diameter_um=75.)
    controller = DiameterMPCController(PIDConfig(control_mode="MPC", max_flow_change_per_cycle=1.), model, 7.5)
    optimizer = SafeBayesianOptimizer(BayesianOptimizationConfig(target_diameter_um=target,
        q1_min=46., q1_max=54., q2_min=17., q2_max=23., total_flow_max=80.,
        measured_response_delay_ms=1000., settling_time_ms=3000.,
        response_delay_source="synthetic_only_not_measured_device_delay", maximum_observations=24,
        acquisition_candidates=256, random_seed=seed, measurement_uncertainty_um=.1), initial_point=(50.,20.))
    rng = np.random.default_rng(seed); search = []
    for _ in range(24):
        point = optimizer.ask(); y = controller.steady_diameter(np.array([point.q1, point.q2]))+rng.normal(0,.08)
        optimizer.tell(OptimizationObservation(point.candidate_id, point.q1, point.q2, y, 10., 2., 30,
            invalid_fraction=.02, period_count=3, diameter_standard_error_um=.05,
            minimum_period_diameter_um=y-.1, maximum_period_diameter_um=y+.1,
            maximum_period_cv_percent=2., maximum_period_invalid_fraction=.02))
        search.append(dict(q1=point.q1,q2=point.q2,diameter_um=float(y)))
        if optimizer.status().completed or optimizer.status().failed: break
    point = optimizer.status().confirmed_operating_point
    if point is None:
        return dict(target=target,seed=seed,bo_confirmed=False,search=search,mpc_passed=False,trace=[])
    q = np.array([point.q1,point.q2]); controller.set_operating_point(*q)
    y = controller.steady_diameter(q)-1.;trace=[]
    for i in range(40):
        command = controller.update_input(PIDInput(target,y+rng.normal(0,.15),*q,7.5,i+1,True,True,droplet_count=10))
        old = q.copy();q=np.array([command.q1,command.q2])
        if max(abs(q-old)) > 1.+1e-6 or q[0]+1e-6 < 2*q[1]:
            raise ValueError("Synthetic flow constraint violation")
        # Five-minute synthetic hold with a declared output disturbance at mid-run.
        desired=controller.steady_diameter(q)+(.5 if i>=20 else 0.)
        y += .7*(desired-y)
        trace.append(dict(period=i+1,target_um=target,diameter_um=float(y),q1=float(q[0]),q2=float(q[1]),frozen=command.freeze_feedback))
    error=float(np.mean([abs(r["diameter_um"]-target) for r in trace[-8:]]))
    return dict(target=target,seed=seed,bo_confirmed=True,search=search,mpc_passed=error<=1.,
        final_eight_period_mae_um=error,trace=trace)


def run(args):
    if args.output.exists(): raise ValueError("Refusing overwrite")
    frames=read(args.frames);args.output.mkdir(parents=True)
    chosen=(72.5,75.5,77.5);screened=[dict(target_um=t,support=target_support(frames,t)) for t in (*chosen,78.5)]
    write(args.output/"target_screen.json",dict(targets=screened,selected_targets=list(chosen),
        empirical_units="conditional_50x50um",repeated_window_um=1.,stable_reachability_verified=False,
        note="Three manually complete bodies within target +/-1um in the same image; counts are images, not independent generation trials."))
    runs=[simulate(target,seed) for target in chosen for seed in (11,22,33)]
    write(args.output/"synthetic_trials.json",dict(synthetic_only=True,hardware_requested=False,
        formal_calibration_exported=False,runs=runs,real_target_reachability_verified=False,
        summary=[dict(target_um=t,runs=3,bo_confirmed=sum(r["bo_confirmed"] for r in runs if r["target"]==t),
            mpc_passed=sum(r["mpc_passed"] for r in runs if r["target"]==t)) for t in chosen]))
    write(args.output/"manifest.json",dict(source_frames_sha256=sha(args.frames),implementation_sha256=sha(Path(__file__)),
        software_simulation_is_not_new_device_data=True,selected_targets=list(chosen),historical_target_history_exhaustively_checked=False))
    print([(r['target_um'],len(r['support'])) for r in screened],flush=True)
    print(read(args.output/"synthetic_trials.json")["summary"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())
