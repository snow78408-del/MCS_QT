"""Paired synthetic range learning and exact BoTorch qLogNEI search benchmark."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from scipy.special import expit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.optimization import BayesianOptimizationConfig,OptimizationObservation,SafeBayesianOptimizer
from backend.optimization.constrained_search import QualityConstrainedOptimizer
from backend.optimization.noisy_search import NoisyConstrainedOptimizer,NoisySearchSettings
from backend.optimization.level_set import ActiveRangeLearner,RangeEvidence,disconnected_components
from tools.endpoint_precision_review import read,write,sha


def config(seed=0):
    return BayesianOptimizationConfig(target_diameter_um=70.,q1_min=40.,q1_max=100.,q2_min=10.,q2_max=25.,
        measured_response_delay_ms=1000.,settling_time_ms=2000.,response_delay_source="synthetic_boundary_fixture",
        diameter_absolute_tolerance_um=.6,maximum_observations=24,initial_sample_count=6,
        acquisition_candidates=256,random_seed=seed)


def truth(q,scenario):
    q=np.asarray(q);q1,q2=q[...,0],q[...,1]
    size=70.+.14*(q1-65.)-.4*(q2-20.)
    if scenario=="islands":
        cv=2.+8.*np.exp(-((q1-66.)/5.)**2)
    elif scenario=="infeasible":cv=np.zeros_like(q1)+8.
    else:cv=2.+9.*expit((q1-70.)/2.)
    invalid=np.zeros_like(q1)+.02
    return np.stack([size,cv,invalid],axis=-1)


def range_trial(seed,policy,scenario):
    cfg=config(seed);learner=ActiveRangeLearner(cfg,domain_id='synthetic-'+scenario)
    grid=np.array([[q1,q2] for q1 in np.arange(40.,100.1,2.5) for q2 in np.arange(10.,25.1,1.25)])
    oracle=truth(grid,scenario)
    correct=((abs(oracle[:,0]-70.)<=cfg.diameter_tolerance_um)&(oracle[:,1]<=cfg.maximum_diameter_cv_percent)
             &(oracle[:,2]<=cfg.maximum_invalid_fraction))
    rng=np.random.default_rng(seed)
    permutation=rng.permutation(len(grid))
    used=set();trace=[]
    for iteration in range(32):
        if iteration<6 or policy=="random":
            index=next(int(i) for i in permutation if int(i) not in used)
        else:
            suggestion=learner.suggest(grid)["next_point"]
            if suggestion is None:break
            index=int(np.argmin(np.linalg.norm(grid-suggestion,axis=1)))
            if index in used:raise ValueError("Active range learner repeated a grid point")
        used.add(index)
        # Deterministic site noise shared between policies for their common sites.
        noise=np.random.default_rng(seed*10000+index).normal(size=3)*[.08,.15,.003]
        observed=oracle[index]+noise
        observed[1:]=np.maximum(observed[1:],0)
        learner.add(RangeEvidence(*grid[index],*observed,.08,.15,.003,
            source_id=f"seed{seed}-site{index}",domain_id='synthetic-'+scenario,measurement_valid=True,independent_window=True))
        prediction=learner.predict(grid);labels=np.array(prediction["labels"])
        supported=labels=="model_supported";rejected=labels=="model_rejected"
        trace.append(dict(iteration=iteration+1,site=index,point=grid[index].tolist(),
            unresolved=int((labels=="unresolved").sum()),false_supported=int((supported&~correct).sum()),
            false_rejected=int((rejected&correct).sum()),correct_supported=int((supported&correct).sum())))
    prediction=learner.predict(grid)
    components=disconnected_components(grid,prediction["labels"],step_q1=2.5,step_q2=1.25)
    return dict(seed=seed,policy=policy,scenario=scenario,trace=trace,final=trace[-1],grid=grid.tolist(),
        labels=prediction["labels"],components=components,oracle_supported=correct.tolist(),
        physical_range_certified=False)


def bo_trial(seed,kind,scenario):
    cfg=config(seed)
    cls={"baseline":SafeBayesianOptimizer,"quality_ei":QualityConstrainedOptimizer,"qlognei":NoisyConstrainedOptimizer}[kind]
    bo=cls(cfg,initial_point=(90.,20.))
    rng=np.random.default_rng(seed);trace=[];caught=[]
    for i in range(cfg.maximum_observations):
        start=time.perf_counter()
        with warnings.catch_warnings(record=True) as ww:
            warnings.simplefilter("always")
            c=bo.ask()
        caught.extend(dict(category=w.category.__name__,message=str(w.message)) for w in ww)
        seconds=time.perf_counter()-start
        exact=truth([c.q1,c.q2],scenario)
        sigma=.35 if scenario=="noisy" else .08
        observed=exact+np.array([rng.normal(0,sigma),rng.normal(0,.15),rng.normal(0,.003)])
        observed[1]=max(0.,observed[1]);observed[2]=np.clip(observed[2],0,1)
        observation=OptimizationObservation(c.candidate_id,c.q1,c.q2,float(observed[0]),10.,float(observed[1]),30,
            invalid_fraction=float(observed[2]),period_count=3,diameter_standard_error_um=sigma,
            maximum_period_cv_percent=float(observed[1]+.2),maximum_period_invalid_fraction=float(observed[2]),
            minimum_period_diameter_um=float(observed[0]-.05),maximum_period_diameter_um=float(observed[0]+.05))
        bo.tell(observation)
        trace.append(dict(q1=c.q1,q2=c.q2,observed=observed.tolist(),true_outcome=exact.tolist(),
            candidate_compute_s=seconds,true_quality_feasible=bool(exact[1]<=cfg.maximum_diameter_cv_percent),
            recorded_volume_ul=float((c.q1+c.q2)*30/60)))
        if bo.status().completed or bo.status().failed:break
    status=bo.status()
    return dict(seed=seed,kind=kind,scenario=scenario,completed=status.completed,observations=len(trace),
        unstable_windows=sum(not r["true_quality_feasible"] for r in trace),
        mean_candidate_compute_s=float(np.mean([r["candidate_compute_s"] for r in trace])),
        proxy_volume_ul=sum(r["recorded_volume_ul"] for r in trace),warnings=caught,trace=trace,
        failure_kind=status.failure_kind,
        volume_note="Assumed fixed30s per observation proxy, excludes actual settling/serial/initialisation; not a physical liquid-use prediction")


def run(a):
    if a.output.exists():raise ValueError("Refusing overwrite")
    import torch,botorch,gpytorch
    torch.set_num_threads(2)
    a.output.mkdir(parents=True)
    ranges=[]
    for scenario in ('stable','islands'):
        for seed in (7,17,27):
            for policy in ('random','active'):
                ranges.append(range_trial(seed,policy,scenario))
        print(f"{scenario}: random/active range comparisons complete",flush=True)
    write(a.output/'range_results.json',dict(runs=ranges,synthetic_only=True,mpc_authorized=False,
        assumptions="Fixed Matérn kernel, declared observation noise and pointwise2.58sigma intervals; not calibrated simultaneous confidence or safety certificate"))
    rows=[]
    for scenario in ('stable','noisy','islands','infeasible'):
        for seed in (7,17,27):
            for kind in ('baseline','quality_ei','qlognei'):
                row=bo_trial(seed,kind,scenario);rows.append(row)
                write(a.output/'search_progress.json',dict(runs=rows,complete=False))
                print(f'{scenario} seed{seed} {kind}: {row["observations"]} windows; completed={row["completed"]}',flush=True)
    summary=[dict(scenario=s,method=k,runs=3,completed=sum(r['completed'] for r in rows if r['scenario']==s and r['kind']==k),
        mean_windows=float(np.mean([r['observations'] for r in rows if r['scenario']==s and r['kind']==k])),
        mean_unstable_windows=float(np.mean([r['unstable_windows'] for r in rows if r['scenario']==s and r['kind']==k])),
        mean_candidate_compute_s=float(np.mean([r['mean_candidate_compute_s'] for r in rows if r['scenario']==s and r['kind']==k])))
        for s in ('stable','noisy','islands','infeasible') for k in ('baseline','quality_ei','qlognei')]
    write(a.output/'search_results.json',dict(runs=rows,summary=summary,synthetic_only=True,
        production_defaults_changed=False,qlognei_settings=asdict(NoisySearchSettings()),
        botorch_version=botorch.__version__,gpytorch_version=gpytorch.__version__,torch_version=torch.__version__,
        implementation_sha256=sha(Path(__file__)),
        dependency_sha256={p:sha(Path(__file__).resolve().parents[1]/p) for p in (
            'backend/optimization/level_set.py','backend/optimization/noisy_search.py')}))
    print(str(summary),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);run(p.parse_args())
