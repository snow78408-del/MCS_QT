"""Reproducible synthetic full-domain search checks; no hardware or real claims."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np

from backend.optimization.wide_range import FlowDomain,SearchWindow,WideRangeTargetPlanner


def run_suite(*,max_steps=24,max_flow_step=10.) -> dict:
    domain=FlowDomain(20.,200.,5.,25.,225.,max_flow_step)
    plants={
        'ratio':lambda q:55.+25.*(3*q[1]/q[0])**.6,
        'oil_positive':lambda q:50.+.2*q[0]+.1*q[1],
        'valley':lambda q:60.+.004*(q[0]-75.)**2+.03*(q[1]-15.)**2,
        'water_dominated':lambda q:55.+1.2*q[1]+.01*q[0],
        'unreachable':lambda q:50.+.02*q[0],
    }
    runs=[]
    for name,plant in plants.items():
        for target in (72.5,75.5):
            for start in ((50.,20.),(40.,20.),(150.,10.)):
                planner=WideRangeTargetPlanner(domain)
                q=np.array(start);trajectory=[];latencies=[];hit=False
                for i in range(max_steps+1):
                    diameter=plant(q)
                    planner.observe(SearchWindow(tuple(q),diameter,.1,1.5,0.,str(i)))
                    trajectory.append(dict(flow=q.tolist(),diameter_um=float(diameter),step=i))
                    if abs(diameter-target)<=1.:
                        hit=True;break
                    if i==max_steps:break
                    began=time.perf_counter();proposal=planner.propose(target,q)
                    latencies.append((time.perf_counter()-began)*1000.)
                    new=np.array(proposal['next_flows_ul_min'])
                    if not domain.contains(new) or max(abs(new-q))>max_flow_step+1e-7:
                        raise AssertionError('synthetic search violated declared flow envelope')
                    q=new
                runs.append(dict(plant=name,target_um=target,start=list(start),hit=hit,
                    executed_synthetic_steps=len(trajectory)-1,trajectory=trajectory,
                    solve_latency_median_ms=float(np.median(latencies)) if latencies else None,
                    solve_latency_p95_ms=float(np.percentile(latencies,95)) if latencies else None))
    reachable=[r for r in runs if r['plant']!='unreachable']
    return dict(synthetic_only=True,hardware_accessed=False,formal_mpc_qualified=False,
        declared_domain=asdict(domain),maximum_steps=max_steps,
        reachable_cases_hit=sum(r['hit'] for r in reachable),reachable_case_count=len(reachable),
        unreachable_false_hits=sum(r['hit'] for r in runs if r['plant']=='unreachable'),
        physical_settling_time_simulated=False,noise_or_drift_simulated=False,
        note='Deterministic artificial steady surfaces; hit is not independent confirmation or real convergence.',
        runs=runs)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--max-steps',type=int,default=24)
    parser.add_argument('--max-flow-step',type=float,default=10.)
    args=parser.parse_args()
    if not 1<=args.max_steps<=64:parser.error('maximum steps must be in1..64')
    result=run_suite(max_steps=args.max_steps,max_flow_step=args.max_flow_step)
    with args.output.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='runs'},ensure_ascii=False))


if __name__=='__main__':main()
