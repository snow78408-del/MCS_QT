"""Exercise private workflow, frozen preparation and transactional MPC offline."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.orchestrator.private_chip import PrivateChipWorkflow, load_live_preparation
from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import MeasurementAnchor
from backend.pid_control.model_library import ChipContext
from backend.pid_control.model_library import differentiated_dynamics as dd
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from backend.pid_control.models import PIDInput
from tools.benchmark_differentiated_control import capture
from tools.run_live_historical_mpc_trial import load_private_trial_adapter, make_controller
import backend.orchestrator.private_chip as private_module
import backend.pid_control.model_library.differentiated_bridge as bridge_module


def baseline(anchor: MeasurementAnchor) -> dict:
    mean=anchor.diameter(anchor.length_px)
    return dict(mean_length_px=anchor.length_px,periods=[dict(index=i,epoch=1,q1=anchor.q1,q2=anchor.q2,
        complete=True,mean_um=mean,cv_percent=.1,invalid_fraction=0.,valid_frames=100,
        mean_length_px=anchor.length_px,window_start=i*10.,window_end=(i+1)*10.,source_start=i*10.+.01,
        source_end=(i+1)*10.-.01,max_source_gap_s=.1) for i in range(6)])


def advance(state: float,q: float,gain: float,tau: float,duration: float) -> tuple[float,float]:
    steady=gain*math.log(q/100.);decay=math.exp(-duration/tau)
    return steady*duration+(state-steady)*tau*(1-decay),steady+(state-steady)*decay


def run(output: Path) -> dict:
    output.mkdir(parents=True,exist_ok=False)
    def save(name: str,value: dict) -> None:
        (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    domain='synthetic-private-functional-ten-second-length'
    repo=Path(__file__).resolve().parents[1]
    code_files=[Path(__file__),Path(dd.__file__),Path(private_module.__file__),Path(bridge_module.__file__),
                repo/'tools/run_live_historical_mpc_trial.py',repo/'backend/pid_control/model_library/framework_evolution.py']
    code_hashes={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files}
    for p in code_files:
        destination=output/'frozen_source'/p.relative_to(repo);destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_bytes(p.read_bytes())
    save('protocol.json',dict(source_kind='synthetic_only',gains=[-.6,-1.,.6,1.],taus_s=[7.,60.],
        measurement_noise_std_log=.001,dispatch_delay_s=1.2,restart_exclusion_s=5.,
        output='axial pixels converted via explicit conditional geometry1.5um/px,50x50um; no physical scale claim',
        targets='axial length relative +/-1.5%',code_sha256=code_hashes,
        shared_domain_transfer='structure only; numeric shared gains reset, private gains learned independently',hardware_operations=0))
    path=output/'protocol.json';sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest()}
    training=[capture(f'old{i}',f'old{i}-{j}',q,g,20.,100+i*10+j,sources,domain+'/different-optical-extractor')
              for i,g in enumerate([.3,.5,.8]) for j,q in enumerate([90.,110.])]
    shared=dd.train_framework(training,[DynamicsSpec(tau_s=t) for t in [1.,10.,90.]])
    results=[]
    for index,(gain,tau) in enumerate((g,t) for g in [-.6,-1.,.6,1.] for t in [7.,60.]):
        folder=output/f'case_{index}';folder.mkdir()
        chip=f'functional-chip-{index}'
        calibration=[capture(chip,f'{chip}-adapt{j}',q,gain,tau,1000+index*30+j,sources,domain)
                     for j,q in enumerate([90.,110.]*3)]
        validation=[capture(chip,f'{chip}-validation',105.,gain,tau,2000+index,sources,domain)]
        campaign=dict(schema='private-chip-differentiation-campaign-v1',shared=shared,
                      calibration=list(map(asdict,calibration)),validation=list(map(asdict,validation)))
        campaign_path=folder/'campaign.json';campaign_path.write_text(json.dumps(campaign))
        workflow=PrivateChipWorkflow(folder/'library.sqlite3')
        workflow.create(ChipContext(chip,domain,dict(fluid='analytic-synthetic'),(1.5,50.,50.)))
        result=workflow.import_dynamic_campaign(campaign_path)
        if result['status']['stage']!='model_ready_for_experimental_preflight':
            raise ValueError('private functional campaign did not yield a validated controller')
        prepared_path=folder/'preparation.json';workflow.export_preparation(prepared_path,[100.,20.])
        preparation=load_live_preparation(prepared_path)
        args=SimpleNamespace(controller='predictive-feedback',model_feedback=True,residual_model=None,response_path=None,
            private_context=preparation['context_key'],model_library=workflow.database,width_um=50.,depth_um=50.,
            private_preparation_payload=preparation)
        adapter=load_private_trial_adapter(args,1.5)
        anchor=MeasurementAnchor(100.,20.,50.,1.5,50.,50.,domain,'synthetic source baseline')
        cfg=PIDConfig(q1_min=90.,q1_max=110.,q2_min=20.,q2_max=20.,total_flow_max=130.,max_flow_change_per_cycle=5.)
        controller=make_controller('predictive-feedback',cfg,adapter,anchor,10.,experiment_id=f'{chip}-control',
                                   model_source=str(prepared_path),experimental_authorized=True)
        controller.initialize_baseline(baseline(anchor),[100.,20.])
        trace=[];state=0.;current=100.;pending=None;updates=0
        rng=np.random.default_rng(3000+index)
        for step in range(60):
            start=60.+step*10.;end=start+10.
            total=0.
            if pending:
                stamp,flow=pending;area,state=advance(state,current,gain,tau,stamp-start);total+=area
                current=flow;area,state=advance(state,current,gain,tau,end-stamp);total+=area;pending=None
            else:
                total,state=advance(state,current,gain,tau,10.)
            noise=rng.normal(0.,.001);measured=50.*math.exp(total/10.+noise)
            target=50.*math.exp(.015 if step<30 else -.015)
            item=PIDInput(anchor.diameter(target),anchor.diameter(measured),current,20.,10.,step+1,True,True,droplet_count=100)
            candidate,command=controller.propose_at(item,window_start=start,window_end=end,decision_at=end+.2)
            if not command.freeze_feedback:
                if abs(command.q1-current)>1e-7:
                    candidate.commit_applied(f'transaction-{updates}',end+1.2,[command.q1,command.q2])
                    pending=(end+1.2,command.q1);updates+=1
                controller=candidate
            trace.append(dict(time_s=end,q1=current,proposed_q1=command.q1,freeze=command.freeze_feedback,
                reason=command.reason,measured_px=measured,target_px=target,error_px=measured-target,
                hold_error_px=50.*math.exp(noise)-target))
        tails=[trace[24:30],trace[54:60]]
        errors=[float(np.mean([abs(r['error_px']) for r in tail])) for tail in tails]
        holds=[float(np.mean([abs(r['hold_error_px']) for r in tail])) for tail in tails]
        flows=[r.q1 for r in controller.history.records]
        bounded=all(90<=q<=110 for q in flows) and all(abs(b-a)<=5.000001 for a,b in zip(flows,flows[1:]))
        result=dict(index=index,gain=gain,tau_s=tau,nonzero_verified_transactions=updates,tail_mae_px=errors,
            hold_tail_mae_px=holds,constraints_preserved=bounded,passed=updates>0 and bounded and max(errors)<.25,
            trace=trace,controller=controller.evidence,preparation_schema=preparation['schema'],hardware_operations=0)
        save(f'case_{index}.json',result);results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k not in ['trace','controller']}),flush=True)
    summary=dict(scenarios=len(results),passed=sum(r['passed'] for r in results),
        mean_tail_mae_px=float(np.mean([v for r in results for v in r['tail_mae_px']])),
        mean_hold_tail_mae_px=float(np.mean([v for r in results for v in r['hold_tail_mae_px']])),
        total_nonzero_verified_transactions=sum(r['nonzero_verified_transactions'] for r in results),
        constraints_preserved=all(r['constraints_preserved'] for r in results),source_kind='synthetic_only',hardware_operations=0)
    save('results.json',summary)
    if code_hashes!={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files}:
        raise ValueError('functional benchmark code changed; completion withheld')
    save('completion.json',dict(completed=True,hardware_operations=0))
    return summary


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(run(args.output)),flush=True)


if __name__=='__main__':main()
