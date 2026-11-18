"""Independent two-input plants through private preparation and transaction commits."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.orchestrator.private_chip import PrivateChipWorkflow, load_live_preparation
from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import MeasurementAnchor
from backend.pid_control.model_library import ChipContext
from backend.pid_control.model_library import differentiated_dynamics as dd
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from backend.pid_control.model_library.trajectory_learning import RecordedSequence
from backend.pid_control.models import PIDInput
from tools.benchmark_private_chip_control import baseline
from tools.run_live_historical_mpc_trial import load_private_trial_adapter,make_controller


def capture(chip: str,uid: str,flows: tuple,gains: tuple,taus: tuple,sources: dict,domain: str,seed: int) -> RecordedSequence:
    rng=np.random.default_rng(seed);times=np.arange(10.,301.,10.)
    z=np.zeros(len(times))
    for q,origin,gain,tau in zip(flows,[100.,20.],gains,taus):
        z+=gain*math.log(q/origin)*(1-tau/10*(np.exp(-(times-10)/tau)-np.exp(-times/tau)))
    values=50.*np.exp(z+rng.normal(0.,.001,len(times)))
    return RecordedSequence(uid,chip,uid,domain,'registered_candidate',tuple(times),tuple(values),
        (100.,20.),(dict(at_s=0.,flow=list(flows)),),50.,0.,sources)


def advance(state: np.ndarray,flow: list,duration: float) -> tuple[float,np.ndarray]:
    gains=np.array([-.7,.4]);taus=np.array([7.,60.])
    steady=gains*np.log(np.asarray(flow)/[100.,20.]);decay=np.exp(-duration/taus)
    area=float(np.sum(steady*duration+(state-steady)*taus*(1-decay)))
    return area,steady+(state-steady)*decay


def run(output: Path) -> dict:
    output.mkdir(parents=True,exist_ok=False)
    def save(name: str,value: dict) -> None:
        (output/name).write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    repo=Path(__file__).resolve().parents[1]
    paths=[Path(__file__),Path(dd.__file__),repo/'backend/pid_control/model_library/differentiated_bridge.py',
           repo/'backend/orchestrator/private_chip.py',repo/'tools/run_live_historical_mpc_trial.py']
    hashes={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    for p in paths:
        dest=output/'frozen_source'/p.relative_to(repo);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    save('protocol.json',dict(source_kind='synthetic_two_input_only',true_gains=[-.7,.4],true_taus_s=[7.,60.],
        q1_bounds=[90.,110.],q2_bounds=[18.,22.],dispatch_delay_s=1.2,noise_std_log=.001,
        geometry='conditional1.5um/px,50x50um, not physical scale evidence',code_sha256=hashes,hardware_operations=0))
    p=output/'protocol.json';sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest()}
    nodes=[(90.,20.),(110.,20.),(100.,18.),(100.,22.)]
    shared_rows=[capture(f'old{i}',f'old{i}-{j}',q,(.3+i*.2,-.3), (12.,24.),sources,'legacy-optics',i*10+j)
                 for i in range(3) for j,q in enumerate(nodes)]
    configs=[dict(spec=asdict(DynamicsSpec(tau_s=taus[0])),basis_taus=taus) for taus in [[1.,30.],[3.,90.]]]
    shared=dd.train_framework(shared_rows,feature_configs=configs)
    results=[]
    for scenario in ['both_channels','water_only']:
        chip=f'two-input-{scenario}';domain='private-two-input-optics'
        calibration=[capture(chip,f'{chip}-a{j}',q,(-.7,.4),(7.,60.),sources,domain,1000+j) for j,q in enumerate(nodes*3)]
        validation=[capture(chip,f'{chip}-v{j}',q,(-.7,.4),(7.,60.),sources,domain,2000+j)
                    for j,q in enumerate([(105.,20.),(100.,21.)])]
        folder=output/scenario;folder.mkdir()
        campaign=folder/'campaign.json';campaign.write_text(json.dumps(dict(schema='private-chip-differentiation-campaign-v1',
            shared=shared,calibration=list(map(asdict,calibration)),validation=list(map(asdict,validation)))))
        workflow=PrivateChipWorkflow(folder/'library.sqlite3');workflow.create(ChipContext(chip,domain,dict(fluid='synthetic'),(1.5,50.,50.)))
        workflow.import_dynamic_campaign(campaign)
        preparation_path=folder/'preparation.json';workflow.export_preparation(preparation_path,[100.,20.])
        preparation=load_live_preparation(preparation_path)
        args=SimpleNamespace(controller='predictive-feedback',model_feedback=True,residual_model=None,response_path=None,
            private_context=preparation['context_key'],model_library=workflow.database,width_um=50.,depth_um=50.,private_preparation_payload=preparation)
        adapter=load_private_trial_adapter(args,1.5)
        anchor=MeasurementAnchor(100.,20.,50.,1.5,50.,50.,domain,'synthetic dual-input baseline')
        cfg=PIDConfig(q1_min=100. if scenario=='water_only' else 90.,q1_max=100. if scenario=='water_only' else 110.,
                      q2_min=18.,q2_max=22.,total_flow_max=132.,max_flow_change_per_cycle=1.5 if scenario=='water_only' else 5.)
        controller=make_controller('predictive-feedback',cfg,adapter,anchor,10.,experiment_id=f'{chip}-control',
                                   model_source=str(preparation_path),experimental_authorized=True)
        controller.initialize_baseline(baseline(anchor),[100.,20.])
        state=np.zeros(2);flow=[100.,20.];pending=None;trace=[];timings=[];updates=[]
        rng=np.random.default_rng(3000)
        for step in range(60):
            start=60.+step*10;end=start+10
            if pending:
                stamp,newflow=pending;area,state=advance(state,flow,stamp-start)
                flow=newflow;later,state=advance(state,flow,end-stamp);area+=later;pending=None
            else:area,state=advance(state,flow,10.)
            noise=rng.normal(0.,.001);measured=50.*math.exp(area/10+noise)
            target=50.*math.exp(.015 if step<30 else -.015)
            item=PIDInput(anchor.diameter(target),anchor.diameter(measured),*flow,10.,step+1,True,True,droplet_count=100)
            stamp=perf_counter();candidate,cmd=controller.propose_at(item,window_start=start,window_end=end,decision_at=end+.2)
            timings.append((perf_counter()-stamp)*1000.)
            action=[cmd.q1,cmd.q2]
            if not cmd.freeze_feedback:
                if np.max(abs(np.asarray(action)-flow))>1e-7:
                    candidate.commit_applied(f'transaction-{step}',end+1.2,action);pending=(end+1.2,action);updates.append(action)
                controller=candidate
            trace.append(dict(time_s=end,q1=flow[0],q2=flow[1],measured_px=measured,target_px=target,
                error_px=measured-target,hold_error_px=50.*math.exp(noise)-target,reason=cmd.reason))
        tails=[trace[24:30],trace[54:60]]
        errors=[float(np.mean([abs(r['error_px']) for r in tail])) for tail in tails]
        holds=[float(np.mean([abs(r['hold_error_px']) for r in tail])) for tail in tails]
        history=[(r.q1,r.q2) for r in controller.history.records]
        bounded=all(cfg.q1_min<=a<=cfg.q1_max and 18<=b<=22 for a,b in history) and all(
            np.max(abs(np.asarray(b)-a))<=cfg.max_flow_change_per_cycle+1e-7 for a,b in zip(history,history[1:]))
        result=dict(scenario=scenario,passed=bool(updates) and bounded and max(errors)<.25,
            tail_mae_px=errors,hold_tail_mae_px=holds,nonzero_transactions=len(updates),constraints_preserved=bounded,
            processing_p95_ms=float(np.percentile(timings,95)),water_channel_used=any(abs(q[1]-20)>1e-7 for q in updates),
            trace=trace,model_version=adapter.model['version'],hardware_operations=0)
        save(f'{scenario}.json',result);results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='trace'}),flush=True)
    summary=dict(scenarios=len(results),passed=sum(r['passed'] for r in results),
        water_channel_exercised=all(r['water_channel_used'] for r in results),
        processing_p95_ms=max(r['processing_p95_ms'] for r in results),source_kind='synthetic_two_input_only',hardware_operations=0)
    save('results.json',summary)
    if hashes!={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}:
        raise ValueError('two-input benchmark sources changed')
    save('completion.json',dict(completed=True,hardware_operations=0))
    return summary


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.output)),flush=True)


if __name__=='__main__':main()
