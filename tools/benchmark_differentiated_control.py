"""Independent analytic synthetic plants; no experimental control claim."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library import differentiated_dynamics as dd
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from backend.pid_control.model_library.trajectory_learning import RecordedSequence


def analytic_window(state: float, flow: float, gain: float, tau: float, seconds=10.) -> tuple[float,float]:
    """Mean log length and terminal state of an independently coded FOPDT plant."""
    steady=gain*math.log(flow/100.)
    decay=math.exp(-seconds/tau)
    average=steady+(state-steady)*tau/seconds*(1-decay)
    terminal=steady+(state-steady)*decay
    return average,terminal


def capture(chip,uid,flow,gain,tau,seed,source,domain):
    rng=np.random.default_rng(seed);state=0.;values=[]
    for _ in range(30):
        average,state=analytic_window(state,flow,gain,tau)
        values.append(50.*math.exp(average+rng.normal(0.,.001)))
    return RecordedSequence(uid,chip,uid,domain,'registered_candidate',tuple(range(10,301,10)),tuple(values),
        (100.,20.),(dict(at_s=0.,flow=[flow,20.],kind='synthetic_action'),),50.,0.,source)


def run(output: Path):
    output.mkdir(parents=True,exist_ok=False)
    def write(name,value):
        (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    domain='synthetic-independent-control-log-length-v2'
    config=dict(source_kind='synthetic_only',output='axial pixel length, baseline50; no physical um calibration',
        plant='analytic first-order log-length response: dz/dt=(gain*log(Q1/100)-z)/tau',
        gains=[-.6,-1.,.6,1.],time_constants_s=[7.,60.],noise_std_log=.001,
        private_actions=[90.,110.]*3,validation_action=105.,time_step_s=10.,targets_log=[.015,-.015],
        Q1_bounds=[90.,110.],Q2=20.,max_action_step=5.,tracking_tolerance_px=.25,
        proof_scope='synthetic algorithm test, not new images or experimental closed-loop validation',hardware_operations=0)
    repo=Path(__file__).resolve().parents[1]
    code_files=[Path(__file__),Path(dd.__file__),repo/'backend/pid_control/model_library/controlled_dynamics.py',
                repo/'backend/pid_control/model_library/chip_specialization.py',repo/'backend/pid_control/model_library/neural_prior.py']
    code_hashes={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files}
    config['code_sha256']=code_hashes
    config['prediction_horizon']='identified delay + three slowest time constants; bounded60..300s'
    for p in code_files:
        dest=output/'frozen_source'/p.relative_to(repo);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    write('world_protocol.json',config)
    path=output/'world_protocol.json';sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest()}
    shared_rows=[capture(f'shared{i}',f'shared{i}-{j}',q,gain,20.,100+i*10+j,sources,domain)
                 for i,gain in enumerate([.3,.5,.8]) for j,q in enumerate([90.,110.])]
    parent=dd.train_framework(shared_rows,[DynamicsSpec(tau_s=t) for t in [1.,10.,90.]])
    write('synthetic_generator.json',parent)
    results=[]
    for i,(gain,tau) in enumerate((g,t) for g in config['gains'] for t in config['time_constants_s']):
        chip=f'synthetic-private-{i}'
        calibration=[capture(chip,f'{chip}-adapt{j}',q,gain,tau,1000+i*30+j,sources,domain)
                     for j,q in enumerate(config['private_actions'])]
        model=dd.specialize(parent,calibration)
        validation=dd.validate(model,[capture(chip,f'{chip}-validation',105.,gain,tau,2000+i,sources,domain)])
        trace=[];updates=0;state=0.;current=100.;now=10.;measured=50.;inputs=[];latencies=[]
        rng=np.random.default_rng(3000+i)
        for step in range(60):
            target=50.*math.exp(.015 if step<30 else -.015)
            history=RecordedSequence(f'{chip}-control',chip,f'{chip}-control',domain,'registered_candidate',
                (10.,),(None,),(100.,20.),tuple(inputs),50.,0.,sources)
            if validation['passed']:
                actions=[[float(q),20.] for q in np.arange(max(90.,current-5),min(110.,current+5)+.1,1.)]
                started=perf_counter()
                proposal=dd.propose(model,validation,history,now_s=now,measured_length_px=measured,
                    target_length_px=target,candidates=actions,max_step_ul_min=5.)
                latencies.append((perf_counter()-started)*1000.)
                selected=proposal['selected'];action=selected['flow'][0] if selected else current
            else:
                action=current
            if abs(action-current)>1e-8:
                updates+=1;inputs.append(dict(at_s=now,flow=[action,20.],kind='executed_in_synthetic_plant'))
            average,state=analytic_window(state,action,gain,tau)
            noise=rng.normal(0.,.001);measured=50.*math.exp(average+noise)
            baseline=50.*math.exp(noise)
            trace.append(dict(time_s=now+10,q1=action,target_px=target,measured_px=measured,
                error_px=measured-target,hold_error_px=baseline-target))
            current=action;now+=10.
        tails=[trace[24:30],trace[54:60]]
        maes=[float(np.mean([abs(x['error_px']) for x in tail])) for tail in tails]
        holds=[float(np.mean([abs(x['hold_error_px']) for x in tail])) for tail in tails]
        passed=validation['passed'] and updates>0 and all(x<.25 for x in maes)
        result=dict(chip=chip,true_gain=gain,true_tau_s=tau,validation_passed=validation['passed'],
            selected_spec=model['candidates'][0]['spec'],nonzero_actions=updates,tail_mae_px=maes,
            hold_tail_mae_px=holds,passed=passed,trace=trace,source_kind='synthetic_only',hardware_operations=0)
        result['processing_p95_ms']=float(np.percentile(latencies,95)) if latencies else None
        write(f'case_{i}.json',dict(result=result,model=model,validation=validation))
        results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='trace'}),flush=True)
    summary=dict(source_kind='synthetic_only',scenarios=len(results),passed=sum(r['passed'] for r in results),
        mean_tail_mae_px=float(np.mean([v for r in results for v in r['tail_mae_px']])),
        mean_hold_tail_mae_px=float(np.mean([v for r in results for v in r['hold_tail_mae_px']])),
        constraints_preserved=all(90<=x['q1']<=110 for r in results for x in r['trace']) and all(
            abs(a['q1']-b['q1'])<=5. for r in results for a,b in zip([dict(q1=100.)]+r['trace'],r['trace'])),
        formal_control_authorized=False,hardware_operations=0)
    write('results.json',summary)
    if code_hashes!={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files}:
        raise ValueError('simulation code changed; completion withheld')
    write('completion.json',dict(completed=True,source_kind='synthetic_only',hardware_operations=0))
    return summary


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv);print(json.dumps(run(args.output)),flush=True)


if __name__=='__main__':main()
