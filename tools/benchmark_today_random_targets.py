"""Offline random-target tracking using today's source-bound static image estimates."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PchipInterpolator

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import MeasurementAnchor
from backend.pid_control.model_library import ChipContext
from backend.pid_control.model_library import differentiated_dynamics as dd
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from backend.pid_control.model_library.differentiated_bridge import DifferentiatedMPCController, DifferentiatedResponseAdapter
from backend.pid_control.model_library.trajectory_learning import RecordedSequence
from backend.pid_control.models import PIDInput
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from tools.benchmark_private_chip_control import baseline


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def today_nodes(root: Path) -> list[dict]:
    replay=read(root/'expanded_raw_replay_final/results.json')['records']
    geometry=read(root/'geometry_corrected_analysis_v1/frames.json')
    shapes={r['source']:r['view_shape'] for r in geometry}
    result=[]
    for q in range(30,91,10):
        frames=[]
        for row in [r for r in replay if r['q1']==q]:
            if sha(Path(row['source']))!=row['source_sha256']:
                raise ValueError('today source image changed')
            span=shapes[row['source']][0]-1
            lengths=[(b-a)/span for a,b in row['prediction']['intervals']]
            frames.append((row['target_s'],float(np.mean(lengths)) if lengths else None))
        windows=[float(np.mean([value for time,value in frames if start<=time<start+10 and value is not None]))
                 for start in range(120,180,10)]
        length=float(np.mean(windows))
        diameter=50.*equivalent_sphere_diameter_px(length,1.,1.)
        result.append(dict(q1=q,q2=20.,length_in_channel_widths=length,conditional_diameter_um=diameter,
                           window_lengths_channel_widths=windows))
    return result


def simulated_capture(uid: str,flow: float,steady_length: float,origin_length: float,
                      sources: dict,domain: str) -> RecordedSequence:
    times=np.arange(10.,301.,10.)
    response=1-30./10.*(np.exp(-(times-10)/30.)-np.exp(-times/30.))
    values=origin_length*np.exp(math.log(steady_length/origin_length)*response)
    return RecordedSequence(uid,'today-static-surrogate',uid,domain,'registered_candidate',tuple(times),tuple(values),
        (85.,20.),(dict(at_s=0.,flow=[flow,20.]),),origin_length,0.,sources)


def run(root: Path,corpus: Path,output: Path,seed: int,count: int) -> dict:
    output.mkdir(parents=True,exist_ok=False)
    def write(name: str,value: dict) -> None:
        (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    nodes=today_nodes(root)
    targets=np.round(np.random.default_rng(seed).uniform(85.2,87.2,count),2).tolist()
    repo=Path(__file__).resolve().parents[1]
    code=[Path(__file__),Path(dd.__file__),repo/'backend/pid_control/model_library/differentiated_bridge.py',
          repo/'backend/pid_control/historical_adapter.py',repo/'backend/vision/plug_geometry.py']
    hashes={str(p.relative_to(repo)):sha(p) for p in code}
    for path in code:
        dest=output/'frozen_source'/path.relative_to(repo);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(path.read_bytes())
    protocol=dict(seed=seed,random_targets_um=targets,observed_nodes=nodes,target_sampling_range_um=[85.2,87.2],
        observed_conditional_range_um=[min(n['conditional_diameter_um'] for n in nodes),max(n['conditional_diameter_um'] for n in nodes)],
        control_flows=dict(q1=[80.,90.],q2=20.,max_step=1.),tolerance_um=.5,hold_duration_s=60.,
        trial_duration_s=720.,initial_q1=80.,plant_static='shape-preserving PCHIP through seven observed log-length node means',
        controller_static='two endpoint log-length fit on Q80/Q90; Q85 and validation states interpolated as simulation assumptions',
        controller_dynamics='assumed tau30s, delay0; generated calibration/validation traces are simulated',
        plant_dynamics='sensitivity tau10/30/90s, delay0/15s; log-length first-order dynamics',
        measurement_noise='none in base comparison; archived six-window residual bootstrap in separate stress cases; residual includes physical variation and recognition error',
        conversion='conditional equivalent sphere via declared50x50um cross-section; reference axial span23px',
        code_sha256=hashes,source_sha256={str(p):sha(p) for p in [root/'expanded_raw_replay_final/results.json',
            root/'geometry_corrected_analysis_v1/frames.json',corpus]},
        evidence_kind='offline static-data-informed simulation',hardware_operations=0,physical_control_proven=False)
    write('protocol.json',protocol)
    protocol_path=output/'protocol.json';sources={str(protocol_path):sha(protocol_path)}
    rows=[RecordedSequence(**s) for s in read(corpus)['sequences']]
    cohorts=sorted({(s.measurement_domain,s.quality_scope) for s in rows},key=lambda key:-sum(
        (s.measurement_domain,s.quality_scope)==key for s in rows))
    shared_rows=[s for s in rows if (s.measurement_domain,s.quality_scope)==cohorts[0]]
    shared=dd.train_framework(shared_rows,[DynamicsSpec(tau_s=30.)])
    domain='offline-today-static-surrogate-conditional-length'
    generator=dd.structural_transfer(shared,domain,'registered_candidate')
    q=np.array([n['q1'] for n in nodes]);lengths=23.*np.array([n['length_in_channel_widths'] for n in nodes])
    nominal=lambda flow:float(np.interp(flow,q,lengths))
    origin=nominal(85.)
    calibration=[simulated_capture(f'sim-cal-{flow:g}',flow,nominal(flow),origin,sources,domain) for flow in [80.,90.]]
    validation=[simulated_capture(f'sim-check-{flow:g}',flow,nominal(flow),origin,sources,domain) for flow in [82.5,87.5]]
    model=dd.specialize(generator,calibration)
    assessment=dd.validate(model,validation)
    write('simulated_model_and_check.json',dict(model=model,validation=assessment,
        calibration=[asdict(s) for s in calibration],validation_captures=[asdict(s) for s in validation],
        evidence_kind='generated surrogate traces, not today recorded dynamic responses'))
    context=ChipContext('today-static-surrogate',domain,dict(fluid='offline-counterfactual'),(50./23.,50.,50.))
    archive=dict(model=model,calibration_captures=list(map(asdict,calibration)),validation_captures=list(map(asdict,validation)))
    adapter=DifferentiatedResponseAdapter(archive,context)
    actual_static=PchipInterpolator(q,np.log(lengths))
    anchor=MeasurementAnchor(80.,20.,math.exp(float(actual_static(80.))),50./23.,50.,50.,domain,
                             'counterfactual source baseline on measured-node static surrogate')
    residuals=np.array([math.log(v/n['length_in_channel_widths']) for n in nodes if n['q1'] in [80,90]
                       for v in n['window_lengths_channel_widths']])
    results=[]
    cases=[(target,tau,delay,False) for target in targets for tau in [10.,30.,90.] for delay in [0.,15.]]
    cases.extend((target,30.,15.,True) for target in targets)
    for index,(target,tau,delay,noisy) in enumerate(cases):
        cfg=PIDConfig(q1_min=80.,q1_max=90.,q2_min=20.,q2_max=20.,total_flow_max=110.,max_flow_change_per_cycle=1.,diameter_deadband=.5)
        controller=DifferentiatedMPCController(cfg,adapter,anchor,10.,experiment_id=f'offline-control-{index}',
            model_source='today-static-surrogate',experimental_authorized=True)
        controller.initialize_baseline(baseline(anchor),[80.,20.])
        state=float(actual_static(80.));physical_q=80.;pump_q=80.;events=[];pending_readback=None;updates=0;trace=[]
        rng=np.random.default_rng(seed+1000+index)
        for step in range(72):
            start=60.+step*10.;end=start+10.
            if pending_readback and pending_readback[0]<=end:
                pump_q=pending_readback[1];pending_readback=None
            cursor=start;area=0.
            while events and events[0][0]<end:
                stamp,new_q=events.pop(0)
                duration=max(0.,stamp-cursor);steady=float(actual_static(physical_q));decay=math.exp(-duration/tau)
                area+=steady*duration+(state-steady)*tau*(1-decay);state=steady+(state-steady)*decay
                physical_q=new_q;cursor=max(cursor,stamp)
            duration=end-cursor;steady=float(actual_static(physical_q));decay=math.exp(-duration/tau)
            area+=steady*duration+(state-steady)*tau*(1-decay);state=steady+(state-steady)*decay
            noise=float(rng.choice(residuals)) if noisy else 0.
            latent=math.exp(area/10.);measured=latent*math.exp(noise)
            measured_um=anchor.diameter(measured);latent_um=anchor.diameter(latent)
            item=PIDInput(target,measured_um,pump_q,20.,10.,step+1,True,True,droplet_count=100)
            candidate,cmd=controller.propose_at(item,window_start=start,window_end=end,decision_at=end+.2)
            if not cmd.freeze_feedback:
                if abs(cmd.q1-pump_q)>1e-7:
                    commit=end+1.2;candidate.commit_applied(f'command-{step}',commit,[cmd.q1,20.])
                    pending_readback=(commit,cmd.q1);events.append((commit+delay,cmd.q1));updates+=1
                controller=candidate
            trace.append(dict(time_s=end-60.,q1=pump_q,proposed_q1=cmd.q1,physical_response_q1=physical_q,
                target_um=target,measured_um=measured_um,latent_um=latent_um,error_um=measured_um-target,
                latent_error_um=latent_um-target,noise_log=noise,frozen=cmd.freeze_feedback,reason=cmd.reason))
        arrival=None
        for pos in range(len(trace)-5):
            if all(abs(r['error_um'])<=.5 for r in trace[pos:pos+6]):arrival=trace[pos+5]['time_s'];break
        tail=trace[-6:];flows=[r.q1 for r in controller.history.records]
        bounded=all(80<=v<=90 for v in flows) and all(abs(b-a)<=1.000001 for a,b in zip(flows,flows[1:]))
        result=dict(index=index,target_um=target,tau_s=tau,delay_s=delay,resampled_measurement_noise=noisy,
            reached_and_held60s=arrival is not None,hold_confirmed_at_s=arrival,
            final60s_all_in_band=all(abs(r['error_um'])<=.5 for r in tail),
            final60s_mae_um=float(np.mean([abs(r['error_um']) for r in tail])),
            final60s_max_abs_error_um=float(max(abs(r['error_um']) for r in tail)),
            final60s_latent_mae_um=float(np.mean([abs(r['latent_error_um']) for r in tail])),
            final_mean_um=float(np.mean([r['measured_um'] for r in tail])),final_q1=pump_q,
            initial_diameter_um=anchor.diameter(anchor.length_px),initial_error_um=anchor.diameter(anchor.length_px)-target,
            nonzero_transactions=updates,constraints_preserved=bounded,trace=trace,
            evidence_kind='offline static-data-informed simulation',hardware_operations=0)
        write(f'case_{index:02d}.json',result);results.append(result)
        print(json.dumps({k:v for k,v in result.items() if k!='trace'}),flush=True)
    groups=[]
    for noisy in [False,True]:
        selected=[r for r in results if r['resampled_measurement_noise']==noisy]
        groups.append(dict(resampled_measurement_noise=noisy,cases=len(selected),
            reached_and_held=sum(r['reached_and_held60s'] for r in selected),
            final60s_passes=sum(r['final60s_all_in_band'] for r in selected),
            mean_final60s_mae_um=float(np.mean([r['final60s_mae_um'] for r in selected])),
            mean_latent_final60s_mae_um=float(np.mean([r['final60s_latent_mae_um'] for r in selected]))))
    summary=dict(random_targets_um=targets,observed_nodes=nodes,groups=groups,
        all_constraints_preserved=all(r['constraints_preserved'] for r in results),hardware_operations=0,
        evidence_kind='offline static-data-informed simulation',physical_control_proven=False)
    write('results.json',summary)
    if any(sha(repo/name)!=value for name,value in hashes.items()):raise ValueError('benchmark code changed')
    write('completion.json',dict(completed=True,hardware_operations=0))
    return summary


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--corpus',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--seed',type=int,default=20261113)
    parser.add_argument('--targets',type=int,default=4)
    args=parser.parse_args()
    print(json.dumps(run(args.root,args.corpus,args.output,args.seed,args.targets)),flush=True)


if __name__=='__main__':main()
