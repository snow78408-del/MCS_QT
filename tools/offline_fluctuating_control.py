"""Device-free paired tests on curved plants with recorded period fluctuations.

Recorded observations provide disturbances, not counterfactual plant responses.
No frame is treated as an independent experimental replicate.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict,dataclass
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter,MeasurementAnchor
from backend.pid_control.models import PIDInput
from backend.pid_control.predictive_feedback import PredictiveFeedbackController,ResidualFeedbackSettings
from backend.pid_control.restart_response import RestartResidualModel
from backend.pump_hardware.service import PumpHardwareService
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter,equivalent_sphere_diameter_px


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def write(path: Path,value: dict) -> None:
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def load_wave(directory: Path) -> dict:
    annotation=directory/'operator_annotation.json'
    if annotation.exists():
        flags=read(annotation)
        if flags.get('exclude_entire_block_from_control_validation') or flags.get('exclude_from_model_training'):
            raise ValueError('operator-invalidated episode cannot supply fluctuation data')
    summary=read(directory/'analysis_summary.json')
    if not (summary.get('stop') or {}).get('verified') or summary.get('error'):
        raise ValueError('completed episode with verified stop required')
    moves=[r for r in read(directory/'mpc_solves.json')['solves'] if r['transaction_committed']]
    cutoff=min(r['transaction_started_monotonic'] for r in moves) if moves else math.inf
    periods=[p for p in summary['periods'] if p['complete'] and p['invalid_fraction']<=.1
        and p['window_end']<=cutoff and p['mean_um'] is not None
        and np.allclose([p['q1'],p['q2']],[50.,20.],atol=1e-7,rtol=0.)]
    if len(periods)<6:raise ValueError('at least six valid pre-action periods required')
    # A missing period is not a shorter time interval. Do not concatenate
    # separated observations into an apparently faster fluctuation waveform.
    if (len({p['epoch'] for p in periods})!=1
            or any(abs(p['window_end']-p['window_start']-10.)>1e-5 for p in periods)
            or any(abs(a['window_end']-b['window_start'])>1e-5 for a,b in zip(periods,periods[1:]))):
        raise ValueError('one contiguous epoch of ten-second source periods required')
    values=np.asarray([p['mean_um'] for p in periods]);x=np.arange(len(values),dtype=float)
    if not np.isfinite(values).all():raise ValueError('finite recorded means required')
    coefficients=np.polyfit(x,values,1);wave=values-np.polyval(coefficients,x)
    return dict(source=directory.name,periods=periods,values_um=values.tolist(),
        detrended_wave_um=wave.tolist(),trend_um_per_period=float(coefficients[0]),
        mean_cv_percent=float(np.mean([p['cv_percent'] for p in periods])),
        direction_changes=int(np.sum(np.diff(values)[:-1]*np.diff(values)[1:]<0)),
        noise_mad_um=float(1.4826*np.median(abs(wave-np.median(wave)))),
        source_sha256=hashlib.sha256((directory/'analysis_summary.json').read_bytes()).hexdigest())


def archived_controller(path: Path):
    name='backend.pid_control._offline_before_restart_prediction'
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:raise ValueError('baseline source unavailable')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    class Baseline(module.PredictiveFeedbackController):
        # Give both methods the same committed-pulse forecast. Only planning of
        # future restart effects differs, not access to already observed history.
        def __init__(self,*args,restart_model,**kwargs):
            super().__init__(*args,**kwargs);self.offline_restart=restart_model
        def _committed_restart_residual(self,times):
            values=np.zeros_like(np.asarray(times,float))
            for r in list(self.history.records)[1:]:values+=self.offline_restart.kernel(np.asarray(times)-r.committed_at_s)
            return np.clip(values,-5.,5.)
        def predict_window(self,start,end):
            value=super().predict_window(start,end)
            cuts=[start]+sorted({r.committed_at_s for r in list(self.history.records)[1:] if start<r.committed_at_s<end})+[end]
            nodes,weights=np.polynomial.legendre.leggauss(8)
            for a,b in zip(cuts,cuts[1:]):
                value+=(b-a)/(2*(end-start))*float(weights@self._committed_restart_residual((a+b)/2+(b-a)*nodes/2))
            return value
    return Baseline


@dataclass(frozen=True)
class Case:
    name: str
    target_change: float
    tau_s: float
    delay_s: float
    gain_scale: float
    restart_um: float
    restart_tau_s: float
    drift_um_per_second: float
    phase_s: float = 0.
    curvature_shift: float = 0.


def simulate(controller_type,case: Case,wave: dict,coefficients,*,duration: int=360) -> dict:
    encoder=object.__new__(PumpHardwareService)
    initial=(50.,20.);profiles=[encoder._default_channel_params_for_q(i+1,q) for i,q in enumerate(initial)]
    domain='declared-offline-curved-world'
    adapter=HistoricalResponseAdapter(dict(output_unit='candidate_axial_strip_px',quadratic=True,
        coefficients=coefficients,tau_s=30.,delay_s=10.),[[20,5],[100,5],[100,25],[50,25]],domain)
    length=plug_length_px_from_equivalent_diameter(75.,50.,50.)
    anchor=MeasurementAnchor(*initial,length/1.5,1.5,50.,50.,domain,'synthetic baseline, not calibration')
    settings=ResidualFeedbackSettings(minimum_prediction_horizon_s=360.,move_weight=.3)
    c=controller_type(PIDConfig(q1_max=100.,total_flow_max=125.,max_flow_change_per_cycle=6.),adapter,anchor,10.,
        experiment_id=case.name,model_source='frozen post-pump curve plus declared perturbation',experimental_authorized=True,
        feedback_settings=settings,actuation_profiles=profiles,global_workpoint_search=True,
        restart_model=RestartResidualModel(-1.5614522796045327,60.))
    periods=[dict(index=i,epoch=1,q1=50.,q2=20.,complete=True,mean_um=75.,cv_percent=8.,invalid_fraction=0.,
        valid_frames=100,mean_length_px=anchor.length_px,window_start=i*10.,window_end=(i+1)*10.,
        source_start=i*10.+.01,source_end=(i+1)*10.-.01,max_source_gap_s=.011) for i in range(6)]
    c.initialize_baseline(dict(periods=periods,mean_length_px=anchor.length_px),initial)
    plant_coefficients=np.asarray(coefficients)+np.array([0.,0.,case.curvature_shift,-case.curvature_shift,0.])
    def features(q):
        r,s=np.log([q[0]/q[1]/3.,sum(q)/90.]);return np.array([r,s,r*r,r*s,s*s])
    reference=features(initial)
    def equilibrium(q):
        physical_length=length*math.exp(case.gain_scale*float((features(q)-reference)@plant_coefficients))
        return equivalent_sphere_diameter_px(physical_length,50.,50.)
    raw=np.asarray(wave['detrended_wave_um']);cycle=np.r_[raw,raw[-2:0:-1]]
    commands=[(0,initial)];state=75.;truth={};observed={};flow=initial
    next_decision=70;trace=[];failures=0;writes=0;delivery=np.zeros(2);timings=[]
    for t in range(1,duration+1):
        physical=next(q for at,q in reversed(commands) if at<=t)
        delayed=next((q for at,q in reversed(commands) if at<=t-case.delay_s),initial)
        state=equilibrium(delayed)+(state-equilibrium(delayed))*math.exp(-1/case.tau_s)
        pulse=np.clip(sum(case.restart_um*math.exp(-(t-at)/case.restart_tau_s) for at,_ in commands[1:] if at<=t),-5.,5.)
        position=((t+case.phase_s)/10)%len(cycle)
        fluctuation=float(np.interp(position,np.arange(len(cycle)+1),np.r_[cycle,cycle[0]]))
        value=state+pulse+fluctuation+case.drift_um_per_second*max(0,t-60)
        truth[t]=value;observed[t]=value+.03*math.sin(1.7*t)
        delivery+=np.asarray(physical)/60.
        if t<next_decision:continue
        mean=float(np.mean([observed[k] for k in range(t-9,t+1)]))
        item=PIDInput(75.+case.target_change,mean,*flow,10.,t,True,True,droplet_count=100,measurement_noise_est=wave['mean_cv_percent'])
        began=time.perf_counter();candidate,command=c.propose_at(item,window_start=t-10.,window_end=float(t),decision_at=float(t))
        timings.append((time.perf_counter()-began)*1000.)
        if command.freeze_feedback or command.suggested_stop:
            failures+=1;next_decision=t+10
        else:
            requested=(command.q1,command.q2)
            params=[encoder._channel_params_preserving_profile(p,q) for p,q in zip(profiles,requested)]
            actual=tuple(float(PumpHardwareService.flow_from_channel_params_strict(p)) for p in params)
            if not c.domain.contains(actual) or max(abs(a-b) for a,b in zip(actual,requested))>.5:
                failures+=1;break
            if max(abs(a-b) for a,b in zip(actual,flow))<1e-8:
                c=candidate;next_decision=t+10
            else:
                completed=t+5;candidate.commit_applied(str(writes+1),float(completed),actual)
                c=candidate;commands.append((completed,actual));flow=actual;profiles=params;writes+=1
                next_decision=completed+int(math.ceil(c.settings.restart_exclusion_s))+10
        trace.append(dict(t=t,mean_um=mean,error_um=mean-(75.+case.target_change),flows=list(flow),writes=writes,
            prediction=list(command.mpc_prediction_um),reason=command.reason,freeze=command.freeze_feedback))
    target=75.+case.target_change;ended=t
    sample_ends=list(range(max(70,ended-180),ended+1,10))
    errors=np.array([np.mean([truth[k] for k in range(end-9,end+1)])-target for end in sample_ends])
    return dict(case=asdict(case),wave_source=wave['source'],ended_at_s=ended,transactions=writes,failed_proposals=failures,
        late_mae_um=float(np.mean(abs(errors))),late_band_fraction=float(np.mean(abs(errors)<=1)),
        max_abs_late_error_um=float(np.max(abs(errors))),delivery_ul=delivery.tolist(),
        solve_p95_ms=float(np.percentile(timings,95)),trajectory=trace,commands=commands)


def run(args) -> None:
    if args.output.exists():raise ValueError('refuse output overwrite')
    args.output.mkdir(parents=True)
    # None of these constructors may be reached by this offline evaluation.
    def forbidden(*a,**k):raise AssertionError('hardware construction forbidden in offline evaluation')
    PumpHardwareService.__init__=forbidden
    before=archived_controller(args.baseline_source)
    coefficients=read(args.historical_model)['steady_model']['coefficients']
    names=['round2_cv10_target72p5_run01','round2_optimized_target72p5_run04']
    train=[load_wave(args.data_root/name) for name in names]
    protocol=dict(schema='offline-fluctuating-control-v1',hardware_requested=False,physical_counterfactual_replay=False,
        source_policy='post-pump; complete valid pre-action periods; operator outlet-fault block excluded',
        curves='original nonmonotone log-ratio/total quadratic; no monotonic constraint',
        coefficients=coefficients,training_waves=train,paired_input_domain=dict(q1=[20,100],q2=[5,25],total_max=125,max_step=6),
        paired_horizon_s=360,controllers='same history, committed residual, bounds, encoding, fluctuation, baseline and clock',
        baseline_source_sha256=hashlib.sha256(args.baseline_source.read_bytes()).hexdigest(),
        caveat='Later episode was already seen during the conversation; chronological verification, not external blind validation')
    write(args.output/'protocol.json',protocol)
    cases=[Case('train-hold',0.,30.,10.,1.,-1.56,60.,0.),Case('train-reach',-2.5,45.,15.,.85,-2.,75.,.001),
        Case('train-curvature',-3.,60.,20.,1.15,-1.,40.,-.001,7.,.02),Case('train-positive-target',1.5,25.,0.,1.,-2.5,90.,0.,11.)]
    if args.quick:cases=cases[:2]
    results=[]
    def evaluate(case,wave,split):
        old=simulate(before,case,wave,coefficients,duration=args.seconds)
        new=simulate(PredictiveFeedbackController,case,wave,coefficients,duration=args.seconds)
        row=dict(split=split,name=case.name,before=old,after=new);results.append(row)
        write(args.output/'results.json',dict(protocol='protocol.json',cases=results))
        print(json.dumps(dict(split=split,name=case.name,mae=[old['late_mae_um'],new['late_mae_um']],
            band=[old['late_band_fraction'],new['late_band_fraction']],transactions=[old['transactions'],new['transactions']],
            failures=[old['failed_proposals'],new['failed_proposals']])),flush=True)
    for i,case in enumerate(cases):evaluate(case,train[i%len(train)],'development')
    write(args.output/'development_complete_before_verification.json',dict(selected_change='prospective restart dynamics in trajectory optimization; no empirical parameter search',cases=len(results)))
    holdout=load_wave(args.data_root/'next_cv10_target72p5_run01')
    write(args.output/'verification_wave.json',holdout)
    verification=[Case('verify-hold',0.,45.,10.,.9,-1.8,70.,0.,3.,-.02),
        Case('verify-large-gap',-3.,55.,20.,1.1,-2.3,80.,.001,13.,-.01),
        Case('verify-positive-pulse',-2.,30.,5.,1.,.8,35.,-.001,23.,.015),
        Case('verify-weak-response',1.5,75.,25.,.7,-1.,45.,0.,31.,-.015)]
    if args.quick:verification=verification[:1]
    for case in verification:evaluate(case,holdout,'chronological_verification')


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',type=Path,required=True);p.add_argument('--historical-model',type=Path,required=True)
    p.add_argument('--baseline-source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seconds',type=int,default=360);p.add_argument('--quick',action='store_true')
    args=p.parse_args()
    if not 180<=args.seconds<=660:p.error('duration must be180..660 seconds')
    run(args)


if __name__=='__main__':main()
