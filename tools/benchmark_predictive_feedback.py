"""Independent delayed synthetic plant: compare MPC with and without feedback."""
from __future__ import annotations

import argparse,copy,json,math,time
from pathlib import Path
import numpy as np

from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter,MeasurementAnchor
from backend.pid_control.models import PIDInput
from backend.pid_control.predictive_feedback import PredictiveFeedbackController,ResidualFeedbackSettings
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter


def trial(feedback,*,target=78.,plant_tau=40.,plant_delay=20.,disturbance_step=1.5):
    adapter=HistoricalResponseAdapter(dict(output_unit='candidate_axial_strip_px',quadratic=False,
        coefficients=[-.4,.2],tau_s=30.,delay_s=20.),[[20,5],[200,5],[200,25],[50,25]],'synthetic-only')
    anchor=MeasurementAnchor(60.,22.,plug_length_px_from_equivalent_diameter(75.,50.,50.)/1.5,
        1.5,50.,50.,adapter.domain,'explicit artificial baseline')
    settings=ResidualFeedbackSettings(proportional=.25 if feedback else 0.,integral_per_second=.02 if feedback else 0.)
    control=PredictiveFeedbackController(PIDConfig(max_flow_change_per_cycle=2.),adapter,anchor,10.,
        experiment_id='simulation',model_source='synthetic-explicit',experimental_authorized=True,feedback_settings=settings)
    # Use a baseline fixture generated directly, without relying on test imports.
    periods=[dict(index=i,epoch=1,q1=60.,q2=22.,complete=True,mean_um=75.,cv_percent=12.,
        invalid_fraction=0.,valid_frames=100,mean_length_px=anchor.length_px,window_start=10.*i,
        window_end=10.*(i+1),source_start=10.*i+.01,source_end=10.*(i+1)-.01,max_source_gap_s=.1) for i in range(6)]
    # Baseline qualification is separate; its CV here is1.5%, tracking CV12%.
    for p in periods:p['cv_percent']=1.5
    control.initialize_baseline(dict(periods=periods,mean_length_px=anchor.length_px),(60.,22.))
    plant=copy.deepcopy(control);flow=(60.,22.);commands=[(0.,flow)];state=75.;ys={};rows=[];latencies=[]
    for t in range(1,1261):
        # Independent time-domain integration, including a different time
        # constant from the controller; no use of controller.predict_at().
        delayed=next(q for at,q in reversed(commands) if at<=t-plant_delay) if t>=plant_delay else commands[0][1]
        equilibrium=plant.static_diameter(delayed)
        state=equilibrium+(state-equilibrium)*math.exp(-1/plant_tau)
        disturbance=0. if t<240 else disturbance_step+.3*math.sin((t-240)/180.)
        mean_noise=.12*math.sin(t*1.7)+.06*math.cos(t*.7)
        ys[t]=state+disturbance+mean_noise
        if t<70 or (t-70)%20:continue
        measured=float(np.mean([ys[k] for k in range(t-9,t+1)]))
        item=PIDInput(target,measured,*flow,20.,t,True,True,droplet_count=100,measurement_noise_est=12.)
        began=time.perf_counter()
        candidate,command=control.propose_at(item,window_start=t-10.,window_end=float(t),decision_at=float(t))
        latencies.append((time.perf_counter()-began)*1000)
        if command.freeze_feedback:raise RuntimeError(command.reason)
        requested=(command.q1,command.q2)
        if max(abs(a-b) for a,b in zip(requested,flow))>1e-6:
            candidate.commit_applied(str(t),float(t+5),requested)
            commands.append((float(t+5),requested));flow=requested
        control=candidate
        rows.append(dict(time_s=t,measured_um=measured,error_um=measured-target,flows=list(flow),
            compensation_um=control.last_feedback['compensation_um']))
    late=[r for r in rows if r['time_s']>=600]
    return dict(feedback=feedback,tracking_cv_percent=12.,late_mae_um=float(np.mean([abs(r['error_um']) for r in late])),
        late_max_abs_error_um=float(max(abs(r['error_um']) for r in late)),
        late_in_one_um_fraction=float(np.mean([abs(r['error_um'])<=1. for r in late])),
        median_solve_ms=float(np.median(latencies)),trajectory=rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--matrix',action='store_true')
    args=parser.parse_args()
    if args.matrix:
        cases=[]
        for target in (72.5,78.):
            for tau in (20.,80.):
                for delay in (5.,40.):
                    parameters=dict(target=target,plant_tau=tau,plant_delay=delay,
                        disturbance_step=1.5 if delay==5. else -1.5)
                    compared={name:trial(enabled,**parameters) for name,enabled in [('nominal',False),('feedback',True)]}
                    cases.append(dict(parameters=parameters,**compared))
        result=dict(synthetic_only=True,hardware_accessed=False,physical_parameters_identified=False,
            duration_s=1260,decision_period_s=20,controller_tau_prior_s=30,controller_delay_prior_s=20,
            cases=cases,improved_cases=sum(c['feedback']['late_mae_um']<c['nominal']['late_mae_um'] for c in cases),
            worst_feedback_late_mae_um=max(c['feedback']['late_mae_um'] for c in cases))
    else:
        result=dict(synthetic_only=True,hardware_accessed=False,
            physical_parameters_identified=False,nominal=trial(False),feedback=trial(True))
    with args.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    def compact(value):
        if isinstance(value,dict):return {k:compact(v) for k,v in value.items() if k!='trajectory'}
        if isinstance(value,list):return [compact(v) for v in value]
        return value
    print(json.dumps(compact(result),indent=2))


if __name__=='__main__':main()
