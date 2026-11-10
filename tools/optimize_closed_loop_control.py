"""Paired control-performance tuning with TS encoding and restart disturbances.

No device instances, connections or physical response claims. The simulator
integrates its own dynamics; candidate selection never reads holdout scores.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.stats import qmc

from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter, MeasurementAnchor
from backend.pid_control.models import PIDInput
from backend.pid_control.predictive_feedback import PredictiveFeedbackController, ResidualFeedbackSettings
from backend.pump_hardware.service import PumpHardwareService
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter


@dataclass(frozen=True)
class Scenario:
    name: str
    initial: tuple[float,float]
    target_change: float
    tau_s: float
    delay_s: float
    gain_scale: float
    restart_um: float
    restart_tau_s: float
    disturbance_um: float
    transaction_s: int
    noise_phase: float
    baseline_um: float = 75.
    nominal_coefficients: tuple[float,...] = (-.4,.2)


def scenarios(holdout: bool) -> list[Scenario]:
    # Different joint parameter combinations, fixed before optimization.
    starts=[(60.,22.),(80.,18.),(100.,15.)]
    rows=[]
    for i in range(6):
        rows.append(Scenario(('holdout-' if holdout else 'train-')+str(i),starts[(i+int(holdout))%3],
            (2. if i%2 else -2.)*(1.15 if holdout else 1.),
            (25.,55.,90.)[(i+int(holdout))%3],
            (5.,20.,40.)[(i//2+int(holdout))%3],
            (.65,1.,1.35)[(i+2*int(holdout))%3],
            (0.,1.,2.)[(i+int(holdout))%3],
            (15.,30.,50.)[(i//2+int(holdout))%3],
            (1. if i%2 else -1.)*(.8 if holdout else 1.),
            5 if i%2 else 4, .8*int(holdout)+i*.2))
    return rows


def baseline_controller(s: Scenario, settings: ResidualFeedbackSettings, *,
                        tracking_settings: ResidualFeedbackSettings | None = None,
                        actuation_profiles=None,global_workpoint_search: bool = False) -> PredictiveFeedbackController:
    adapter=HistoricalResponseAdapter(dict(output_unit='candidate_axial_strip_px',quadratic=len(s.nominal_coefficients)==5,
        coefficients=list(s.nominal_coefficients),tau_s=30.,delay_s=20.),[[20,5],[200,5],[200,25],[50,25]],'synthetic-control-world')
    anchor=MeasurementAnchor(*s.initial,plug_length_px_from_equivalent_diameter(s.baseline_um,50.,50.)/1.5,
        1.5,50.,50.,adapter.domain,'synthetic baseline, not an apparatus calibration')
    control=PredictiveFeedbackController(PIDConfig(max_flow_change_per_cycle=2.),adapter,anchor,10.,
        experiment_id=s.name,model_source='declared synthetic model',experimental_authorized=True,
        feedback_settings=settings,tracking_settings=tracking_settings,actuation_profiles=actuation_profiles,
        global_workpoint_search=global_workpoint_search)
    periods=[dict(index=i,epoch=1,q1=s.initial[0],q2=s.initial[1],complete=True,mean_um=s.baseline_um,cv_percent=1.5,
        invalid_fraction=0.,valid_frames=100,mean_length_px=anchor.length_px,window_start=10.*i,
        window_end=10.*(i+1),source_start=10.*i+.01,source_end=10.*(i+1)-.01,max_source_gap_s=.1) for i in range(6)]
    control.initialize_baseline(dict(periods=periods,mean_length_px=anchor.length_px),s.initial)
    return control


def trial(s: Scenario, settings: ResidualFeedbackSettings, *, duration_s: int = 660,
          maximum_transactions: int | None = None,scheduled: bool = False,
          allocate_encoded: bool = False,global_workpoint_search: bool = False) -> dict:
    # Calling only the pure encoder on an uninitialized shell cannot open a port.
    encoder=object.__new__(PumpHardwareService)
    profiles=[encoder._default_channel_params_for_q(i+1,q) for i,q in enumerate(s.initial)]
    s=replace(s,initial=tuple(float(PumpHardwareService.flow_from_channel_params_strict(p)) for p in profiles))
    control=baseline_controller(s,ResidualFeedbackSettings() if scheduled else settings,
        tracking_settings=settings if scheduled else None,actuation_profiles=profiles if allocate_encoded else None)
    control.global_workpoint_search=global_workpoint_search
    flow=s.initial;commands=[(0,s.initial)];state=s.baseline_um;observed={};truth={};trace=[]
    pulses=[];delivery=np.zeros(2);next_decision=70;failures=0;noop=0;writes=0;solve_times=[]
    target=s.baseline_um+s.target_change;reason='deadline';withheld=0;qualified=False
    def static(q):
        # Independent equilibrium calculation; not controller.predict_at().
        def features(q):
            r=math.log(q[0]/q[1]/3.);v=math.log(sum(q)/90.)
            return np.array([r,v,r*r,r*v,v*v] if len(s.nominal_coefficients)==5 else [r,v])
        change=float(np.asarray(s.nominal_coefficients)@(features(q)-features(s.initial)))
        length=control.anchor.length_px*1.5*math.exp(s.gain_scale*change)
        return control.anchor.diameter(length/1.5)
    for t in range(1,duration_s+1):
        physical=next(q for at,q in reversed(commands) if at<=t)
        delayed=next((q for at,q in reversed(commands) if at<=t-s.delay_s),s.initial)
        state=static(delayed)+(state-static(delayed))*math.exp(-1/s.tau_s)
        pulse=sum(s.restart_um*math.exp(-(t-at)/s.restart_tau_s) for at in pulses if at<=t)
        disturbance=(s.disturbance_um if t>=240 else 0.)+.15*math.sin(t/100.)
        true=state+pulse+disturbance
        measurement=true+.10*math.sin(1.7*t+s.noise_phase)+.04*math.cos(.7*t)
        truth[t]=true;observed[t]=measurement;delivery+=np.asarray(physical)/60.
        if maximum_transactions is not None and max(delivery)>=900.:
            reason='volume_budget';break
        if maximum_transactions is not None and t>=360 and not qualified:
            reason='no_qualified_response_within_300s';break
        if t<next_decision:continue
        mean=float(np.mean([observed[k] for k in range(t-9,t+1)]))
        item=PIDInput(target,mean,*flow,10.,t,True,True,droplet_count=100,measurement_noise_est=8.)
        began=time.perf_counter()
        candidate,command=control.propose_at(item,window_start=t-10.,window_end=float(t),decision_at=float(t))
        solve_times.append((time.perf_counter()-began)*1000.)
        if command.freeze_feedback or command.suggested_stop:
            failures+=1;next_decision=t+10
        else:
            requested=(command.q1,command.q2)
            encoded=[encoder._channel_params_preserving_profile(p,q) for p,q in zip(profiles,requested)]
            actual=tuple(float(PumpHardwareService.flow_from_channel_params_strict(p)) for p in encoded)
            if (not control.domain.contains(actual) or max(abs(a-b) for a,b in zip(actual,requested))>.5):
                failures+=1;reason='invalid_encoded_proposal';break
            elif max(abs(a-b) for a,b in zip(actual,flow))<1e-8:
                # A controller-state-only update, no fictitious physical pulse.
                noop+=1;control=candidate;next_decision=t+10
            elif maximum_transactions is not None and writes>=maximum_transactions:
                withheld+=1;control=candidate;next_decision=t+10
            else:
                completed=t+s.transaction_s
                candidate.commit_applied(str(writes),float(completed),actual)
                control=candidate;commands.append((completed,actual));pulses.append(completed)
                flow=actual;profiles=encoded;writes+=1
                next_decision=completed+int(math.ceil(control.settings.restart_exclusion_s))+10
        trace.append(dict(time_s=t,measured_um=mean,error_um=mean-target,flows=list(flow),writes=writes,
            profile_phase=control.profile_phase,proposal_reason=command.reason,
            freeze_feedback=command.freeze_feedback,solver_errors=control.last_solver_errors,
            feasible_incumbent_used=control.last_incumbent_used))
        if len(trace)>=3 and all(abs(x['error_um'])<=1. for x in trace[-3:]):qualified=True
    ended=t
    late_start=max(70,ended-180)
    late=[float(np.mean([truth[k] for k in range(t-9,t+1)]))-target for t in range(late_start,ended+1,10)]
    all_errors=[r['error_um'] for r in trace]
    hit=next((r['time_s']-60 for i,r in enumerate(trace) if i>=2 and
        all(abs(x['error_um'])<=1. for x in trace[i-2:i+1])),None)
    band=float(np.mean(abs(np.asarray(late))<=1.))
    mae=float(np.mean(abs(np.asarray(late))))
    # Fixed weights, not adjusted after looking at test scenarios.
    score=mae+2*(1-band)+.002*writes+.002*(hit if hit is not None else duration_s)+5*failures
    if reason=='volume_budget':score+=5.
    return dict(name=s.name,late_mae_um=mae,late_band_fraction=band,termination_reason=reason,
        ended_at_s=ended,maximum_transactions=maximum_transactions,withheld_for_budget=withheld,
        first_three_window_hit_s=hit,maximum_abs_mean_error_um=max(abs(np.asarray(all_errors)),default=0.),
        transactions=writes,failed_proposals=failures,no_write_updates=noop,delivery_ul=delivery.tolist(),
        solve_p95_ms=float(np.percentile(solve_times,95)) if solve_times else None,
        score=float(score),trajectory=trace)


def evaluate(cases: list[Scenario], settings: ResidualFeedbackSettings) -> dict:
    rows=[dict(trial(s,settings,scheduled=True),budget_kind='same_wall_clock_no_artificial_count_cap') for s in cases]
    return dict(score=float(np.mean([r['score'] for r in rows])),
        mean_late_mae_um=float(np.mean([r['late_mae_um'] for r in rows])),
        mean_late_band_fraction=float(np.mean([r['late_band_fraction'] for r in rows])),
        total_transactions=sum(r['transactions'] for r in rows),
        failed_proposals=sum(r['failed_proposals'] for r in rows),
        hit_cases=sum(r['first_three_window_hit_s'] is not None for r in rows),
        mean_first_hit_s=float(np.mean([r['first_three_window_hit_s'] if r['first_three_window_hit_s'] is not None
            else 660. for r in rows])),cases=rows)


def candidates(count: int) -> list[ResidualFeedbackSettings]:
    points=qmc.Sobol(7,scramble=True,seed=20261109).random_base2(int(math.ceil(math.log2(count))))[:count]
    result=[ResidualFeedbackSettings()]
    for p in points:
        result.append(ResidualFeedbackSettings(proportional=float(.5*p[0]),
            integral_per_second=float(10**(-2.7+1.5*p[1])),innovation_smoothing=float(.2+.7*p[2]),
            move_weight=float(10**(-2.+2*p[3])),target_zone_fraction=float(.2+.5*p[4]),
            minimum_prediction_horizon_s=float(100.+180*p[5]),
            restart_exclusion_s=(5.,15.,30.)[min(2,int(3*p[6]))]))
    return result


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--candidates',type=int,default=16)
    args=parser.parse_args()
    if args.output.exists():parser.error('refuse overwrite')
    if not 2<=args.candidates<=64:parser.error('candidate count must be 2..64')
    args.output.mkdir(parents=True)
    (args.output/'sources').mkdir()
    for source in (Path(__file__),Path('backend/pid_control/predictive_feedback.py'),Path('backend/pump_hardware/service.py')):
        shutil.copyfile(source,args.output/'sources'/source.name)
    settings=candidates(args.candidates)
    protocol=dict(synthetic_only=True,hardware_accessed=False,not_a_new_physical_blind_test=True,
        training_cases=[asdict(s) for s in scenarios(False)],holdout_cases=[asdict(s) for s in scenarios(True)],
        selection_uses_holdout=False,simulation_duration_s=660,artificial_transaction_cap=None,
        settings_schedule='baseline approach; selected tracking settings after three valid in-band observations',
        assumptions='TS pure encoding; independent lag integration; assumed positive restart pulses; no measured pressure model',
        parameter_candidates=[asdict(s) for s in settings],
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),Path('backend/pid_control/predictive_feedback.py'))})
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    training=[]
    for i,s in enumerate(settings):
        result=evaluate(scenarios(False),s)
        training.append(result)
        print(json.dumps(dict(candidate=i,score=result['score'],mae=result['mean_late_mae_um'],
            band=result['mean_late_band_fraction'],transactions=result['total_transactions'])),flush=True)
        (args.output/f'training_{i:02d}.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    chosen=int(np.argmin([r['score'] for r in training]))
    selection=dict(candidate=chosen,settings=asdict(settings[chosen]),training_score=training[chosen]['score'])
    (args.output/'selection_before_holdout.json').write_text(json.dumps(selection,indent=2),encoding='utf-8')
    profile=dict(schema='closed-loop-control-profile-v1',experimental_only=True,
        physical_performance_validated=False,settings=selection['settings'],
        selection_protocol_sha256=hashlib.sha256((args.output/'protocol.json').read_bytes()).hexdigest(),
        use='baseline approach then tuned tracking; direct tuned tracking after a measured workpoint handoff')
    (args.output/'tracking_profile.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
    baseline=evaluate(scenarios(True),settings[0])
    optimized=evaluate(scenarios(True),settings[chosen])
    result=dict(selection=selection,baseline=baseline,optimized=optimized,
        synthetic_only=True,hardware_accessed=False,physical_performance_improvement_established=False)
    (args.output/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:{a:b for a,b in v.items() if a!='cases'} if isinstance(v,dict) else v
        for k,v in result.items()},indent=2))


if __name__=='__main__':main()
