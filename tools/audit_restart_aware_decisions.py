"""Evaluate archived decision states; never a counterfactual physical replay."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter,MeasurementAnchor
from backend.pid_control.input_history import AppliedInput
from backend.pid_control.models import PIDInput
from backend.pid_control.predictive_feedback import PredictiveFeedbackController,ResidualFeedbackSettings
from backend.pid_control.response_path import ObservedResponsePath
from backend.pump_hardware.service import PumpHardwareService
from tools.offline_fluctuating_control import archived_controller,read,write


def run(args):
    if args.output.exists():raise ValueError('refuse audit overwrite')
    original=archived_controller(args.baseline_source).__bases__[0]
    session=read(args.session/'session_plan.json');baseline=read(args.session/'live_baseline.json')
    model=read(args.historical_model);path=ObservedResponsePath.from_record(read(args.response_path))
    profile=ResidualFeedbackSettings.from_profile(read(args.control_profile))
    adapter=HistoricalResponseAdapter(dict(model['steady_model'],tau_s=model['model']['tau_s'],delay_s=model['model']['delay_s']),
        model['steady_support_points'],'current50x50_live_conditional_transfer')
    anchor=MeasurementAnchor(50.,20.,baseline['mean_length_px'],session['apparatus']['scale_um_per_px'],50.,50.,adapter.domain,
        'archived current-session baseline; recorded-state review only')
    encoder=object.__new__(PumpHardwareService)
    def create(cls):
        profiles=[encoder._default_channel_params_for_q(i+1,q) for i,q in enumerate((50.,20.))]
        c=cls(PIDConfig(q1_max=58.,total_flow_max=83.,max_flow_change_per_cycle=6.),copy.deepcopy(adapter),anchor,10.,
            experiment_id='recorded-state-audit',model_source='frozen source model',experimental_authorized=True,
            response_path=path,use_mean_baseline=True,tracking_settings=profile,global_workpoint_search=True,
            actuation_profiles=profiles)
        c.initialize_baseline(baseline,(50.,20.));return c
    controls={'before':create(original),'after':create(PredictiveFeedbackController)}
    rows=[];start=read(args.session/'block_clock.json')['started_monotonic']
    for index,record in enumerate(read(args.session/'mpc_solves.json')['solves']):
        p=record['source_period'];decisions={}
        for name,c in controls.items():
            item=PIDInput(session['target_um'],p['mean_um'],p['q1'],p['q2'],10.,record['command']['frame_id'],True,True,
                droplet_count=p['valid_frames'],measurement_noise_est=p['cv_percent'])
            nominal=c.predict_window(p['window_start'],p['window_end'])
            stored=record['proposed_controller']['last_feedback']['nominal_window_mean_um']
            if abs(nominal-stored)>1e-7:raise ValueError('committed-history model does not reproduce archived window prediction')
            now=record.get('transaction_started_monotonic',p['window_end']+.02)
            candidate,command=c.propose_at(item,window_start=p['window_start'],window_end=p['window_end'],decision_at=now)
            decisions[name]=dict(requested=[command.q1,command.q2],would_change=max(abs(command.q1-p['q1']),abs(command.q2-p['q2']))>1e-6,
                freeze=command.freeze_feedback,prediction=list(command.mpc_prediction_um),
                restart_cost=getattr(candidate,'last_restart_evaluation',{}))
            if record['transaction_committed']:
                # Retain the real input history even when the revised decision
                # differs; later measured samples are not revised-run outcomes.
                actual=record['verified_flows_ul_min'];completed=record['transaction_completed_monotonic']
                candidate.history.commit(AppliedInput(f'recorded-{index}',completed,*actual))
                candidate.dispatch_duration_s=completed-now;candidate._proposal=None
                candidate.actuation_profiles=[encoder._channel_params_preserving_profile(q,a)
                    for q,a in zip(candidate.actuation_profiles,actual)]
            controls[name]=candidate
        rows.append(dict(window_end_s=p['window_end']-start,measured_um=p['mean_um'],
            original_committed=record['transaction_committed'],actual_source_request=[record['command']['q1'],record['command']['q2']],**decisions))
    write(args.output,dict(hardware_requested=False,physical_counterfactual_replay=False,
        protocol='actual input history retained; source-window nominal predictions matched; decision time approximated by transaction start or window end+.02s',
        decisions=rows,before_change_decisions=sum(r['before']['would_change'] for r in rows),
        after_change_decisions=sum(r['after']['would_change'] for r in rows)))
    print([(round(r['window_end_s'],1),r['before']['would_change'],r['after']['would_change']) for r in rows])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('session','historical-model','response-path','control-profile','baseline-source','output'):
        p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
