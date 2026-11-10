"""Re-evaluate decisions on actual committed history, without counterfactual measurements."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import numpy as np

from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter,MeasurementAnchor
from backend.pid_control.input_history import AppliedInput
from backend.pid_control.model_observer import ModelObserverSettings
from backend.pid_control.models import PIDInput
from backend.pid_control.predictive_feedback import ResidualFeedbackSettings
from backend.pid_control.response_path import ObservedResponsePath
from backend.pump_hardware.service import PumpHardwareService
from tools.benchmark_model_feedback import ModelFeedbackController
from tools.offline_fluctuating_control import read,write
from tools.refine_model_learning import frozen_feedback_controller


def run(args) -> None:
    if args.output.exists():raise ValueError('refuse audit overwrite')
    def forbidden(*a,**k):raise AssertionError('offline decision audit cannot construct hardware')
    PumpHardwareService.__init__=forbidden
    source=args.session/'mpc_solves.json';solves=read(source)['solves']
    baseline=read(args.session/'live_baseline.json');before=frozen_feedback_controller(args.archive)
    path=ObservedResponsePath.from_record(read(args.path))
    encoder=object.__new__(PumpHardwareService)
    profiles=[encoder._default_channel_params_for_q(i+1,q) for i,q in enumerate((50.,20.))]
    rows=[]
    for index,row in enumerate(solves):
        if index not in (0,1,len(solves)//2,len(solves)-1):continue
        p=row['source_period'];e=row['proposed_controller'];results={}
        for mode,cls in [('before',before),('after',ModelFeedbackController)]:
            adapter=HistoricalResponseAdapter(dict(output_unit='candidate_axial_strip_px',quadratic=True,
                coefficients=e['formula_coefficients'],tau_s=e['tau_prior_s'],delay_s=e['delay_prior_s']),
                [[20,5],[58,5],[58,25],[50,25]],e['measurement_domain'])
            anchor=MeasurementAnchor(50.,20.,baseline['mean_length_px'],50/33,50.,50.,adapter.domain,
                'same archived baseline; conditional channel-wall scale')
            c=cls(PIDConfig(q1_max=58.,total_flow_max=83.,max_flow_change_per_cycle=6.),adapter,anchor,10.,
                experiment_id='offline-gear-audit',model_source=str(source),experimental_authorized=True,
                feedback_settings=ResidualFeedbackSettings(**e['active_control_settings']),
                actuation_profiles=profiles,global_workpoint_search=True,response_path=path,use_mean_baseline=True)
            c.initialize_baseline(baseline,(50.,20.))
            for j,old in enumerate(solves[:index]):
                if old.get('transaction_committed'):
                    c.history.commit(AppliedInput(str(j),old['transaction_completed_monotonic'],*old['verified_flows_ul_min']))
            observer=e['model_observer'];c.model_observer.settings=ModelObserverSettings(**observer['settings'])
            c.model_observer.state=np.asarray(observer['state_um'])
            c.model_observer.covariance=np.asarray(observer['covariance'])
            c.model_observer.updated_at=observer['updated_at']
            c.dispatch_duration_s=e['dispatch_duration_used_s']
            item=PIDInput(row['command']['diameter_error']+p['mean_um'],p['mean_um'],p['q1'],p['q2'],
                10.,row['command']['frame_id'],True,True,droplet_count=p['valid_frames'],measurement_noise_est=p['cv_percent'])
            # Exact decision start was not archived. Use one disclosed latency
            # for both solves, not the transaction completion as decision time.
            command,plan,_=c._solve(item,np.array([p['q1'],p['q2']]),p['window_end']+.25,np.zeros(c.settings.horizon))
            results[mode]=dict(flows=[command.q1,command.q2],freeze=command.freeze_feedback,
                reason=command.reason,plan=plan,decision=c.last_restart_evaluation)
        rows.append(dict(index=index,current_flows=[p['q1'],p['q2']],measured_um=p['mean_um'],
            recorded_command=[row['command']['q1'],row['command']['q2']],**results))
        print(dict(index=index,flows={mode:results[mode]['flows'] for mode in results},
            gear=results['after']['decision'].get('gear')),flush=True)
    write(args.output,dict(hardware_requested=False,physical_counterfactual_replay=False,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),decision_latency_assumption_s=.25,
        caveat='Archived observer state and actual commits only; missing original decision clock and warm plan reconstructed explicitly. New actions are not committed and no physical success is inferred.',
        decisions=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('session','archive','path','output'):p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
