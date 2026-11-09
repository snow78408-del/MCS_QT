"""Explicitly authorized experimental historical MPC; never formal model promotion."""
from __future__ import annotations

from dataclasses import asdict, replace
import hashlib,json,math,sys,time,shutil
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from backend.device_lock import DeviceLock,camera_lock_key,normalize_port_key
from backend.orchestrator.steady_window import steady_window_metrics
from backend.optimization.models import OptimizationObservation
from backend.pid_control.commissioning_mpc import HistoricalCommissioningMPCController
from backend.pid_control.prediction_feedback import HistoricalPredictionFeedbackController
from backend.pid_control.measured_search import MeasuredResponseSearchController
from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter,MeasurementAnchor
from backend.pid_control.models import PIDInput
from backend.pump_hardware.config import SerialConfig
from backend.pump_hardware.service import PumpHardwareService
from backend.pump_hardware.discovery import discover_ts_pump
from backend.vision.cameras.adapters.hikrobot_camera import HikrobotCameraAdapter
from backend.vision.online_observer import OnlineDropletObserver
from backend.vision.rectified_roi import wall_separation_px
from tools.run_live_mpc_validation import load_inputs,parser as base_parser
from tools.run_a_first_three import AFirstThreeSession
from tools.run_q1_response import ResponseSession,ResponseRecorder
from tools.plant_flow_transient_capture import CaptureLifecycleError,validate_session_plan,live_effective_config,declared


def qualify(periods,count=6):
    group=periods[-count:]
    if len(group)!=count or any(not p['complete'] or p['mean_um'] is None or p['invalid_fraction']>.1 for p in group):return None
    if any(b['index']!=a['index']+1 or b['epoch']!=a['epoch'] for a,b in zip(group,group[1:])):return None
    obs=[OptimizationObservation(0,p['q1'],p['q2'],p['mean_um'],None,p['cv_percent'],p['valid_frames']) for p in group]
    metrics=steady_window_metrics(obs)
    if metrics.combined_cv_percent is None or metrics.combined_cv_percent>5 or metrics.trend_excursion_um>max(1.,2*metrics.residual_noise_um):return None
    return dict(periods=group,metrics=asdict(metrics),mean_length_px=float(np.mean([p['mean_length_px'] for p in group])),independent_droplet_count=None,formal_mpc_qualified=False)


def make_controller(mode, *args, **kwargs):
    controller_type = (MeasuredResponseSearchController if mode == 'measured-search'
                       else HistoricalPredictionFeedbackController if mode == 'prediction-feedback'
                       else HistoricalCommissioningMPCController if mode == 'mpc' else None)
    if controller_type is None:
        raise ValueError('Unknown experimental controller')
    return controller_type(*args, **kwargs)


def settled_response(periods, not_before):
    """Restart decompression samples remain diagnostic, never feedback evidence."""
    result = qualify(periods, 6)
    if result is None or any(p['source_start'] < not_before for p in result['periods']):
        return None
    return result


def response_observation_fits(now, deadline, wait_seconds, single_response=False):
    # Reserve transaction time, six fresh feedback periods and final observation.
    return deadline-now >= wait_seconds + 30. + 60. + (10. if single_response else 70.)


def settled_control_input(target_um, current, settled, frame_id):
    """Use the same six-period centre for decisions and before/after evidence."""
    return PIDInput(target_um, settled['metrics']['mean_um'], *current, 10., frame_id, True, True,
        droplet_count=min(p['valid_frames'] for p in settled['periods']),
        measurement_noise_est=settled['metrics']['combined_cv_percent'])


def diagnostic_probe_on_hold(controller, item, command, *, enabled, transactions):
    """An explicitly selected one-channel identification step, not target PI.

    Kept outside the controller so its HOLD is preserved in the source evidence.
    Normal transaction admission, reserve and post-restart settling still apply.
    """
    if (not enabled or transactions or command.freeze_feedback or command.suggested_stop
            or abs(item.target_diameter_um-item.current_diameter_um) <= controller.config.diameter_deadband
            or max(abs(command.q1-item.current_q1),abs(command.q2-item.current_q2)) >= 1e-6):
        return command
    cfg=controller.config
    q=(item.current_q1+min(1.,cfg.max_flow_change_per_cycle),item.current_q2)
    if (q[0]>min(100.,cfg.q1_max) or q[1]>min(25.,cfg.q2_max)
            or q[0]<cfg.q1_min or q[1]<cfg.q2_min or sum(q)>cfg.total_flow_max
            or q[0]<2*q[1] or q[0]-q[1]<cfg.min_q1_q2_gap or not controller.adapter.supports(q)):
        return command
    return replace(command,q1=q[0],q2=q[1],adjustment=q[0]-item.current_q1,
        reason='explicit single-channel diagnostic excitation after controller HOLD; not target correction',
        control_mode='DIAGNOSTIC_RESPONSE',control_owner='DIAGNOSTIC_RESPONSE',
        target_feedforward_active=False,target_feedforward_output=0.,
        target_feedforward_reason='diagnostic step; no claim of target improvement',
        p_term=0.,i_term=0.,pid_output=0.,requested_output=0.,realized_output=0.)


def trial_upper_rates(max_moves=2):
    if type(max_moves) is not int or not 1<=max_moves<=6:
        raise ValueError('one to six bounded transactions required')
    # Each readback may deviate by at most .5 from the requested step.
    return (50.+1.5*max_moves+.5,min(25.,20.+1.5*max_moves)+.5)


def valid_trial_duration(mode, seconds):
    # Long response waits make a learned correction after two identification
    # steps impossible in the old seven-minute block. This opt-in mode can
    # request more time, still subject to the unchanged five-minute baseline
    # timeout and the full cumulative fluid admission/runtime guards.
    return math.isfinite(seconds) and 120.<=seconds<=(1200. if mode=='measured-search' else 420.)


def usable_volume_limits(used, usable, max_block_seconds, max_moves=2):
    """Keep the legacy syringe cap and an independent confirmed-remaining cap.

    The entire final observation is already inside the block deadline. Reserve
    another 30 seconds for starting/stopping and 10uL for each channel; live
    accounting stops at the latter reserve even if a command overruns its time.
    """
    if usable == (None,None):
        return [900.,900.]
    if any(v is None or not math.isfinite(v) or v <= 0 for v in usable):
        raise ValueError('both finite positive usable-volume bounds required')
    if any(v < rate*(max_block_seconds+30.)/60.+10. for v,rate in zip(usable,trial_upper_rates(max_moves))):
        raise ValueError('confirmed remaining volume cannot cover bounded trial and stop reserve')
    return [min(900.,u+v-10.) for u,v in zip(used,usable)]


class LiveTrialRecorder(ResponseRecorder):
    observer=None
    def full_rate(self,name,elapsed):return name=='storage_pilot'
    def submit(self,frame):
        super().submit(frame)
        if self.observer is not None:self.observer.submit(frame)
    def check(self):
        super().check()
        if self.observer is not None:self.observer.check()
    def summary(self):
        result=super().summary()
        if self.observer is not None:result['online']=self.observer.summary()
        return result
    def close(self):
        try:
            if self.observer is not None:self.observer.close()
        finally:super().close()


class HistoricalTrialSession(ResponseSession):
    def __init__(self,*,detector_config,adapter,source_model,args,**kwargs):
        super().__init__(**kwargs)
        self.detector_config=detector_config;self.adapter=adapter;self.source_model=source_model;self.args=args
        self._delivery_ul=[args.used_oil,args.used_water];self._delivery_limit_ul=900.
        self._remaining_volume_caps=usable_volume_limits(self._delivery_ul,
            (getattr(args,'usable_oil',None),getattr(args,'usable_water',None)),args.max_block_seconds,
            getattr(args,'max_search_moves',2))
        self.controller=None;self.transactions=0;self.online_started=None

    def _write_pump_parameters(self):
        walls=self._register_geometry();reference=cv2.imread(str(self.output_dir/'pre_start.png'),0)
        registration=json.loads((self.output_dir/'registered_geometry.json').read_text())
        patch=list(registration['reference_patch_px']);patch[0]+=registration['dx'];patch[1]+=registration['dy']
        span=wall_separation_px(reference.shape[1],reference.shape[0],walls)
        self.sink.observer=OnlineDropletObserver(directory=self.output_dir/'online',detector_config=self.detector_config,walls=walls,
            scale=self.args.width_um/span,reference=reference,reference_patch=patch)
        self.sink.observer.start();self.online_started=self._clock()
        AFirstThreeSession._write_pump_parameters(self)

    def _wait_live(self,duration):
        deadline=self._clock()+duration
        while self._clock()<deadline:
            self._wait_segment(min(1.,deadline-self._clock()))
            if any(u >= cap for u,cap in zip(self._delivery_ul,self._remaining_volume_caps)):
                raise CaptureLifecycleError('Confirmed remaining-volume bound reached; stop reserve retained')
            current=self.sink.observer.snapshot()
            if current is None:
                if self._clock()-self.online_started>3:raise CaptureLifecycleError('Online recognizer produced no result')
            elif self._clock()-current['capture_monotonic']>2:
                raise CaptureLifecycleError('Online measurement stale')
            elif not current['geometry_valid']:
                raise CaptureLifecycleError('Online geometry guard rejected current frame')

    def _verify_running(self):
        sent=self._clock();result=self.pump.read_rse()
        running,reason=self.pump.are_required_channels_running([1,2],run_state=result.parsed_reply) if result.ok else (False,'read failed')
        self._record_command('online-run-state',{'channels':[1,2]},sent_monotonic=sent,readback_monotonic=self._clock(),ok=running,detail=reason)
        if not running:raise CaptureLifecycleError('Pump run state no longer verified')

    def _observe_final(self, current, limit):
        """Use new source windows to assess the settled endpoint, even after HOLD."""
        start = self._clock()
        deadline = min(limit, start + 90.)
        self._switch_phase('final_steady_observation', *current, max(0., deadline-start))
        self.sink.observer.set_workpoint(*current, start)
        final = None
        last_probe = start
        while self._clock() < deadline:
            self._wait_live(min(1., deadline-self._clock()))
            if self._clock()-last_probe >= 10.:
                self._verify_running()
                last_probe = self._clock()
            candidate = qualify(self.sink.observer.periods(), 6)
            if candidate and candidate['periods'][0]['source_start'] >= start:
                final = candidate
                break
        self._record_final_observation(final, current, start)
        return final

    def _record_final_observation(self, final, current, start):
        self._write_json('final_steady_observation.json', dict(
            started_monotonic=start, ended_monotonic=self._clock(),
            qualified=final is not None, observation=final,
            target_um=self.args.target_um, q1=current[0], q2=current[1],
            conditional_center_in_target_band=bool(final and abs(final['metrics']['mean_um']-self.args.target_um)<=1.),
            physical_target_success=False, formal_mpc_qualified=False))

    def _assimilate_response(self, settled, evidence, not_before):
        if evidence.get('transaction_committed') is not True:
            raise ValueError('verified transaction required before response assimilation')
        if (not isinstance(self.controller, HistoricalPredictionFeedbackController)
                or 'settled_response' in evidence):
            return
        before = evidence['source_window']
        p = before['periods'][0]
        evidence['settled_response'] = self.controller.observe_settled_response(
            before, settled, (p['q1'], p['q2']), evidence['verified_flows_ul_min'],
            transaction_started=evidence['transaction_started_monotonic'],
            transaction_completed=evidence['transaction_completed_monotonic'],
            not_before=not_before)
        self._write_json('controller_evidence.json', self.controller.evidence)

    def _switch_phase(self,label,q1,q2,duration,**metadata):
        active=getattr(self,'active_segment',None)
        if active is not None:self._end_segment(active)
        row=dict(index=len(self.segment_records)+1,label=label,q1_ul_min=q1,q2_ul_min=q2,
            same_value_write=False,observation_started_monotonic=self._clock(),planned_duration_s=duration,
            observation_finished_monotonic=None,**metadata)
        self.segment_records.append(row);self.active_segment=row
        self._record(f"segment_{row['index']}_{label}_started")
        return row

    def _apply_mpc_transaction(self,candidate,proposed,current,evidence):
        flow=self.plan['flow_plan']
        def allowed(point):
            return all(math.isfinite(q) and lo<=q<=hi for q,(lo,hi) in zip(point,
                [flow['q1_allowed_range_ul_min'],flow['q2_allowed_range_ul_min']])) and point[0]>=2*point[1] and self.adapter.supports(point)
        if (any(abs(a-b)>1.+1e-7 for a,b in zip(proposed,current)) or not allowed(proposed)
                or proposed[0]>100 or proposed[1]>25):
            raise CaptureLifecycleError('Experimental proposal outside restricted domain')
        if (self.output_dir/'STOP').exists():raise CaptureLifecycleError('STOP before transaction')
        self._update_delivery()
        upper=tuple(max(a,b) for a,b in zip(current,proposed))
        self._switch_phase('mpc_transaction',*upper,0.,rate_kind='transaction_budget_upper_not_physical_flow')
        self._upper_rates=tuple(q+.5 for q in upper)
        sent=self._clock();applied=self.pump.update_flow_while_running(*proposed);completed=self._clock()
        self._record_command('historical-mpc-transaction',{'q1':proposed[0],'q2':proposed[1]},sent_monotonic=sent,readback_monotonic=completed,ok=applied.ok,detail=applied.reason)
        # Charge the full transaction at the old/new upper rates before lowering them.
        self._update_delivery()
        if not applied.ok:raise CaptureLifecycleError('Experimental MPC transaction failed')
        actual=tuple(self.pump.flow_from_channel_params_strict(p) for p in [applied.verified_q1,applied.verified_q2])
        if (any(q is None for q in actual) or not allowed(actual)
                or any(abs(q-request)>.5 for q,request in zip(actual,proposed))):
            raise CaptureLifecycleError('Verified flow missing or outside experimental domain')
        if (self.output_dir/'STOP').exists() or self._reader_stop.is_set():
            raise CaptureLifecycleError('MPC proposal superseded before state commit')
        self.controller=candidate;self.transactions+=1
        evidence.update(transaction_committed=True,transaction_started_monotonic=sent,
            transaction_completed_monotonic=completed,verified_flows_ul_min=actual)
        self._upper_rates=tuple(q+.5 for q in actual)
        return actual,completed

    def _run_segments(self):
        start=self._clock();limit=start+self.args.max_block_seconds
        row=self._switch_phase('live_baseline',50.,20.,300.)
        self.sink.observer.set_workpoint(50.,20.,start+60.)
        baseline=None;last_probe=start
        while self._clock()<min(start+300.,limit):
            self._wait_live(1.)
            if self._clock()-last_probe>=10.:self._verify_running();last_probe=self._clock()
            baseline=qualify(self.sink.observer.periods())
            if baseline:break
        self._end_segment(row);self.active_segment=None
        if baseline is None:
            self._write_json('trial_result.json',dict(status='baseline_timeout',formal_mpc_qualified=False,mpc_solved=False,transactions=0))
            self.run_finished=True;return
        self._write_json('live_baseline.json',baseline)
        rows=baseline['periods'];scale=self.sink.observer.scale
        anchor=MeasurementAnchor(50.,20.,baseline['mean_length_px'],scale,self.args.width_um,self.args.depth_um,self.adapter.domain,
            'same-session online six complete10s windows; candidate statistics, not independent droplets')
        cfg=PIDConfig(q1_max=100.,q2_min=19.,q2_max=25.,total_flow_max=125.,max_flow_change_per_cycle=1.)
        self.controller=make_controller(self.args.controller,cfg,self.adapter,anchor,10.,experiment_id=self.output_dir.name,
            model_source=self.source_model,experimental_authorized=self.args.experimental_authorized)
        self._write_json('controller_evidence.json',self.controller.evidence)
        self._switch_phase('mpc_evaluate',50.,20.,max(0.,limit-self._clock()))
        current=(50.,20.);waiting_until=rows[0]['window_start'];evaluated=None;last_probe=self._clock();solves=[];hold_evaluations=0
        response_final=None;pending_response=None
        # Historical timing is an experimental conservative prior, not a measured response.
        wait=max(10.,self.adapter.delay+3*self.adapter.tau)
        self._write_json('response_wait_policy.json',{'seconds':wait,'source':'historical_prior_delay_plus3tau',
            'measured_device_delay':False,'post_restart_complete_periods_required':6,
            'restart_effect':'operator reports transient pressure release and enlarged droplets',
            'feedback_requires':'full fresh periods after wait, combined CV and centre trend both pass'})
        while self._clock()<limit:
            self._wait_live(1.)
            if self._clock()-last_probe>=10.:self._verify_running();last_probe=self._clock()
            periods=self.sink.observer.periods()
            if not periods:continue
            p=periods[-1]
            if p['source_start']<waiting_until or (p['epoch'],p['index'])==evaluated or not p['complete']:continue
            evaluated=(p['epoch'],p['index'])
            settled=settled_response(periods, waiting_until)
            if settled is None:continue
            if pending_response is not None:
                self._assimilate_response(settled, pending_response, waiting_until)
                pending_response=None
                self._write_json('mpc_solves.json', {'solves':solves})
            if self.transactions and self.args.single_response:
                # These are already six new, post-restart-wait windows; do not
                # discard them and demand a duplicate minute for the endpoint.
                response_final=settled
                self._record_final_observation(settled,current,settled['periods'][0]['window_start'])
                break
            latest=self.sink.observer.snapshot()
            item=settled_control_input(self.args.target_um,current,settled,latest['processed_frame_id'])
            candidate,command=self.controller.propose_input(item)
            controller_command=command
            command=diagnostic_probe_on_hold(self.controller,item,command,
                enabled=getattr(self.args,'probe_on_hold',False),transactions=self.transactions)
            evidence=dict(source_period=p,source_window=settled,command=asdict(command),
                original_controller_command=asdict(controller_command),
                action_kind=('diagnostic_excitation' if command.control_mode in ('DIAGNOSTIC_RESPONSE','MEASURED_EXPLORATION')
                             else 'hold' if max(abs(command.q1-current[0]),abs(command.q2-current[1]))<1e-6
                             else 'target_control'),
                controller=self.controller.evidence,
                proposed_controller=candidate.evidence,transaction_committed=False,formal_mpc_qualified=False)
            solves.append(evidence);self._write_json('mpc_solves.json',{'solves':solves})
            if command.freeze_feedback or command.suggested_stop:
                raise CaptureLifecycleError('Experimental MPC froze: '+command.reason)
            proposed=(command.q1,command.q2)
            if max(abs(a-b) for a,b in zip(proposed,current))<1e-6:
                evidence['result']='solver_hold_no_forced_flow_change'
                self._write_json('mpc_solves.json',{'solves':solves})
                hold_evaluations+=1
                if hold_evaluations>=2:
                    if self.args.single_response:
                        # The hold phase already collected six entirely new
                        # periods, distinct from the initial baseline.
                        response_final=settled
                        self._record_final_observation(settled,current,settled['periods'][0]['window_start'])
                    break
                self._switch_phase('mpc_hold_evaluation',*current,60.)
                waiting_until=self._clock();self.sink.observer.set_workpoint(*current,waiting_until)
                continue
            if self.transactions>=getattr(self.args,'max_search_moves',2):break
            if not response_observation_fits(self._clock(), limit, wait, self.args.single_response):
                evidence['result']='transaction_withheld_insufficient_post_restart_observation_time'
                self._write_json('mpc_solves.json',{'solves':solves})
                break
            current,completed=self._apply_mpc_transaction(candidate,proposed,current,evidence)
            pending_response=evidence
            self._write_json('mpc_solves.json',{'solves':solves})
            self._switch_phase('mpc_response_wait',*current,wait,transaction_completed_monotonic=completed)
            waiting_until=completed+wait;self.sink.observer.set_workpoint(*current,waiting_until)
        final = response_final if response_final is not None else self._observe_final(current, limit)
        if (final is not None and pending_response is not None
                and final['periods'][0]['window_start'] >= waiting_until):
            self._assimilate_response(final, pending_response, waiting_until)
            self._write_json('mpc_solves.json', {'solves':solves})
        if self.active_segment is not None:self._end_segment(self.active_segment);self.active_segment=None
        self._write_json('trial_result.json',dict(status='experimental_trial_finished',mpc_solved=bool(solves) and self.args.controller=='mpc',
            controller_mode=self.args.controller,controller_solved=bool(solves),transactions=self.transactions,
            diagnostic_transactions=sum(s.get('action_kind')=='diagnostic_excitation' and s['transaction_committed'] for s in solves),
            formal_mpc_qualified=False,physical_target_success=False,target_um=self.args.target_um,
            final_steady_qualified=final is not None, final_metrics=final['metrics'] if final else None))
        self.run_finished=True


def build_plan(args,settings,roi,factor,port):
    # Reuse the existing complete lifecycle plan structure, replacing every experiment identity/flow field.
    prior=Path('E:/MCS_QT_Data/experiments/live_validation_20261109_round1/baseline_50_20_run01/session_plan.json')
    plan=json.loads(prior.read_text(encoding='utf-8'));review=json.loads(args.walls.read_text(encoding='utf-8-sig'))
    plan.update(session_id=args.output.name,reference_walls=roi['wall_lines'],geometry_reference_image=str(args.walls.parent/review['source_image']),
        onsite_ready_record='User explicitly authorized restricted historical MPC experimental trial20261109; prior consumed volumes carried forward',
        formal_round=False,experimental_historical_mpc=True,target_um=args.target_um,geometry_guard={'reference_patch_px':[300,310,100,100]})
    plan['apparatus'].update(pump_port=port,scale_um_per_px=factor,scale_evidence='same-view user-confirmed50um walls; conditional physical size, uncertainty not certified')
    plan['flow_plan'].update(campaign_profile='historical_mpc_commissioning_20261109',baseline_q1_ul_min=50.,baseline_q2_ul_min=20.,
        q1_allowed_range_ul_min=[49.5,100.],q2_allowed_range_ul_min=[19.,25.],max_step_ul_min=1.,steps=[],max_cumulative_delivery_each_ul=900.,
        previous_delivery_upper_ul=[args.used_oil,args.used_water])
    plan['capture_plan']['output_directory']=str(args.output)
    plan['termination']['max_session_s']=args.max_block_seconds
    plan['historical_model_sha256']=hashlib.sha256(args.historical_model.read_bytes()).hexdigest()
    plan['detector_profile_sha256']=hashlib.sha256(args.profile.read_bytes()).hexdigest()
    plan['experimental_controller_mode']=args.controller
    plan['measurement_definition']={'width_um':args.width_um,'depth_um':args.depth_um,
        'scale_um_per_px':factor,'measurement_domain':'current50x50_live_conditional_transfer'}
    plan['single_response_test']=args.single_response
    plan['diagnostic_probe_on_hold']=getattr(args,'probe_on_hold',False)
    plan['maximum_flow_transactions']=getattr(args,'max_search_moves',2)
    plan['flow_plan']['usable_confirmed_ul']={'oil':getattr(args,'usable_oil',None),'water':getattr(args,'usable_water',None)}
    return plan


def trial_exit_code(report):
    return 0 if (report.get('stop') or {}).get('verified') else 4


def main():
    p=base_parser();p.description=__doc__
    p.add_argument('--historical-model',type=Path,required=True)
    p.add_argument('--experimental-authorized',action='store_true')
    p.add_argument('--used-oil',type=float,required=True);p.add_argument('--used-water',type=float,required=True)
    p.add_argument('--usable-oil',type=float);p.add_argument('--usable-water',type=float)
    p.add_argument('--max-block-seconds',type=float,default=420.)
    p.add_argument('--controller',choices=['mpc','prediction-feedback','measured-search'],default='mpc')
    p.add_argument('--max-search-moves',type=int,choices=range(1,7),default=2)
    p.add_argument('--single-response',action='store_true',help='Stop after one verified change and six fresh settled response periods')
    p.add_argument('--probe-on-hold',action='store_true',help='Explicit diagnostic oil+1 step on first out-of-band HOLD; not target control')
    args=p.parse_args()
    if args.live and args.check:p.error('--live and --check are mutually exclusive')
    if args.camera_only:p.error('Use run_live_mpc_validation.py for camera-only checks')
    if args.controller!='measured-search' and args.max_search_moves!=2:
        p.error('custom transaction count requires measured-search')
    if args.controller=='measured-search' and args.probe_on_hold:
        p.error('measured-search already labels its own identification moves')
    if not args.experimental_authorized:p.error('explicit experimental authorization required')
    if (not all(math.isfinite(v) and 0<=v<900 for v in [args.used_oil,args.used_water])
            or not valid_trial_duration(args.controller,args.max_block_seconds)):
        p.error('Invalid bounded duration or carried-forward volume')
    if any(used+rate*(args.max_block_seconds+90)/60+10>900 for used,rate in zip([args.used_oil,args.used_water],trial_upper_rates(args.max_search_moves))):
        p.error('Carried-forward delivery leaves insufficient two-step trial reserve')
    try:
        usable_volume_limits((args.used_oil,args.used_water),(args.usable_oil,args.usable_water),args.max_block_seconds,args.max_search_moves)
    except ValueError as exc:
        p.error(str(exc))
    settings,roi,detector,channel,payload,factor=load_inputs(args)
    if not roi['scale_validated']:raise ValueError('Reviewed scale proof required before historical trial')
    model=json.loads(args.historical_model.read_text(encoding='utf-8'))
    adapter=HistoricalResponseAdapter(model['model'],model['support_points'],'current50x50_live_conditional_transfer')
    if not adapter.supports([50.,20.]):raise ValueError('Historical support does not cover50/20')
    plan=build_plan(args,settings,roi,factor,'AUTO_DISCOVERY')
    gaps=validate_session_plan(plan)
    print(json.dumps({'preflight_gaps':gaps,'hardware_requested':args.live,'formal_mpc_qualified':False,'historical_timing_prior_only':True}),flush=True)
    if gaps or not args.live:return 2 if gaps else 0
    if args.output.exists():raise ValueError('Refuse output overwrite')
    if shutil.disk_usage(args.output.parent).free<10_000_000_000:raise ValueError('Less than10GB free archive space')
    port=discover_ts_pump(preferred_port=settings.get('pump_port','')).port;plan['apparatus']['pump_port']=port
    args.output.mkdir();(args.output/'session_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
    serial=SerialConfig(port=port);pump=PumpHardwareService(serial,logger=lambda m:print(m,flush=True));camera=HikrobotCameraAdapter(logger=lambda m:print(m,flush=True))
    sink=LiveTrialRecorder(directory=args.output,interval_s=1.,walls=[])
    session=HistoricalTrialSession(detector_config=detector,adapter=adapter,source_model=str(args.historical_model),args=args,
        plan=plan,pump=pump,camera=camera,locks=[DeviceLock(normalize_port_key(port)),DeviceLock(camera_lock_key(settings['video_source']))],
        sink=sink,output_dir=args.output,log=lambda m:print(m,flush=True),provenance={'directory':args.output/'provenance',
        'effective':live_effective_config(plan=plan,detector_config=detector,strict_localization=declared(False,reason='user-reviewed same-view walls plus active per-frame static guard; experimental only'),wall_source='reused_proposal')})
    report=session.run();print(json.dumps(report,ensure_ascii=False),flush=True)
    return trial_exit_code(report)

if __name__=='__main__':raise SystemExit(main())
