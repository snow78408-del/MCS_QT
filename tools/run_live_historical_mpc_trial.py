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
from backend.pid_control.wide_range import WideRangeController
from backend.pid_control.predictive_feedback import PredictiveFeedbackController,ResidualFeedbackSettings
from backend.pid_control.residual_learning import LearnedResidual
from backend.pid_control.workpoint import assess_static_authority
from backend.pid_control.settled_response import EXPERIMENTAL_STEADY_CV_MAX_PERCENT, _window
from backend.pid_control.response_path import ObservedResponsePath
from backend.optimization.wide_range import FlowDomain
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


def qualify(periods,count=6,*,require_steady_cv=True):
    group=periods[-count:]
    if len(group)!=count or any(not p['complete'] or p['mean_um'] is None or p['invalid_fraction']>.1 for p in group):return None
    if any(b['index']!=a['index']+1 or b['epoch']!=a['epoch'] for a,b in zip(group,group[1:])):return None
    obs=[OptimizationObservation(0,p['q1'],p['q2'],p['mean_um'],None,p['cv_percent'],p['valid_frames']) for p in group]
    metrics=steady_window_metrics(obs)
    if metrics.combined_cv_percent is None or (require_steady_cv and metrics.combined_cv_percent>EXPERIMENTAL_STEADY_CV_MAX_PERCENT) or metrics.trend_excursion_um>max(1.,2*metrics.residual_noise_um):return None
    return dict(periods=group,metrics=asdict(metrics),mean_length_px=float(np.mean([p['mean_length_px'] for p in group])),independent_droplet_count=None,formal_mpc_qualified=False,steady_cv_max_percent=EXPERIMENTAL_STEADY_CV_MAX_PERCENT)


def feedback_baseline(periods):
    result=qualify(periods,require_steady_cv=False)
    if result is not None:
        result.update(baseline_feedback_only=True,steady_cv_requirement_met=
            result['metrics']['combined_cv_percent']<=EXPERIMENTAL_STEADY_CV_MAX_PERCENT)
    return result


def make_controller(mode, *args, **kwargs):
    controller_type = (PredictiveFeedbackController if mode == 'predictive-feedback'
                       else WideRangeController if mode in ('wide-range','workpoint-mpc')
                       else MeasuredResponseSearchController if mode == 'measured-search'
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


def trial_upper_rates(max_moves=2, domain=None):
    if type(max_moves) is not int or not 1<=max_moves<=(127 if domain is not None else 6):
        raise ValueError('valid bounded transaction count required')
    # Each readback may deviate by at most .5 from the requested step.
    if domain is not None:
        excursion=(domain.max_step+.5)*max_moves
        return (min(domain.q1_max,50.+excursion)+.5,min(domain.q2_max,20.+excursion)+.5)
    return (50.+1.5*max_moves+.5,min(25.,20.+1.5*max_moves)+.5)


def trial_delivery_reserve(seconds, max_moves=2, domain=None):
    """Upper delivery including stop reserve; None removes an arbitrary count cap.

    New modes can first act after the 60s startup exclusion and six10s baseline
    periods. Each further action needs a new complete10s period, even assuming
    zero transaction/exclusion duration. Integrating that fastest possible
    rising-rate trajectory avoids charging the final maximum rate throughout.
    """
    if not math.isfinite(seconds) or seconds<=0:raise ValueError('positive duration required')
    if max_moves is not None:
        return tuple(rate*(seconds+30.)/60.+10. for rate in trial_upper_rates(max_moves,domain))
    if domain is None:raise ValueError('uncapped experimental control requires a declared domain')
    delivered=np.zeros(2);flow=np.array([50.,20.])+.5
    times=[0.]+[float(t) for t in np.arange(120.,max(120.,seconds-60.)+1e-8,10.) if t<seconds]+[float(seconds)]
    for i,(before,after) in enumerate(zip(times,times[1:])):
        if i:flow=np.minimum(domain.upper+.5,flow+domain.max_step+.5)
        delivered+=flow*(after-before)/60.
    return tuple(delivered+flow*30./60.+10.)


def valid_trial_duration(mode, seconds):
    # Long response waits make a learned correction after two identification
    # steps impossible in the old seven-minute block. This opt-in mode can
    # request more time, still subject to the unchanged five-minute baseline
    # timeout and the full cumulative fluid admission/runtime guards.
    return math.isfinite(seconds) and 120.<=seconds<=(1200. if mode in ('measured-search','wide-range','predictive-feedback','workpoint-mpc') else 420.)


def usable_volume_limits(used, usable, max_block_seconds, max_moves=2, domain=None):
    """Keep the legacy syringe cap and an independent confirmed-remaining cap.

    The entire final observation is already inside the block deadline. Reserve
    another 30 seconds for starting/stopping and 10uL for each channel; live
    accounting stops at the latter reserve even if a command overruns its time.
    """
    if usable == (None,None):
        return [900.,900.]
    if any(v is None or not math.isfinite(v) or v <= 0 for v in usable):
        raise ValueError('both finite positive usable-volume bounds required')
    if any(v < required for v,required in zip(usable,trial_delivery_reserve(max_block_seconds,max_moves,domain))):
        raise ValueError('confirmed remaining volume cannot cover bounded trial and stop reserve')
    return [min(900.,u+v-10.) for u,v in zip(used,usable)]


def experimental_domain(args):
    if args.controller not in ('wide-range','predictive-feedback','workpoint-mpc'):return None
    domain=FlowDomain(args.q1_min,args.q1_max,args.q2_min,args.q2_max,args.total_flow_max,args.max_flow_step)
    if not domain.contains((50.,20.)):
        raise ValueError('declared domain must contain initial50/20 workpoint')
    return domain


def plan_experimental_domain(plan, mode):
    if mode not in ('wide-range','predictive-feedback','workpoint-mpc'):return None
    flow=plan['flow_plan'];domain=FlowDomain(**flow['experimental_domain'])
    if (flow.get('historical_hull_limits_exploration') is not False
            or flow['q1_allowed_range_ul_min']!=[domain.q1_min,domain.q1_max]
            or flow['q2_allowed_range_ul_min']!=[domain.q2_min,domain.q2_max]
            or flow['max_step_ul_min']!=domain.max_step
            or flow['total_flow_max_ul_min']!=domain.total_max):
        raise ValueError('experimental domain does not match archived execution plan')
    return domain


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
            getattr(args,'max_search_moves',2),experimental_domain(args))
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
        if (not callable(getattr(self.controller,'observe_settled_response',None))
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
        domain=plan_experimental_domain(self.plan,getattr(getattr(self,'args',None),'controller','mpc'))
        def allowed(point):
            if domain is not None:return domain.contains(point)
            return all(math.isfinite(q) and lo<=q<=hi for q,(lo,hi) in zip(point,
                [flow['q1_allowed_range_ul_min'],flow['q2_allowed_range_ul_min']])) and point[0]>=2*point[1] and self.adapter.supports(point)
        step=domain.max_step if domain is not None else 1.
        if (any(abs(a-b)>step+1e-7 for a,b in zip(proposed,current)) or not allowed(proposed)
                or (domain is None and (proposed[0]>100 or proposed[1]>25))):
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
        if callable(getattr(candidate,'commit_applied',None)):
            candidate.commit_applied(f'transaction-{self.transactions+1}',completed,actual)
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
            baseline=(feedback_baseline if getattr(self.args,'mean_baseline',False) else qualify)(self.sink.observer.periods())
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
        domain=plan_experimental_domain(self.plan,self.args.controller)
        if domain is not None:
            cfg=PIDConfig(q1_min=domain.q1_min,q1_max=domain.q1_max,q2_min=domain.q2_min,q2_max=domain.q2_max,
                total_flow_max=domain.total_max,max_flow_change_per_cycle=domain.max_step)
        self.controller=make_controller(self.args.controller,cfg,self.adapter,anchor,10.,experiment_id=self.output_dir.name,
            model_source=self.source_model,experimental_authorized=self.args.experimental_authorized,
            **({'learned_residual':LearnedResidual.from_dict(json.loads(self.args.residual_model.read_text(encoding='utf-8')))}
               if self.args.controller=='predictive-feedback' and getattr(self.args,'residual_model',None) else {}),
            **({'tracking_settings':self.args.control_settings}
               if self.args.controller=='predictive-feedback' and getattr(self.args,'control_settings',None) else {}),
            **({'actuation_profiles':[self.pump.last_channel_params[i] for i in (1,2)]}
               if self.args.controller=='predictive-feedback' and all(i in getattr(self.pump,'last_channel_params',{}) for i in (1,2)) else {}),
            **({'global_workpoint_search':self.args.global_workpoint_search}
               if self.args.controller=='predictive-feedback' and getattr(self.args,'global_workpoint_search',False) else {}),
            **({'use_mean_baseline':True} if getattr(self.args,'mean_baseline',False) else {}),
            **({'model_feedback':True} if self.args.controller=='predictive-feedback'
               and getattr(self.args,'model_feedback',False) else {}),
            **({'response_path':self.args.response_path_model}
               if getattr(self.args,'response_path_model',None) is not None else {}))
        if isinstance(self.controller,PredictiveFeedbackController):
            self.controller.initialize_baseline(baseline,(50.,20.))
            self._write_json('controller_evidence.json',self.controller.evidence)
            self._run_predictive_tracking(limit)
            return
        if callable(getattr(self.controller,'observe_control_window',None)):
            self.controller.observe_control_window(baseline,(50.,20.))
        if self.args.controller=='workpoint-mpc':
            audit=PredictiveFeedbackController(cfg,self.adapter,anchor,10.,experiment_id=self.output_dir.name,
                model_source=self.source_model,experimental_authorized=self.args.experimental_authorized)
            self._write_json('static_authority_audit.json',dict(
                full_domain=assess_static_authority(audit,self.args.target_um,(50.,20.)),
                transaction_budget=assess_static_authority(audit,self.args.target_um,(50.,20.),
                    maximum_moves=self.args.max_search_moves),
                action_policy='search_actual_settled_windows_not_historical_gradient'))
            if self._handoff_workpoint(baseline,(50.,20.),limit,[]):return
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
            if self.args.controller=='workpoint-mpc' and self._handoff_workpoint(settled,current,limit,solves):
                return
            if self.transactions and self.args.single_response:
                # These are already six new, post-restart-wait windows; do not
                # discard them and demand a duplicate minute for the endpoint.
                response_final=settled
                self._record_final_observation(settled,current,settled['periods'][0]['window_start'])
                break
            latest=self.sink.observer.snapshot()
            if callable(getattr(self.controller,'observe_control_window',None)):
                self.controller.observe_control_window(settled,current)
            item=settled_control_input(self.args.target_um,current,settled,latest['processed_frame_id'])
            candidate,command=self.controller.propose_input(item)
            controller_command=command
            command=diagnostic_probe_on_hold(self.controller,item,command,
                enabled=getattr(self.args,'probe_on_hold',False),transactions=self.transactions)
            evidence=dict(source_period=p,source_window=settled,command=asdict(command),
                original_controller_command=asdict(controller_command),
                action_kind=('diagnostic_excitation' if command.control_mode in ('DIAGNOSTIC_RESPONSE','MEASURED_EXPLORATION','WIDE_EXPLORATION')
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
            maximum_search=getattr(self.args,'max_search_moves',2)
            if self.args.controller=='workpoint-mpc' and maximum_search is not None:maximum_search-=1
            if maximum_search is not None and self.transactions>=maximum_search:
                evidence['result']='search_budget_exhausted_tracking_transaction_reserved'
                self._write_json('mpc_solves.json', {'solves':solves})
                break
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
        if self.args.controller=='workpoint-mpc':
            self._write_json('workpoint_handoff.json',dict(handoff_completed=False,
                reason='no qualified target workpoint found within declared time and transaction budget',
                transactions=self.transactions,tracking_transactions=0,physical_target_success=False))
        self.run_finished=True

    def _handoff_workpoint(self,settled,current,limit,search_solves):
        """Transfer only a new measured target workpoint, without another write."""
        if (self.output_dir/'STOP').exists() or self._reader_stop.is_set():
            raise CaptureLifecycleError('workpoint handoff superseded before state commit')
        values,_=_window(settled,current)
        if (not math.isclose(float(values.mean()),settled['metrics']['mean_um'],abs_tol=1e-7)
                or settled['periods'][-1]['source_end']>self._clock()
                or not np.allclose(current,(self.controller.anchor.q1,self.controller.anchor.q2),rtol=0.,atol=1e-6)):
            raise ValueError('handoff source or verified workpoint mismatch')
        if abs(float(values.mean())-self.args.target_um)>self.controller.config.diameter_deadband:
            return False
        anchor=MeasurementAnchor(*current,settled['mean_length_px'],self.sink.observer.scale,
            self.args.width_um,self.args.depth_um,self.adapter.domain,
            'same-session measured target workpoint; six complete source periods')
        learned=(LearnedResidual.from_dict(json.loads(self.args.residual_model.read_text(encoding='utf-8')))
                 if getattr(self.args,'residual_model',None) else None)
        tracking=PredictiveFeedbackController(self.controller.config,self.adapter,anchor,10.,
            experiment_id=self.output_dir.name,model_source=self.source_model,
            experimental_authorized=self.args.experimental_authorized,learned_residual=learned,
            feedback_settings=getattr(self.args,'control_settings',None),
            actuation_profiles=([self.pump.last_channel_params[i] for i in (1,2)]
                if all(i in getattr(self.pump,'last_channel_params',{}) for i in (1,2)) else None),
            global_workpoint_search=getattr(self.args,'global_workpoint_search',False),
            model_feedback=getattr(self.args,'model_feedback',False))
        tracking.initialize_baseline(settled,current)
        self._write_json('workpoint_search_solves.json',{'solves':search_solves})
        self._write_json('workpoint_handoff.json',dict(handoff_completed=True,
            workpoint_flows_ul_min=current,source_window=settled,search_transactions=self.transactions,
            maximum_total_transactions=self.args.max_search_moves,pump_write_during_handoff=False,
            nominal_local_gains_identified=False,formal_mpc_qualified=False))
        self.controller=tracking
        self.sink.observer.set_workpoint(*current,self._clock())
        self._run_predictive_tracking(limit,current)
        return True

    def _run_predictive_tracking(self,limit,current=(50.,20.)):
        """Use complete online periods while the delayed plant is responding.

        Baseline and final steady verification remain separate. During tracking
        a wide diameter distribution does not disable valid mean feedback.
        """
        solves=[];evaluated=None;failures=0;last_probe=self._clock()
        self._switch_phase('predictive_tracking',*current,max(0.,limit-self._clock()))
        guard=self.controller.settings.restart_exclusion_s
        self._write_json('response_wait_policy.json',dict(
            seconds=guard,source='restart_sample_exclusion_policy_not_identified_delay',
            measured_device_delay=False,tracking_period_s=10.,
            response_model_tau_prior_s=self.adapter.tau,response_model_delay_prior_s=self.adapter.delay,
            fixed_90_second_command_wait=False,final_steady_periods_required=6))
        while self._clock()<limit-60.:
            self._wait_live(1.)
            if self._clock()-last_probe>=10.:self._verify_running();last_probe=self._clock()
            periods=self.sink.observer.periods()
            if not periods:continue
            p=periods[-1];identity=(p['epoch'],p['index'])
            if identity==evaluated:continue
            evaluated=identity
            if (not p['complete'] or p['mean_um'] is None or p['invalid_fraction']>.1
                    or not np.allclose((p['q1'],p['q2']),current,rtol=0.,atol=1e-6)):
                continue
            latest=self.sink.observer.snapshot()
            item=PIDInput(self.args.target_um,p['mean_um'],*current,10.,latest['processed_frame_id'],True,True,
                droplet_count=p['valid_frames'],measurement_noise_est=p['cv_percent'])
            candidate,command=self.controller.propose_at(item,window_start=p['window_start'],
                window_end=p['window_end'],decision_at=self._clock())
            row=dict(source_period=p,source_window=None,feedback_window=p,
                measurement_scope='complete_online_period_not_steady_endpoint',
                command=asdict(command),controller=self.controller.evidence,proposed_controller=candidate.evidence,
                action_kind='predictive_control',transaction_committed=False,formal_mpc_qualified=False)
            solves.append(row)
            if command.freeze_feedback or command.suggested_stop:
                row['result']='current_flow_held_feedback_unavailable';failures+=1
                self._write_json('mpc_solves.json',{'solves':solves})
                if failures>=3:break
                continue
            failures=0;proposed=(command.q1,command.q2)
            guard=candidate.settings.restart_exclusion_s
            if max(abs(a-b) for a,b in zip(current,proposed))<1e-6:
                if (self.output_dir/'STOP').exists() or self._reader_stop.is_set():
                    raise CaptureLifecycleError('predictive hold superseded before feedback state commit')
                self.controller=candidate
                row['result']='prediction_feedback_updated_without_flow_change'
            elif ((self.args.max_search_moves is not None and self.transactions>=self.args.max_search_moves)
                    or limit-self._clock()<30.+guard+10.+60.):
                row['result']='transaction_withheld_for_final_observation_or_budget'
                self._write_json('mpc_solves.json',{'solves':solves})
                break
            else:
                current,completed=self._apply_mpc_transaction(candidate,proposed,current,row)
                self._switch_phase('predictive_response_tracking',*current,max(0.,limit-completed))
                self.sink.observer.set_workpoint(*current,completed+guard)
            self._write_json('mpc_solves.json',{'solves':solves})
            self._write_json('controller_evidence.json',self.controller.evidence)
            if self.transactions and self.args.single_response:break
        # Exclude only the labelled restart interval from final evidence, then
        # independently test six fresh periods for endpoint stability.
        until=self.controller.history.records[-1].committed_at_s+guard
        if self._clock()<min(until,limit):self._wait_live(min(until,limit)-self._clock())
        final=self._observe_final(current,limit)
        if self.active_segment is not None:self._end_segment(self.active_segment);self.active_segment=None
        self._write_json('trial_result.json',dict(status='experimental_predictive_feedback_finished',
            controller_mode=self.args.controller,controller_solved=bool(solves),mpc_solved=bool(solves),
            transactions=self.transactions,diagnostic_transactions=0,target_um=self.args.target_um,
            formal_mpc_qualified=False,physical_target_success=False,
            final_steady_qualified=final is not None,final_metrics=final['metrics'] if final else None))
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
    domain=experimental_domain(args)
    if domain is not None:
        plan['flow_plan'].update(q1_allowed_range_ul_min=[domain.q1_min,domain.q1_max],
            q2_allowed_range_ul_min=[domain.q2_min,domain.q2_max],max_step_ul_min=domain.max_step,
            total_flow_max_ul_min=domain.total_max,experimental_domain=asdict(domain),
            historical_hull_limits_exploration=False)
    plan['capture_plan']['output_directory']=str(args.output)
    plan['termination']['max_session_s']=args.max_block_seconds
    plan['historical_model_sha256']=hashlib.sha256(args.historical_model.read_bytes()).hexdigest()
    plan['detector_profile_sha256']=hashlib.sha256(args.profile.read_bytes()).hexdigest()
    plan['experimental_controller_mode']=args.controller
    plan['prediction_formula_component']='steady_model' if args.controller in ('predictive-feedback','workpoint-mpc') else 'model'
    plan['response_time_prior_component']='model'
    if getattr(args,'residual_model',None):
        plan['learned_residual_sha256']=hashlib.sha256(args.residual_model.read_bytes()).hexdigest()
    if getattr(args,'control_profile',None):
        plan['control_profile_sha256']=args.control_profile_sha256
        plan['control_profile_settings']=asdict(args.control_settings)
        plan['control_global_workpoint_search']=args.global_workpoint_search
    plan['measurement_definition']={'width_um':args.width_um,'depth_um':args.depth_um,
        'scale_um_per_px':factor,'measurement_domain':'current50x50_live_conditional_transfer'}
    plan['single_response_test']=args.single_response
    plan['diagnostic_probe_on_hold']=getattr(args,'probe_on_hold',False)
    plan['maximum_flow_transactions']=getattr(args,'max_search_moves',2)
    plan['stability_criteria'].update(steady_cv_max_percent=EXPERIMENTAL_STEADY_CV_MAX_PERCENT,
        spread_limit_with_units=f'combinedCV<={EXPERIMENTAL_STEADY_CV_MAX_PERCENT:g}%; keep anomalous raw records')
    plan['flow_plan']['usable_confirmed_ul']={'oil':getattr(args,'usable_oil',None),'water':getattr(args,'usable_water',None)}
    plan['feedback_baseline_policy']='valid_period_means' if getattr(args,'mean_baseline',False) else 'steady_cv'
    plan['prediction_feedback_mode']='model_observer' if getattr(args,'model_feedback',False) else 'residual_pi'
    if getattr(args,'response_path',None):
        plan['response_path_sha256']=hashlib.sha256(args.response_path.read_bytes()).hexdigest()
        plan['observed_response_path']=asdict(args.response_path_model)
    return plan


def trial_exit_code(report):
    return 0 if (report.get('stop') or {}).get('verified') else 4


def validate_model_feedback_options(args):
    if getattr(args,'model_feedback',None) is None:
        args.model_feedback=args.controller in ('predictive-feedback','workpoint-mpc')
    if getattr(args,'model_feedback',False):
        if args.controller not in ('predictive-feedback','workpoint-mpc'):
            raise ValueError('model feedback requires predictive tracking')
        if getattr(args,'residual_model',None):
            raise ValueError('model observer cannot be combined with an independently trained residual model')


def main():
    p=base_parser();p.description=__doc__
    p.add_argument('--historical-model',type=Path,required=True)
    p.add_argument('--experimental-authorized',action='store_true')
    p.add_argument('--used-oil',type=float,required=True);p.add_argument('--used-water',type=float,required=True)
    p.add_argument('--usable-oil',type=float);p.add_argument('--usable-water',type=float)
    p.add_argument('--max-block-seconds',type=float,default=420.)
    p.add_argument('--controller',choices=['mpc','prediction-feedback','measured-search','wide-range','predictive-feedback','workpoint-mpc'],default='predictive-feedback')
    p.add_argument('--q1-min',type=float,default=20.);p.add_argument('--q1-max',type=float,default=200.)
    p.add_argument('--q2-min',type=float,default=5.);p.add_argument('--q2-max',type=float,default=25.)
    p.add_argument('--total-flow-max',type=float,default=225.)
    p.add_argument('--max-flow-step',type=float,default=1.)
    p.add_argument('--residual-model',type=Path)
    p.add_argument('--control-profile',type=Path,help='Numeric experimental tracking profile, loaded once before devices')
    p.add_argument('--mean-baseline',action='store_true',help='Initialize experimental feedback on six stable valid period means; target qualification CV unchanged')
    feedback=p.add_mutually_exclusive_group()
    feedback.add_argument('--model-feedback',dest='model_feedback',action='store_true',help='Update augmented prediction-model states from feedback; default for predictive tracking')
    feedback.add_argument('--residual-pi-feedback',dest='model_feedback',action='store_false',help='Explicit legacy residual-PI comparison mode')
    p.set_defaults(model_feedback=None)
    p.add_argument('--response-path',type=Path,help='Source-bound experimental scalar response path')
    p.add_argument('--max-search-moves',type=int,default=None,
        help='Optional transaction cap; new controller modes otherwise use time and fluid budgets')
    p.add_argument('--single-response',action='store_true',help='Stop after one verified change and six fresh settled response periods')
    p.add_argument('--probe-on-hold',action='store_true',help='Explicit diagnostic oil+1 step on first out-of-band HOLD; not target control')
    args=p.parse_args()
    try:validate_model_feedback_options(args)
    except ValueError as exc:p.error(str(exc))
    if args.mean_baseline and args.controller!='predictive-feedback':p.error('mean baseline requires predictive feedback')
    args.response_path_model=None
    if args.response_path:
        if args.controller!='predictive-feedback':p.error('response path requires predictive feedback')
        args.response_path_record=json.loads(args.response_path.read_text(encoding='utf-8'))
        args.response_path_model=ObservedResponsePath.from_record(args.response_path_record)
    if args.max_search_moves is not None and not 1<=args.max_search_moves<=127:
        p.error('transaction cap must be1..127 when explicitly supplied')
    if args.controller in ('mpc','prediction-feedback','measured-search') and args.max_search_moves is None:
        args.max_search_moves=2
    if args.controller in ('mpc','prediction-feedback','measured-search') and args.max_search_moves>6:
        p.error('legacy diagnostic modes retain their original six-transaction cap')
    args.control_settings=None;args.global_workpoint_search=False
    if args.control_profile:
        if args.controller not in ('predictive-feedback','workpoint-mpc'):
            p.error('control profile requires predictive tracking')
        raw=args.control_profile.read_bytes()
        args.control_settings=ResidualFeedbackSettings.from_profile(json.loads(raw.decode('utf-8')))
        args.global_workpoint_search=json.loads(raw.decode('utf-8')).get('global_workpoint_search',False)
        if type(args.global_workpoint_search) is not bool:p.error('global workpoint search must be boolean')
        args.control_profile_sha256=hashlib.sha256(raw).hexdigest()
    if args.live and args.check:p.error('--live and --check are mutually exclusive')
    if args.camera_only:p.error('Use run_live_mpc_validation.py for camera-only checks')
    if args.residual_model:
        if args.controller not in ('predictive-feedback','workpoint-mpc'):p.error('learned residual belongs to predictive feedback tracking')
        LearnedResidual.from_dict(json.loads(args.residual_model.read_text(encoding='utf-8')))
    if args.controller not in ('measured-search','wide-range','predictive-feedback','workpoint-mpc') and args.max_search_moves!=2:
        p.error('custom transaction count requires measured-search')
    if args.controller in ('measured-search','wide-range','predictive-feedback','workpoint-mpc') and args.probe_on_hold:
        p.error('measured-search already labels its own identification moves')
    if not args.experimental_authorized:p.error('explicit experimental authorization required')
    if (not all(math.isfinite(v) and 0<=v<900 for v in [args.used_oil,args.used_water])
            or not valid_trial_duration(args.controller,args.max_block_seconds)):
        p.error('Invalid bounded duration or carried-forward volume')
    try:domain=experimental_domain(args)
    except ValueError as exc:p.error(str(exc))
    required=trial_delivery_reserve(args.max_block_seconds,args.max_search_moves,domain)
    if any(used+reserve>900 for used,reserve in zip([args.used_oil,args.used_water],required)):
        p.error('Carried-forward delivery leaves insufficient trial and stop reserve')
    try:
        usable_volume_limits((args.used_oil,args.used_water),(args.usable_oil,args.usable_water),args.max_block_seconds,args.max_search_moves,domain)
    except ValueError as exc:
        p.error(str(exc))
    settings,roi,detector,channel,payload,factor=load_inputs(args)
    if args.response_path:
        geometry=args.response_path_record['measurement_definition']
        if (geometry['width_um']!=args.width_um or geometry['depth_um']!=args.depth_um
                or not math.isclose(geometry['scale_um_per_px'],factor,abs_tol=1e-9,rel_tol=0.)):
            raise ValueError('response path measurement definition differs from current geometry')
    if not roi['scale_validated']:raise ValueError('Reviewed scale proof required before historical trial')
    model=json.loads(args.historical_model.read_text(encoding='utf-8'))
    if args.controller in ('predictive-feedback','workpoint-mpc'):
        # Static correlation coefficients and dynamic time constants are
        # separate fits. The static tau=1 placeholder must not replace timing.
        static=dict(model['steady_model'],tau_s=model['model']['tau_s'],delay_s=model['model']['delay_s'])
        adapter=HistoricalResponseAdapter(static,model['steady_support_points'],'current50x50_live_conditional_transfer')
    else:
        adapter=HistoricalResponseAdapter(model['model'],model['support_points'],'current50x50_live_conditional_transfer')
    if domain is None and not adapter.supports([50.,20.]):raise ValueError('Historical support does not cover50/20')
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
