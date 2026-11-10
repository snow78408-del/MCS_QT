"""Experimental global target planner connected to the existing PID IO contract."""
from __future__ import annotations

import copy
from dataclasses import asdict,replace
import math
import numpy as np

from ..optimization.wide_range import FlowDomain,SearchWindow,WideRangeTargetPlanner
from .diameter_pid import DiameterPIDController
from .models import PIDInput,PIDCommand
from .settled_response import assess_settled_response,_window


class WideRangeController(DiameterPIDController):
    """Historical support is metadata; the declared experiment domain gates IO.

    This is steady-window prediction plus feedback, not formally qualified
    dynamic MPC. It retains speculative state commit and source-window gates.
    """

    def __init__(self,config,adapter,anchor,sample_period_s,*,experiment_id,
                 model_source,experimental_authorized,**kwargs):
        if experimental_authorized is not True or not experiment_id or not model_source:
            raise ValueError('explicit experimental authorization and provenance required')
        if not math.isfinite(sample_period_s) or sample_period_s<=0:
            raise ValueError('positive sample period required')
        super().__init__(config)
        self.adapter=adapter;self.anchor=anchor;self.sample_period_s=sample_period_s
        self.experiment_id=experiment_id;self.model_source=model_source
        self.domain=FlowDomain(config.q1_min,config.q1_max,config.q2_min,config.q2_max,
            config.total_flow_max,config.max_flow_change_per_cycle,config.min_q1_q2_gap)
        if not self.domain.contains((anchor.q1,anchor.q2)):
            raise ValueError('baseline outside declared experimental domain')
        self.planner=WideRangeTargetPlanner(self.domain)
        self.last_response={};self._source_ids=set();self._context=(anchor.q1,anchor.q2)
        self._last_source_end=None

    def reset(self):
        super().reset()
        if hasattr(self,'planner'):
            self.planner=WideRangeTargetPlanner(self.domain)
            self.last_response={};self._source_ids=set();self._last_source_end=None
            self._context=(self.anchor.q1,self.anchor.q2)

    @property
    def evidence(self):
        return dict(controller='wide_range_prediction_feedback',experiment_id=self.experiment_id,
            model_source=self.model_source,measurement_domain=self.anchor.measurement_domain,
            experimental_authorized=True,formal_mpc_qualified=False,
            timing_source='historical_wait_prior_only',delay_is_measured_device_response=False,
            experimental_domain=asdict(self.domain),historical_hull_limits_exploration=False,
            source_windows=len(self.planner.windows),last_proposal=dict(self.planner.last_proposal),
            last_response=dict(self.last_response))

    def propose_input(self,item):
        candidate=copy.deepcopy(self)
        return candidate,candidate.update_input(item)

    def observe_control_window(self,window,flows):
        if not np.allclose(flows,self._context,rtol=0.,atol=1e-6):
            raise ValueError('workpoint change requires verified settled-response evidence')
        self._record_window(window,flows)

    def _record_window(self,window,flows):
        if not self.domain.contains(flows):raise ValueError('measurement outside experiment domain')
        values,sd=_window(window,flows)
        first,last=window['periods'][0],window['periods'][-1]
        key=f"{first['epoch']}:{first['source_start']:.9f}:{last['source_end']:.9f}"
        if key in self._source_ids:return
        if self._last_source_end is not None and first['source_start']<self._last_source_end:
            raise ValueError('overlapping or stale windows cannot increase global model evidence')
        sample=SearchWindow(tuple(map(float,flows)),float(values.mean()),
            float(np.std(values,ddof=1)/math.sqrt(len(values))),100*sd/values.mean(),
            float(max(p['invalid_fraction'] for p in window['periods'])),key)
        self.planner.observe(sample)
        self._source_ids={w.source_id for w in self.planner.windows}
        self._context=tuple(map(float,flows))
        self._last_source_end=last['source_end']

    def observe_settled_response(self,before,after,before_flows,after_flows,**timing):
        if self.last_response and timing['transaction_completed']<=self.last_response['transaction_completed_monotonic']:
            raise ValueError('repeated or regressed response transaction')
        result=assess_settled_response(before,after,before_flows,after_flows,**timing)
        if not self.domain.contains(before_flows) or not self.domain.contains(after_flows):
            raise ValueError('response outside experiment domain')
        if not np.allclose(before_flows,self._context,rtol=0.,atol=1e-6):
            raise ValueError('response baseline does not match last verified workpoint')
        updated=replace(self.anchor,q1=float(after_flows[0]),q2=float(after_flows[1]),
            length_px=float(after['mean_length_px']),source='same-session new settled response')
        self._record_window(after,after_flows)
        self.anchor=updated
        result.update(historical_model_supported=self.adapter.supports(after_flows),
            global_model_updated=True,historical_gains_updated=False,formal_mpc_qualified=False)
        self.last_response=result
        return dict(result)

    def _frozen(self,item,reason):
        return PIDCommand(item.current_q1,item.current_q2,0.,0.,True,False,reason,
            control_owner='WIDE_RANGE_EXPERIMENT',control_mode='WIDE_HOLD',frame_id=item.frame_id)

    def update_input(self,item: PIDInput) -> PIDCommand:
        reason=self._validate_input(item)
        if (reason or not item.system_running or not math.isfinite(item.dt) or item.frame_id<=0
                or (self._last_frame_id is not None and item.frame_id<=self._last_frame_id)
                or not math.isfinite(item.measurement_noise_est) or not 0<=item.measurement_noise_est<=5):
            return self._frozen(item,reason or 'running system and fresh settled input required')
        flow=(item.current_q1,item.current_q2)
        if (not self.domain.contains(flow) or not np.allclose(flow,self._context,rtol=0.,atol=1e-6)
                or not self.planner.windows):
            return self._frozen(item,'verified workpoint and source-bound settled window required')
        error=item.target_diameter_um-item.current_diameter_um
        if abs(error)<=self.config.diameter_deadband:
            self._last_frame_id=item.frame_id
            return PIDCommand(*flow,error,0.,False,False,'target inside deadband; confirm with new windows',
                control_mode='WIDE_HOLD',control_owner='WIDE_RANGE_EXPERIMENT',frame_id=item.frame_id)
        try:
            proposal=self.planner.propose(item.target_diameter_um,flow)
        except (ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
            return self._frozen(item,f'global search could not produce a valid proposal: {exc}')
        q=proposal['next_flows_ul_min'];self._last_frame_id=item.frame_id
        mode='WIDE_EXPLORATION' if proposal['selection']=='global_exploration' else 'WIDE_TARGET_REFINEMENT'
        return PIDCommand(*q,error,float(np.linalg.norm(np.asarray(q)-flow)),False,False,
            'global-domain experimental selection; bounded transport toward suggested workpoint',
            control_mode=mode,control_owner='WIDE_RANGE_EXPERIMENT',frame_id=item.frame_id)
