"""Experimental settled-response search independent of historical gain signs."""
from __future__ import annotations

import math
import numpy as np

from .models import PIDCommand, PIDInput
from .prediction_feedback import HistoricalPredictionFeedbackController


class MeasuredResponseSearchController(HistoricalPredictionFeedbackController):
    """Learn repeatable secants, otherwise explore one channel at a time.

    Every output is one bounded transaction. A larger identification excursion
    requires multiple transactions, each followed by fresh settling. Historical
    coefficients supply geometric support only, never the direction of motion.
    """

    def reset(self) -> None:
        super().reset()
        self.search_responses: list[dict] = []
        self._reference: dict | None = None
        self._axis = 0
        self._excursion = np.zeros(2)
        self._gains: list[list[dict]] = [[], []]
        self._context = None
        self.last_search: dict = {}

    @property
    def evidence(self) -> dict:
        return dict(super().evidence, controller='measured_response_search',
            feedback_direction_source='repeated_resolved_same_channel_secants_only',
            historical_gain_used=False, search_responses=list(self.search_responses),
            last_search=dict(self.last_search),
            cumulative_axis_excursion_ul_min=self._excursion.tolist(),
            search_axis=self._axis, maximum_axis_excursion_ul_min=4.,
            gains=[list(g) for g in self._gains])

    def observe_settled_response(self, before, after, before_flows, after_flows, **timing) -> dict:
        result = super().observe_settled_response(before, after, before_flows, after_flows, **timing)
        dq = np.asarray(result['delta_flows_ul_min'])
        active = np.flatnonzero(abs(dq) > 1e-6)
        learned = dict(result, learning_kind='mixed_input_not_used_for_channel_gain')
        if len(active) == 1:
            axis = int(active[0]); other = 1-axis
            reference = self._reference
            # Accumulation is allowed only along a continuous, monotone,
            # single-channel path. It must never bridge a flow reset or reversal.
            continuing = (reference is not None and reference['axis'] == axis
                and np.allclose(reference['last_flow'], before_flows, rtol=0., atol=1e-6)
                and abs(reference['last_mean']-result['before_mean_um'])<=max(1.,reference['resolution'])
                and reference['sign'] == np.sign(dq[axis]))
            if not continuing:
                reference = dict(axis=axis,flow=list(before_flows),mean=result['before_mean_um'],
                    sign=float(np.sign(dq[axis])), resolution=0., transactions=[],
                    source_end=result['before_source_end'])
            reference['last_flow'] = list(after_flows)
            reference['last_mean'] = result['after_mean_um']
            reference['transactions'].append(result['transaction_completed_monotonic'])
            reference['resolution'] = max(reference['resolution'],result['response_resolution_um'])
            excursion = after_flows[axis]-reference['flow'][axis]
            change = result['after_mean_um']-reference['mean']
            resolved = abs(change) > reference['resolution']
            learned.update(learning_kind='single_channel_accumulated_response',axis=axis,
                accumulated_delta_um=change,accumulated_flow_ul_min=excursion,
                accumulated_resolution_um=reference['resolution'],accumulated_resolved=resolved,
                source_transactions=list(reference['transactions']))
            self._excursion[axis] += abs(dq[axis])
            if resolved:
                low,high=sorted(((change-reference['resolution'])/excursion,
                                 (change+reference['resolution'])/excursion))
                gain=dict(gain_um_per_ul_min=change/excursion,low=low,high=high,
                    context_flow=after_flows[other],
                    flow_range=sorted((reference['flow'][axis],after_flows[axis])),
                    source_end=result['before_source_end'],reference_source_end=reference['source_end'],
                    completed=result['transaction_completed_monotonic'])
                self._gains[axis]=(self._gains[axis]+[gain])[-8:]
                self._reference=None
            else:
                self._reference=reference
        else:
            self._reference=None
        self._context=list(after_flows)
        self.search_responses=(self.search_responses+[learned])[-12:]
        result['search_learning']=learned
        return result

    def _frozen(self,item,reason,mode='MEASURED_SEARCH_HOLD'):
        command=super()._frozen(item,reason,mode)
        command.control_mode=mode;command.control_owner='MEASURED_RESPONSE_SEARCH'
        return command

    def _empirical_gain(self, axis: int, flow) -> dict | None:
        samples=[g for g in self._gains[axis]
                 if abs(g['context_flow']-flow[1-axis])<=.5]
        if len(samples)<2:
            return None
        a,b=samples[-2:]
        if (a['completed'] >= b['reference_source_end']
                or a['gain_um_per_ul_min']*b['gain_um_per_ul_min']<=0
                or max(a['low'],b['low'])>min(a['high'],b['high'])):
            return None
        bounds=(min(*a['flow_range'],*b['flow_range']),max(*a['flow_range'],*b['flow_range']))
        if not bounds[0]-1e-6<=flow[axis]<=bounds[1]+1e-6:
            return None
        return dict(gain=float(np.median([a['gain_um_per_ul_min'],b['gain_um_per_ul_min']])),
                    flow_range=bounds)

    def _allowed(self, q, flow) -> bool:
        c=self.config
        return bool(np.isfinite(q).all() and c.q1_min<=q[0]<=c.q1_max
            and c.q2_min<=q[1]<=c.q2_max and q[0]>=2*q[1]
            and q[0]-q[1]>=c.min_q1_q2_gap and sum(q)<=c.total_flow_max
            and np.max(abs(q-flow))<=c.max_flow_change_per_cycle+1e-8
            and self.adapter.supports(q))

    def update_input(self,item: PIDInput) -> PIDCommand:
        reason=self._validate_input(item)
        if (reason or not item.system_running or not math.isfinite(item.dt)
                or item.frame_id<=0 or (self._last_frame_id is not None and item.frame_id<=self._last_frame_id)
                or not math.isfinite(item.measurement_noise_est) or not 0<=item.measurement_noise_est<=5):
            return self._frozen(item,reason or 'running, fresh, settled input required')
        flow=np.array([item.current_q1,item.current_q2],float)
        if not self._allowed(flow,flow):
            return self._frozen(item,'flow outside experimental search envelope')
        if self._context is not None and not np.allclose(flow,self._context,rtol=0.,atol=1e-6):
            return self._frozen(item,'measured search flow differs from last verified response')
        error=float(item.target_diameter_um-item.current_diameter_um)
        q=flow.copy();kind='MEASURED_SEARCH_HOLD';reason='search envelope exhausted or no feasible single-channel move'
        prediction=None
        if abs(error)<=self.config.diameter_deadband:
            reason='target inside deadband; hold'
        else:
            choices=[]
            for axis in (0,1):
                estimate=self._empirical_gain(axis,flow)
                if estimate is None:continue
                delta=float(np.clip(.5*error/estimate['gain'],
                    -self.config.max_flow_change_per_cycle,self.config.max_flow_change_per_cycle))
                candidate=flow.copy()
                candidate[axis]=np.clip(flow[axis]+delta,*estimate['flow_range'])
                change=estimate['gain']*(candidate[axis]-flow[axis])
                if self._allowed(candidate,flow) and abs(error-change)<abs(error)-1e-6:
                    choices.append((abs(error-change),axis,candidate,item.current_diameter_um+change))
            if choices:
                _,axis,q,prediction=min(choices,key=lambda v:v[0])
                kind='MEASURED_FEEDBACK';reason='bounded correction from two consistent resolved same-channel responses'
            else:
                # Progressively increase total excursion, never the per-command
                # limit. No candidate is selected using historical gain signs.
                for axis in (self._axis,1-self._axis):
                    if self._excursion[axis]>=4.-1e-6:continue
                    reference=self._reference
                    signs=([reference['sign']] if reference and reference['axis']==axis else [1.,-1.])
                    for sign in signs:
                        candidate=flow.copy()
                        candidate[axis]+=sign*min(self.config.max_flow_change_per_cycle,4.-self._excursion[axis])
                        if self._allowed(candidate,flow):
                            q=candidate;self._axis=axis
                            kind='MEASURED_EXPLORATION'
                            reason='single-channel identification; response direction unknown, not target correction'
                            break
                    if kind=='MEASURED_EXPLORATION':break
        self._last_frame_id=item.frame_id
        self.last_search=dict(action_kind=kind,requested_flows=q.tolist(),reason=reason,
            predicted_conditional_diameter_um=prediction,historical_gain_used=False)
        return PIDCommand(float(q[0]),float(q[1]),error,float(np.linalg.norm(q-flow)),False,False,reason,
            control_mode=kind,control_owner='MEASURED_RESPONSE_SEARCH',frame_id=item.frame_id,
            mpc_prediction_um=() if prediction is None else (float(prediction),))
