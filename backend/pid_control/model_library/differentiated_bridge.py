"""Frozen differentiated models in the existing transactional control lifecycle."""
from __future__ import annotations

import copy
import math
from collections import deque
from dataclasses import replace
from typing import Sequence

import numpy as np

from ...optimization.wide_range import FlowDomain
from ..actuation import preview_encoded
from ..config import PIDConfig
from ..diameter_pid import DiameterPIDController
from ..historical_adapter import MeasurementAnchor
from ..input_history import AppliedInput, CommittedInputHistory
from ..models import PIDCommand, PIDInput
from ..predictive_feedback import ResidualFeedbackSettings
from ..settled_response import _window
from . import differentiated_dynamics as dd
from .chip_specialization import verify_model_version, verify_sequence_sources
from .recorded_experts import FlowCoverage
from .trajectory_learning import RecordedSequence
from .private_goal import PRIVATE_GOAL_PRIORITIES, plan_goal


class DifferentiatedResponseAdapter:
    """Private coverage only; shared framework coverage never limits this chip."""

    def __init__(self, archive: dict, context) -> None:
        self.model = copy.deepcopy(archive['model'])
        verify_model_version(self.model, dd.PRIVATE_SCHEMA)
        captures = [RecordedSequence(**s) for s in archive['validation_captures']]
        calibration = [RecordedSequence(**s) for s in archive['calibration_captures']]
        verify_sequence_sources([*calibration, *captures])
        advice = self.model.get('local_structure_advice') or {}
        expected_history = (advice.get('source_versions') if advice.get('applied')
                            else self.model.get('historical_source_versions'))
        if advice.get('applied') or self.model.get('parameter_source') == dd.SHARED_ADAPTED_PARAMETER_SOURCE:
            historical = [RecordedSequence(**s) for s in archive.get('historical_captures', [])]
            if (not historical or {s.sequence_id: s.version for s in historical} !=
                    expected_history
                    or any(s.chip_group == context.chip_id or
                           (s.measurement_domain, s.quality_scope) !=
                           (self.model['measurement_domain'], self.model['quality_scope']) for s in historical)):
                raise ValueError('historical model input is missing its compatible source evidence')
            verify_sequence_sources(historical)
        if ({s.sequence_id: s.version for s in calibration} != self.model['source_versions']
                or any(s.chip_group != context.chip_id or s.measurement_domain != context.measurement_domain
                       for s in [*calibration, *captures]) or context.geometry is None):
            raise ValueError('differentiated private source identity or measurement geometry changed')
        # A stored pass flag is not a credential: reproduce the independent check.
        self.validation = dd.validate(self.model, captures)
        if not self.validation['passed']:
            raise ValueError('independent changed-response validation did not pass')
        self.domain = context.measurement_domain
        self.geometry = tuple(context.geometry)
        self.points = np.asarray(self.model['private_support_flows'], float)
        chosen = self.model['candidates'][self.model['selected_index']]
        self.tau = max(chosen.get('basis_taus') or [chosen['spec']['tau_s']])
        self.delay = chosen['spec']['delay_s']
        self.library_lineage = dict(context_key=context.key, chip_id=context.chip_id,
            shared_version=self.model['parent_version'], private_version=self.model['version'],
            match_snapshot=self.model['version'], independent_validation=self.validation,
            parameter_source=self.model.get('parameter_source', 'historical_prior_adapted'),
            model_family=dd.PRIVATE_SCHEMA, formal_mpc_qualified=False)

    def supports(self, flows: Sequence[float]) -> bool:
        return FlowCoverage(self.points).supports(flows)

    def bind_reference(self, flows: Sequence[float]) -> None:
        if not self.supports(flows):
            raise ValueError('starting point outside privately observed input coverage')
        self.reference = np.asarray(flows, float)


class DifferentiatedMPCController(DiameterPIDController):
    """Source-window proposals become history only after verified transactions.

    Computation and history are memory-only. Device writes, STOP, liquid budget,
    restart exclusion and cleanup remain owned by the existing orchestrator.
    """

    def __init__(self, config: PIDConfig, adapter: DifferentiatedResponseAdapter,
                 anchor: MeasurementAnchor, sample_period_s: float, *, experiment_id: str,
                 model_source: str, experimental_authorized: bool,
                 actuation_profiles=None, use_mean_baseline: bool = False,
                 target_relative_tolerance: float | None = None, **options) -> None:
        if (experimental_authorized is not True or not experiment_id or not model_source
                or sample_period_s != 10. or anchor.measurement_domain != adapter.domain
                or not np.allclose((anchor.axial_um_per_px, anchor.width_um, anchor.depth_um), adapter.geometry)):
            raise ValueError('explicit differentiated experiment identity and matching ten-second measurement required')
        # Unsupported corrections must never be silently applied or ignored.
        allowed = {'enforce_model_support': True, 'model_feedback': True,
                   'transaction_penalty_um2': 0., 'relative_zone_fraction': .8}
        priority_control = options.pop('priority_control', None)
        reviewed = (adapter.model.get('private_dynamic_refinement')
                    or adapter.model.get('private_dynamic_review') or {})
        if priority_control is not None:
            self.priority_activation = 'explicit_policy'
        elif reviewed.get('status') in ('private_dynamics_refined', 'heldout_no_improvement'):
            priority_control = True
            self.priority_activation = 'independently_validated_private_dynamics_review'
        elif adapter.model.get('parameter_source') in {dd.PRIVATE_PARAMETER_SOURCE, dd.SHARED_ADAPTED_PARAMETER_SOURCE}:
            # The adapter already verified the independently captured response.
            priority_control = True
            self.priority_activation = 'independently_validated_private_calibration'
        else:
            priority_control = False
            self.priority_activation = 'legacy_frozen_model_without_dynamic_review'
        if type(priority_control) is not bool:
            raise ValueError('Explicit boolean private priority policy required')
        if any(k not in allowed or v != allowed[k] for k, v in options.items()):
            raise ValueError('differentiated controller does not support additional historical corrections')
        if target_relative_tolerance is not None and not 0 < target_relative_tolerance < 1:
            raise ValueError('positive relative target tolerance required')
        super().__init__(config)
        self.adapter = copy.deepcopy(adapter)
        self.anchor = copy.deepcopy(anchor)
        self.experiment_id = experiment_id
        self.model_source = model_source
        if experiment_id in [*adapter.model['adaptation_sessions'], *adapter.validation['validation_sessions'],
                             *adapter.model['shared_training_sessions']]:
            raise ValueError('control capture must be separate from training and validation')
        self.domain = FlowDomain(config.q1_min, config.q1_max, config.q2_min, config.q2_max,
                                config.total_flow_max, config.max_flow_change_per_cycle, config.min_q1_q2_gap)
        if not self._allowed((anchor.q1, anchor.q2)):
            raise ValueError('baseline outside differentiated experiment domain')
        self.settings = ResidualFeedbackSettings()
        self.actuation_profiles = copy.deepcopy(actuation_profiles)
        self.use_mean_baseline = use_mean_baseline
        self.target_relative_tolerance = target_relative_tolerance
        self.priority_control = priority_control
        self.reset()

    def reset(self) -> None:
        super().reset()
        self.history = CommittedInputHistory(128)
        self.baseline_output = None
        self.baseline_completed_at = None
        self._baseline_px = None
        self._proposal = None
        self.last_observation_end = None
        self.last_proposal = None
        self._priority_target = None
        self._nominal_goal = None
        self._goal_offset = 0.
        self._goal_residuals = deque(maxlen=3)
        self._goal_errors = deque(maxlen=3)
        self._last_goal_correction_at = None
        self.nominal_goal_version = 0
        self.feedback_goal_corrections = 0
        self.nominal_target_plans = 0

    def _priority_result(self, item, sequence, elapsed, measured_end, duration, measured, at_now, actual):
        target = self.anchor.length_for_target(item.target_diameter_um)
        tolerance = (item.target_diameter_um*self.target_relative_tolerance
                     if self.target_relative_tolerance is not None else self.config.diameter_deadband)
        lower = self.anchor.length_for_target(max(item.target_diameter_um-tolerance, item.target_diameter_um*.5))
        upper = self.anchor.length_for_target(item.target_diameter_um+tolerance)
        margin = .25*min(math.log(target/lower),math.log(upper/target))
        residual = math.log(measured/at_now['predicted_length_px'])
        changed_target = self._priority_target != item.target_diameter_um
        chosen = self.adapter.model['candidates'][self.adapter.model['selected_index']]
        taus = chosen.get('basis_taus') or [chosen['spec']['tau_s']]
        last_applied_at = self.history.records[-1].committed_at_s-self.baseline_completed_at
        response_minimum = chosen['spec']['delay_s'] + max(taus)
        applied_response_ready = measured_end-last_applied_at>=response_minimum
        noise = getattr(item,'measurement_mean_noise_um',None)
        if noise is not None and math.isfinite(noise) and noise > 0:
            noise_length = self.anchor.length_for_target(item.target_diameter_um+noise)
            margin = max(margin,2*abs(math.log(noise_length/target)))
        carry_offset = (changed_target and self._priority_target is not None and applied_response_ready
            and len(self._goal_residuals)>=2 and np.ptp([*self._goal_residuals,residual])<=2.*margin)
        carried_offset = float(np.median([*self._goal_residuals,residual])) if carry_offset else self._goal_offset
        if changed_target:
            self._goal_residuals.clear()
            self._goal_errors.clear()
        self._goal_residuals.append(residual)
        self._goal_errors.append(abs(item.current_diameter_um-item.target_diameter_um))
        offset = carried_offset if changed_target else float(np.median(self._goal_residuals))
        progress_threshold = max(.25*tolerance,2*noise if noise is not None and math.isfinite(noise) and noise>0 else 0.)
        outside_band = len(self._goal_errors)==3 and min(self._goal_errors)>tolerance
        improving = len(self._goal_errors)==3 and self._goal_errors[0]-self._goal_errors[-1]>progress_threshold
        response_wait_complete = (self._last_goal_correction_at is None
            or elapsed-self._last_goal_correction_at>=self.adapter.tau)
        correction = (not changed_target and len(self._goal_residuals)==3 and outside_band and not improving
                      and applied_response_ready and response_wait_complete and abs(offset-self._goal_offset)>margin)
        if changed_target or self._nominal_goal is None or correction:
            goal = plan_goal(self.adapter.model,self.adapter.validation,sequence,target,actual,self.domain,
                offset_log=offset,length_interval=(lower,upper),
                encode=(lambda q:preview_encoded(q,self.actuation_profiles)) if self.actuation_profiles is not None else None)
            if goal['goal'] is None:
                return dict(selected=None,horizon_steps=0,goal=goal,execute=False)
            self._nominal_goal = goal
            self._goal_offset = offset
            self._priority_target = item.target_diameter_um
            self.nominal_goal_version += 1
            if correction:
                self.feedback_goal_corrections += 1
                self._last_goal_correction_at = elapsed
            else:
                self.nominal_target_plans += 1
        goal = np.asarray(self._nominal_goal['goal'])
        horizon = min(30,max(6,math.ceil((chosen['spec']['delay_s']+3*max(taus))/10),
                              math.ceil(float(np.max(abs(goal-actual)))/self.domain.max_step)))
        cursor = actual.copy()
        planned = list(sequence.inputs)
        predictions, path = [], []
        prepared = dd._prediction_parameters(self.adapter.model)
        first_action = self.domain.next_step(actual,goal) if np.max(abs(goal-actual))>1e-7 else actual.copy()
        if self.actuation_profiles is not None:
            first_action = np.asarray(preview_encoded(first_action,self.actuation_profiles))
        if np.max(abs(first_action-actual))>1e-7:
            first_query = replace(sequence,inputs=sequence.inputs+(
                dict(at_s=elapsed,flow=first_action.tolist(),kind='hypothetical_first_action'),))
            future_end = measured_end+10.*horizon
            response_feature = (dd.model_features(first_query,future_end,chosen,
                known_through_s=elapsed,window_s=duration)-dd.model_features(sequence,future_end,chosen,
                known_through_s=elapsed,window_s=duration))
            response = float(response_feature@chosen['mean'])
            response_std = math.sqrt(max(0.,float(response_feature@np.asarray(chosen['covariance'])@response_feature)))
            if abs(response)<=2*response_std:
                return dict(selected=None,horizon_steps=horizon,
                            reason='private_response_not_resolved',goal=self._nominal_goal,execute=False)
        for index in range(horizon):
            next_flow = self.domain.next_step(cursor,goal) if np.max(abs(goal-cursor))>1e-7 else cursor.copy()
            if self.actuation_profiles is not None:
                next_flow = np.asarray(preview_encoded(next_flow,self.actuation_profiles))
            if (not self._allowed(next_flow) or np.max(abs(next_flow-cursor))>self.domain.max_step+1e-7):
                return dict(selected=None,horizon_steps=horizon,reason='encoded_path_outside_private_limits',execute=False)
            if np.max(abs(next_flow-cursor))>1e-7:
                planned.append(dict(at_s=elapsed+10.*index,flow=next_flow.tolist(),kind='hypothetical_nominal_plan'))
            query = replace(sequence,inputs=tuple(planned))
            prediction = dd._predict_checked(self.adapter.model,query,measured_end+10.*(index+1),
                known_through_s=elapsed+10.*index,prepared=prepared,window_s=duration)
            if not prediction['model_supported'] or not prediction['prediction_bounded']:
                return dict(selected=None,horizon_steps=horizon,reason='unsupported_prospective_private_path',execute=False)
            path.append(next_flow.tolist())
            predictions.append(prediction['predicted_length_px']*math.exp(self._goal_offset))
            cursor = next_flow
        return dict(selected=dict(flow=path[0],predicted_lengths_px=predictions),horizon_steps=horizon,
            goal=self._nominal_goal,planned_flows=path,
            priorities=list(PRIVATE_GOAL_PRIORITIES),
            nominal_goal_version=self.nominal_goal_version,feedback_goal_corrections=self.feedback_goal_corrections,
            correction_triggered=correction,feedback_residual_log=residual,
            carried_settled_offset_on_target_change=bool(carry_offset),
            feedback_gate=dict(three_windows_outside_band=outside_band,still_improving=improving,
                previous_correction_response_wait_complete=response_wait_complete,
                applied_response_ready=applied_response_ready, minimum_response_after_applied_s=response_minimum,
                source_absolute_errors_um=list(self._goal_errors),progress_threshold_um=progress_threshold),
            correction_threshold_log=margin,measurement_window_s=duration,
            first_prediction_end_s=measured_end+10.,model_version=self.adapter.model['version'],
            execute=False,control_authorized=False)

    def _allowed(self, flows: Sequence[float]) -> bool:
        return self.domain.contains(flows) and self.adapter.supports(flows)

    def initialize_baseline(self, window: dict, flows: Sequence[float]) -> None:
        if self.history.records or not self._allowed(flows):
            raise ValueError('fresh supported differentiated baseline required')
        values, _ = _window(window, flows, require_steady_cv=not self.use_mean_baseline)
        if not np.allclose(flows, [self.anchor.q1, self.anchor.q2], rtol=0., atol=1e-7):
            raise ValueError('fresh anchor and actual baseline flows differ')
        self.baseline_output = float(values.mean())
        self._baseline_px = self.anchor.length_for_target(self.baseline_output)
        self.baseline_completed_at = float(window['periods'][-1]['window_end'])
        self.last_observation_end = self.baseline_completed_at
        self.history.commit(AppliedInput('baseline', self.baseline_completed_at, *flows))

    def _sequence(self) -> RecordedSequence:
        records = list(self.history.records)
        return RecordedSequence(self.experiment_id, self.adapter.model['chip_id'], self.experiment_id,
            self.adapter.domain, self.adapter.model['quality_scope'], (10.,), (None,),
            (records[0].q1, records[0].q2), tuple(dict(
                at_s=r.committed_at_s-self.baseline_completed_at, flow=[r.q1, r.q2]) for r in records[1:]),
            self._baseline_px, 0., {'frozen-private-model': self.adapter.model['version']})

    def _actions(self, current: np.ndarray) -> list[list[float]]:
        step = self.config.max_flow_change_per_cycle
        points = self.adapter.points
        axes = [np.unique(np.r_[current[i], np.linspace(max(points[:, i].min(), current[i]-step),
                min(points[:, i].max(), current[i]+step), 9)]) for i in range(2)]
        raw = [current, *[np.array([a, b]) for a in axes[0] for b in axes[1]]]
        # Include moves along a slanted one-dimensional private hull.
        raw.extend(current+(p-current)*min(1., step/max(np.max(abs(p-current)), 1e-9)) for p in points)
        actions = []
        for action in raw:
            if self.actuation_profiles is not None:
                action = np.asarray(preview_encoded(action, self.actuation_profiles))
            if self._allowed(action) and np.max(abs(action-current)) <= step+1e-7:
                actions.append(action.tolist())
        return np.unique(actions, axis=0).tolist() if actions else [current.tolist()]

    def update_input(self, item: PIDInput) -> PIDCommand:
        return self._freeze(item, 'source measurement window required')

    def _freeze(self, item: PIDInput, reason: str) -> PIDCommand:
        return PIDCommand(item.current_q1, item.current_q2, 0., 0., True, not item.pump_communication_ok, reason,
                          control_mode='DIFFERENTIATED_MPC', control_owner='PRIVATE_CHIP_MPC', frame_id=item.frame_id)

    def propose_at(self, item: PIDInput, *, window_start: float, window_end: float,
                   decision_at: float) -> tuple[DifferentiatedMPCController, PIDCommand]:
        candidate = copy.deepcopy(self)
        return candidate, candidate._propose(item, window_start, window_end, decision_at)

    def _propose(self, item: PIDInput, start: float, end: float, now: float) -> PIDCommand:
        reason = self._validate_input(item)
        if reason or not item.system_running:
            return self._freeze(item, reason or 'system is not running')
        if (self.baseline_completed_at is None or self._proposal is not None
                or not all(math.isfinite(x) for x in [start, end, now]) or not 0 < end-start <= 10.
                or start < self.last_observation_end-1e-7 or now < end or now-end > 10.
                or (self._last_frame_id is not None and item.frame_id <= self._last_frame_id)
                or len(self.history.records) >= 128):
            return self._freeze(item, 'stale, pending or incomplete source/transaction history')
        actual = np.array([item.current_q1, item.current_q2])
        previous = self.history.records[-1]
        if (not np.allclose(actual, [previous.q1, previous.q2], rtol=0., atol=1e-6)
                or start < previous.committed_at_s+self.settings.restart_exclusion_s):
            return self._freeze(item, 'unverified flows or restart-contaminated source window')
        sequence = self._sequence()
        elapsed = now-self.baseline_completed_at
        measured = self.anchor.length_for_target(item.current_diameter_um)
        measured_end = end-self.baseline_completed_at
        # Keep the measured source window at its real timestamp, then carry
        # only the model increment to decision time. No future labels are used.
        at_end = dd.predict(self.adapter.model, sequence, measured_end, known_through_s=elapsed, window_s=end-start)
        at_now = dd.predict(self.adapter.model, sequence, elapsed, known_through_s=elapsed, window_s=end-start)
        if not at_end['model_supported'] or not at_now['model_supported']:
            return self._freeze(item,'unsupported current private history')
        measured *= at_now['predicted_length_px']/at_end['predicted_length_px']
        if self.priority_control:
            result = self._priority_result(item,sequence,elapsed,measured_end,end-start,measured,at_now,actual)
        else:
            result = dd.propose(self.adapter.model, self.adapter.validation, sequence, now_s=elapsed,
                measured_length_px=measured, target_length_px=self.anchor.length_for_target(item.target_diameter_um),
                candidates=self._actions(actual), max_step_ul_min=self.config.max_flow_change_per_cycle,
                window_s=end-start, source_end_s=measured_end)
        self.last_proposal = result
        self.last_observation_end = end
        self._last_frame_id = item.frame_id
        selected = result['selected']
        if selected is None:
            return self._freeze(item, 'no supported differentiated action; additional excitation required')
        flows = selected['flow']
        changed = np.max(abs(np.asarray(flows)-actual)) > 1e-7
        if changed:
            self._proposal = dict(flows=flows, decision_at=now, before=actual.tolist())
        return PIDCommand(*flows, item.target_diameter_um-item.current_diameter_um,
            float(np.linalg.norm(np.asarray(flows)-actual)), False, False,
            'privately differentiated MPC action' if changed else 'private forecast selects hold',
            control_mode='DIFFERENTIATED_MPC', control_owner='PRIVATE_CHIP_MPC', frame_id=item.frame_id,
            mpc_prediction_um=tuple(self.anchor.diameter(v) for v in selected['predicted_lengths_px']),
            mpc_horizon_s=10.*result['horizon_steps'])

    def commit_applied(self, transaction_id: str, completed_at: float, actual: Sequence[float]) -> None:
        pending = self._proposal
        if (pending is None or not math.isfinite(completed_at) or completed_at < pending['decision_at']
                or not self._allowed(actual) or np.max(abs(np.asarray(actual)-pending['flows'])) > .5
                or np.max(abs(np.asarray(actual)-pending['before'])) > self.config.max_flow_change_per_cycle+1e-7):
            raise ValueError('successful in-domain differentiated transaction readback required')
        self.history.commit(AppliedInput(transaction_id, completed_at, *actual))
        self._proposal = None
        self._goal_residuals.clear()
        self._goal_errors.clear()

    @property
    def evidence(self) -> dict:
        return dict(controller='privately_differentiated_mpc', model_library=self.adapter.library_lineage,
            experiment_id=self.experiment_id, model_source=self.model_source,
            baseline_completed_at=self.baseline_completed_at, applied_commands=max(0,len(self.history.records)-1),
            awaiting_transaction=self._proposal is not None, last_proposal=self.last_proposal,
            priority_control=dict(enabled=self.priority_control,nominal_goal_version=self.nominal_goal_version,
                activation=self.priority_activation,
                nominal_target_plans=self.nominal_target_plans,feedback_goal_corrections=self.feedback_goal_corrections,
                goal=copy.deepcopy(self._nominal_goal),
                priorities=list(PRIVATE_GOAL_PRIORITIES)),
            shared_hull_limits_private_control=False, formal_mpc_qualified=False,
            prediction_source='frozen private absolute-log-flow dynamic model; source-window offset correction')
