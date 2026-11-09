"""Experimental historical target prediction plus bounded PI error correction."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from .commissioning_mpc import HistoricalCommissioningMPCController
from .models import PIDCommand, PIDInput
from .settled_response import assess_settled_response


@dataclass(frozen=True)
class PredictionFeedbackSettings:
    prediction_fraction: float = .05
    feedback_kp: float = .1  # uL/min per um along the local gradient direction
    feedback_ki: float = .005  # uL/min per (um*s)
    integral_limit: float = 1.
    mismatch_limit_um: float = 2.

    def __post_init__(self) -> None:
        values = (self.prediction_fraction, self.feedback_kp, self.feedback_ki,
                  self.integral_limit, self.mismatch_limit_um)
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("finite nonnegative prediction/feedback settings required")
        if self.prediction_fraction > 1 or self.mismatch_limit_um <= 0:
            raise ValueError("prediction fraction<=1 and positive mismatch limit required")


class HistoricalPredictionFeedbackController(HistoricalCommissioningMPCController):
    """Uses the existing experimental envelope and speculative commit contract.

    Global model inversion supplies an absolute target workpoint, approached
    gradually. PI acts on the new measured error, with model-derived direction.
    Neither the model direction nor physical accuracy is certified by this class.
    """

    def __init__(self, *args, feedback_settings=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.feedback_settings = feedback_settings or PredictionFeedbackSettings()
        self.feedback_integral = np.zeros(2)
        self.prediction_weight = 1.
        self._predicted_target = None
        self._target_revision = None
        self._target_suggestion: dict = {}
        self.last_components: dict = {}
        self.last_response: dict = {}

    @property
    def evidence(self) -> dict:
        return dict(super().evidence, controller="historical_prediction_feedback",
                    feedback_direction_source="historical_local_gradient_unvalidated",
                    prediction_weight=self.prediction_weight,
                    last_response=dict(self.last_response),
                    last_components=dict(self.last_components))

    def reset(self) -> None:
        super().reset()
        self.feedback_integral = np.zeros(2)
        self.prediction_weight = 1.
        self._predicted_target = None
        self._target_revision = None
        self._target_suggestion = {}
        self.last_components = {}
        self.last_response = {}

    def observe_settled_response(self, before, after, before_flows, after_flows,
                                 *, transaction_started, transaction_completed,
                                 not_before) -> dict:
        """Update the measured offset, never identify two gains from one mixed step.

        Called only after verified readback and new settled source windows. A
        weak response still supplies an absolute measurement at the new point;
        it does not establish the sign of either channel's physical gain.
        """
        if self.last_response and transaction_completed <= self.last_response['transaction_completed_monotonic']:
            raise ValueError('repeated or regressed response transaction')
        evidence = assess_settled_response(before, after, before_flows, after_flows,
            transaction_started=transaction_started, transaction_completed=transaction_completed,
            not_before=not_before)
        self.adapter._anchor(replace(self.anchor, q1=after_flows[0], q2=after_flows[1]))
        old_before = self.steady_diameter(np.asarray(before_flows, float))
        old_after = self.steady_diameter(np.asarray(after_flows, float))
        updated = replace(self.anchor, q1=float(after_flows[0]), q2=float(after_flows[1]),
            length_px=float(after['mean_length_px']),
            source='same-session verified transaction and six fresh settled response periods')
        evidence.update(predicted_delta_um=old_after-old_before,
            response_prediction_error_um=evidence['observed_delta_um']-(old_after-old_before),
            previous_absolute_prediction_um=old_after,
            updated_anchor_diameter_um=updated.diameter(updated.length_px),
            anchor_updated=True, gains_updated=False, timing_updated=False,
            formal_mpc_qualified=False)
        # Commit only after all evidence and the new anchor have validated.
        self.anchor = updated
        self.last_response = evidence
        self._target_revision = None
        self._predicted_target = None
        self._target_suggestion = {}
        self.feedback_integral[:] = 0.
        return dict(evidence)

    def _frozen(self, item: PIDInput, reason: str, mode: str = "PREDICTION_PI") -> PIDCommand:
        command = super()._frozen(item, reason, mode)
        command.control_mode = "PREDICTION_PI"
        command.control_owner = "PREDICTION_PI_COMMISSIONING"
        return command

    def update_input(self, item: PIDInput) -> PIDCommand:
        reason = self._validate_input(item)
        if reason or not item.system_running or not math.isfinite(item.dt):
            return self._frozen(item, reason or "running system and finite dt required")
        if item.frame_id <= 0 or (self._last_frame_id is not None and item.frame_id <= self._last_frame_id):
            return self._frozen(item, "stale or regressed frame_id")
        if not math.isfinite(item.measurement_noise_est) or item.measurement_noise_est < 0:
            return self._frozen(item, "invalid measurement CV")
        flow = np.array([item.current_q1, item.current_q2], float)
        cfg, settings = self.config, self.feedback_settings
        lower = np.maximum([cfg.q1_min, cfg.q2_min], self.adapter.points.min(axis=0))
        upper = np.minimum([cfg.q1_max, cfg.q2_max], self.adapter.points.max(axis=0))
        if (not self.adapter.supports(flow) or np.any(flow < lower) or np.any(flow > upper)
                or sum(flow) > cfg.total_flow_max or flow[0]-flow[1] < cfg.min_q1_q2_gap):
            return self._frozen(item, "flow outside experimental envelope")
        error = float(item.target_diameter_um-item.current_diameter_um)
        if abs(error) <= cfg.diameter_deadband:
            self._last_frame_id = item.frame_id
            self.feedback_integral *= cfg.integral_decay_in_deadband
            return PIDCommand(*flow, error, 0., False, False, "target inside deadband; hold",
                              control_mode="PREDICTION_PI", control_owner="PREDICTION_PI_COMMISSIONING")
        try:
            if self._target_revision != item.target_diameter_um:
                suggestion = self.adapter.suggest_target(self.anchor, item.target_diameter_um)
                self._predicted_target = np.array([suggestion['q1'], suggestion['q2']])
                self._target_suggestion = suggestion
                self._target_revision = item.target_diameter_um
            nominal = self.steady_diameter(flow)
            residual = float(item.current_diameter_um)-nominal
            # A poor current-domain match reduces model authority, never grows it.
            self.prediction_weight = min(self.prediction_weight,
                min(1., settings.mismatch_limit_um/max(abs(residual), 1e-9)))
            gradient = self._gradient(flow)
            norm = float(np.linalg.norm(gradient))
            if not math.isfinite(norm) or norm < 1e-9:
                return self._frozen(item, "no finite feedback direction")
            direction = gradient/norm
            horizon = min(item.dt, self.sample_period_s,
                          item.integration_dt if item.integration_dt is not None else item.dt)
            integral = np.clip(self.feedback_integral + settings.feedback_ki*error*horizon*direction,
                               -settings.integral_limit, settings.integral_limit)
            feedback = settings.feedback_kp*error*direction + integral
            predicted = settings.prediction_fraction*self.prediction_weight*(self._predicted_target-flow)
            prediction_reason = 'reachable absolute historical target workpoint'
            if abs(self._target_suggestion['model_residual_um']) > cfg.diameter_deadband:
                predicted[:] = 0.
                prediction_reason = 'target outside historical model reach; feedback only'
            elif np.dot(predicted, feedback) < 0.:
                predicted[:] = 0.
                prediction_reason = 'historical target move opposes local feedback; feedback only'
            desired = flow + predicted + feedback
            lower = np.maximum(lower, flow-cfg.max_flow_change_per_cycle)
            upper = np.minimum(upper, flow+cfg.max_flow_change_per_cycle)
            matrix = np.vstack(([1., -2.], [1., -1.], [1., 1.], self._domain_a))
            constraint = LinearConstraint(matrix,
                np.r_[0., cfg.min_q1_q2_gap, -np.inf, self._domain_low],
                np.r_[np.inf, np.inf, cfg.total_flow_max, self._domain_high])
            result = minimize(lambda q: float(np.sum((q-desired)**2)), flow,
                jac=lambda q: 2*(q-desired), bounds=Bounds(lower, upper), constraints=[constraint],
                method="SLSQP", options={"maxiter":100,"ftol":1e-10})
            q = np.asarray(result.x)
            if (not result.success or not np.isfinite(q).all() or not self.adapter.supports(q)
                    or np.any(q < lower-1e-8) or np.any(q > upper+1e-8)
                    or q[0] < 2*q[1]-1e-8 or q.sum() > cfg.total_flow_max+1e-8):
                return self._frozen(item, "prediction/feedback allocation failed")
            # Hull/box projection can reverse the intended output direction.
            # Check the exact nonlinear model after allocation, not just the PI
            # vector before constraints. This is a model check, not a guarantee
            # of physical improvement or a reason to drop experimental data.
            predicted_delta = self.steady_diameter(q)-nominal
            if error*predicted_delta < -1e-8:
                q = flow.copy()
                prediction_reason += '; constrained move worsens model error; hold'
            saturated = not np.allclose(q, desired, atol=1e-7)
            if not saturated:
                self.feedback_integral = integral
            self._last_frame_id = item.frame_id
            self.last_components = dict(absolute_model_workpoint=self._predicted_target.tolist(),
                prediction_increment=predicted.tolist(), feedback_increment=feedback.tolist(),
                integral_committed=not saturated, model_residual_um=residual,
                prediction_weight=self.prediction_weight, actual_requested_flows=q.tolist(),
                target_model_residual_um=self._target_suggestion['model_residual_um'],
                prediction_reason=prediction_reason,
                allocated_model_delta_um=self.steady_diameter(q)-nominal)
            return PIDCommand(float(q[0]), float(q[1]), error, float(np.linalg.norm(q-flow)),
                False, False, ("no beneficial feasible model-supported correction; hold"
                    if np.linalg.norm(q-flow)<1e-7 else "experimental prediction plus measured-error PI correction"),
                control_mode="PREDICTION_PI", control_owner="PREDICTION_PI_COMMISSIONING",
                frame_id=item.frame_id, actuator_saturated=saturated,
                target_feedforward_active=bool(np.linalg.norm(predicted)>1e-9),
                target_feedforward_reason=prediction_reason,
                kp=settings.feedback_kp, ki=settings.feedback_ki,
                p_term=settings.feedback_kp*error, i_term=float(np.dot(integral, direction)),
                pid_output=float(np.dot(feedback, direction)),
                q1_output_gain=float(direction[0]), q2_output_gain=float(direction[1]),
                requested_output=float(np.dot(desired-flow, direction)),
                realized_output=float(np.dot(q-flow, direction)),
                mpc_model_residual_um=residual)
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as exc:
            return self._frozen(item, f"prediction/feedback numerical failure: {exc}")
