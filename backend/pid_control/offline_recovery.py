"""Bounded diagnostic recovery for offline MPC studies; no hardware entry point."""
from __future__ import annotations

from collections import deque
import copy
from dataclasses import asdict, dataclass, replace
import math

import numpy as np

from .adaptive_predictive import AdaptivePredictiveMPC
from .historical_adapter import HistoricalResponseAdapter
from .input_history import AppliedInput, CommittedInputHistory
from .model_observer import OutputModelObserver
from .models import PIDCommand
from .response_path import ObservedResponsePath


@dataclass(frozen=True)
class RecoverySettings:
    deadline_s: float = 1800.0
    node_duration_s: float = 180.0
    maximum_episode_s: float = 420.0
    maximum_volume_ul: float = 650.0
    post_diagnostic_reserve_s: float = 180.0
    corner_fraction: float = 0.02
    steady_range_um: float = 0.3
    response_floor_um: float = 0.3
    validation_error_um: float = 0.5

    def __post_init__(self) -> None:
        if (not all(not isinstance(v, bool) and math.isfinite(v) and v > 0 for v in asdict(self).values())
                or not 120 <= self.node_duration_s <= 300
                or not 2 * self.node_duration_s <= self.maximum_episode_s <= 900
                or not 0 < self.corner_fraction <= 0.05
                or self.deadline_s <= self.maximum_episode_s + self.post_diagnostic_reserve_s):
            raise ValueError("finite bounded offline diagnostic budgets required")


class _LineAdapter(HistoricalResponseAdapter):
    def support_constraints(self):
        axis = self.axes[:, 0] / self.scale
        normal = np.array([-axis[1], axis[0]])
        values = self.points @ axis
        return (np.vstack((axis, normal)),
                np.array([values.min(), self.center @ normal]),
                np.array([values.max(), self.center @ normal]))


class OfflineRecoveryMPC(AdaptivePredictiveMPC):
    """Detect a stationary corner stall, test one axis, validate, then run MPC.

    Diagnostic commands belong to an explicit finite experiment, not to a PID
    correction. Only committed actions start a node. One episode is permitted;
    the learned path never grants independent two-channel identification.
    """

    def __init__(self, *args, offline_only: bool, recovery_settings=None, **kwargs):
        if offline_only is not True or kwargs.get("actuation_profiles") is not None:
            raise ValueError("diagnostic recovery is restricted to offline simulation")
        self.recovery_settings = recovery_settings or RecoverySettings()
        if not isinstance(self.recovery_settings, RecoverySettings):
            raise ValueError("explicit offline recovery settings required")
        self.recovery_phase = "tracking"
        self.recovery_events: deque[dict] = deque(maxlen=24)
        self._steady_rows: deque[dict] = deque(maxlen=6)
        self._local_line = None
        self._pending_probe = None
        self._node_committed_at = None
        self._episode_at = None
        self._episode_last_end = None
        self._diagnostic_volume = 0.0
        self._probe_commits = 0
        super().__init__(*args, **kwargs)
        if self.target_relative_tolerance is None:
            raise ValueError("offline recovery requires an explicit relative target band")
        self._recovery_original = (copy.deepcopy(self.adapter), copy.deepcopy(self.anchor),
                                   self.enforce_model_support, self.global_workpoint_search)

    def reset(self):
        if hasattr(self, "_recovery_original"):
            self.adapter, self.anchor, self.enforce_model_support, self.global_workpoint_search = copy.deepcopy(
                self._recovery_original)
            self.response_path = None
        self._local_line = None
        self.recovery_phase = "tracking"
        self.recovery_events.clear()
        self._steady_rows.clear()
        self._pending_probe = None
        self._node_committed_at = self._episode_at = self._episode_last_end = None
        self._diagnostic_volume = 0.0
        self._probe_commits = 0
        super().reset()

    @property
    def evidence(self):
        result = dict(super().evidence, diagnostic_recovery=dict(
            settings=asdict(self.recovery_settings), phase=self.recovery_phase,
            events=list(self.recovery_events), diagnostic_volume_ul=self._diagnostic_volume,
            diagnostic_transactions=self._probe_commits,
            one_episode_only=True, independent_channel_gains_identified=False,
            local_model=self._local_line, offline_only=True, formal_mpc_qualified=False))
        if self._local_line is not None:
            result["static_predictor_kind"] = "validated_scalar_flow_path"
            result["parameter_learning"]["original_scalar_learning_suspended"] = True
        return result

    def static_diameter(self, flows):
        if self._local_line is None:
            return super().static_diameter(flows)
        line = self._local_line
        return float(line["origin_mean_um"] + line["slope_um_per_ul_min"] *
                     (np.asarray(flows)[line["axis"]] - line["origin"][line["axis"]]))

    def static_gradient(self, flows):
        if self._local_line is None:
            return super().static_gradient(flows)
        gradient = np.zeros(2)
        gradient[self._local_line["axis"]] = self._local_line["slope_um_per_ul_min"]
        return gradient

    def _update_model_parameters(self, item, start, end, now):
        if self._local_line is None and self.recovery_phase == "tracking":
            return super()._update_model_parameters(item, start, end, now)
        self.last_parameter_diagnostic = dict(status="frozen_during_diagnostic_or_local_path")

    def _event(self, kind, now, **values):
        self.recovery_events.append(dict(kind=kind, at_s=now, **values))

    def _recent_steady(self, flow):
        rows = list(self._steady_rows)
        if len(rows) != 6:
            return None
        if any(not np.allclose(row["flows"], flow, rtol=0.0, atol=1e-7) for row in rows):
            return None
        if any(abs(a["end"] - b["start"]) > 1e-7 for a, b in zip(rows, rows[1:])):
            return None
        values = np.array([row["mean"] for row in rows])
        if np.ptp(values) > self.recovery_settings.steady_range_um:
            return None
        return dict(mean=float(np.mean(values)), rows=rows,
                    range_um=float(np.ptp(values)), flow=list(map(float, flow)))

    def _diagnostic_command(self, item, flow, now, reason, *, pending=None):
        self._pending_probe = pending
        self._pending_flow = tuple(flow)
        self._proposal = None if pending is None else dict(flows=np.asarray(flow), decision_at=now)
        self.last_plan = tuple(tuple(flow) for _ in range(self.settings.horizon))
        return PIDCommand(*map(float, flow), item.target_diameter_um - item.current_diameter_um,
                          0.0, False, False, reason, control_mode="OFFLINE_DIAGNOSTIC",
                          control_owner="BOUNDED_EXPERIMENT_DESIGN", frame_id=item.frame_id)

    def _abort(self, item, now, reason):
        self._event("rejected", now, reason=reason)
        self.recovery_phase = "rejected"
        # Return at most one allowed step; subsequent production moves are MPC's.
        flow = np.array([item.current_q1, item.current_q2])
        restored = flow + np.clip(np.asarray(self._origin["flow"]) - flow,
                                  -self.domain.max_step, self.domain.max_step)
        if self._probe_commits < 3 and self._flow_allowed(restored) and np.max(abs(restored - flow)) > 0.01:
            return self._diagnostic_command(item, restored, now, "diagnostic rejected: return one verified step",
                                            pending="return")
        return self._diagnostic_command(item, flow, now, "diagnostic rejected: retain current flow")

    def _select_probe(self, flow):
        # Finite sign hypotheses disagree most along an informative feasible
        # axis. Normalize by the declared node time and commanded liquid cost.
        choices = []
        gradient = self.static_gradient(flow)
        for axis in range(2):
            for sign in (-1, 1):
                proposed = np.array(flow, copy=True)
                proposed[axis] += sign * self.domain.max_step
                validation = flow + 2 * (proposed - flow)
                if not self._flow_allowed(proposed) or not self._flow_allowed(validation):
                    continue
                change = self.static_diameter(proposed) - self.static_diameter(flow)
                spread = 4 * (gradient[axis] * (proposed[axis] - flow[axis])) ** 2
                cost = self.recovery_settings.node_duration_s * (1 + proposed.sum() / 60.0)
                choices.append((spread / cost, axis, proposed, validation, change))
        return max(choices, key=lambda value: value[0]) if choices else None

    def _start_if_stalled(self, item, now, command):
        flow = np.array([item.current_q1, item.current_q2])
        settings = self.recovery_settings
        span = self.domain.upper - self.domain.lower
        corner = np.minimum(abs(flow - self.domain.lower), abs(flow - self.domain.upper))
        if (np.any(corner > settings.corner_fraction * span)
                or max(abs(np.array([command.q1, command.q2]) - flow)) > 0.01
                or now - self.history.records[-1].committed_at_s < settings.node_duration_s):
            return None
        steady = self._recent_steady(flow)
        if steady is None:
            return None
        tolerance = item.target_diameter_um * self.target_relative_tolerance
        if not all(abs(row["mean"] - item.target_diameter_um) > tolerance for row in steady["rows"]):
            return None
        if settings.deadline_s - now < settings.maximum_episode_s + settings.post_diagnostic_reserve_s:
            return None
        choice = self._select_probe(flow)
        if choice is None:
            return None
        _, axis, first, second, nominal_change = choice
        reserved = settings.node_duration_s * (first.sum() + second.sum()) / 60.0
        if reserved > settings.maximum_volume_ul:
            return None
        self._origin = steady
        self._axis = axis
        self._first_flow, self._second_flow = first, second
        self._nominal_change = float(nominal_change)
        self._target_at_episode = item.target_diameter_um
        self._episode_at = now
        self._episode_last_end = now
        self.recovery_phase = "pending_probe"
        self._event("stall_detected", now, reference=steady, probe=first.tolist(),
                    validation=second.tolist(), nominal_probe_change_um=float(nominal_change))
        return self._diagnostic_command(item, first, now, "stationary out-of-band corner: identify one axis",
                                        pending="probe")

    def commit_applied(self, transaction_id, completed_at, actual):
        pending = self._pending_probe
        if pending is not None:
            expected = self._proposal["flows"] if self._proposal is not None else None
            if expected is None or not np.allclose(actual, expected, rtol=0.0, atol=1e-7):
                raise ValueError("diagnostic node requires the exact verified offline command")
        super().commit_applied(transaction_id, completed_at, actual)
        if pending is not None:
            self._probe_commits += 1
            self._event("diagnostic_committed", completed_at, transaction_id=str(transaction_id),
                        node=pending, flow=list(map(float, actual)))
            self._pending_probe = None
            self._steady_rows.clear()
            if pending != "return":
                self._node_committed_at = completed_at
                self.recovery_phase = pending

    def _adopt_line(self, item, now, steady):
        origin = np.asarray(self._origin["flow"])
        offset = self._second_flow - origin
        self._local_line = dict(origin=origin.tolist(), origin_mean_um=self._origin["mean"],
                               axis=self._axis, slope_um_per_ul_min=self._slope,
                               fitted_at_s=self._fit_at, validated_at_s=now,
                               support=[origin.tolist(), self._first_flow.tolist(), self._second_flow.tolist()])
        self.response_path = ObservedResponsePath(tuple(origin), tuple(offset),
                                                 self._slope * offset[self._axis], (0.0, 1.0), 0.01,
                                                 f"offline-diagnostic:{self.experiment_id}:{self._fit_at}")
        self.adapter = _LineAdapter(dict(output_unit="candidate_axial_strip_px", quadratic=False,
                                         coefficients=[0.0, 0.0], tau_s=self.adapter.tau,
                                         delay_s=self.adapter.delay), self._local_line["support"], self.adapter.domain)
        self.enforce_model_support = True
        self.global_workpoint_search = False
        self._workpoint_grid = None
        # Rebase only after a held, fresh validation node. The benchmark's
        # transaction ledger and costs retain the entire pre-rebase history.
        self.anchor = replace(self.anchor, q1=item.current_q1, q2=item.current_q2,
                              length_px=self.anchor.length_for_target(steady["mean"]))
        self.history = CommittedInputHistory(128)
        # Virtual period means do not provide camera frame/source metadata.
        # Record an offline state rebase, never fabricate a qualified live window.
        self.history.commit(AppliedInput("offline-local-reference", steady["rows"][0]["start"],
                                         item.current_q1, item.current_q2))
        self.baseline_output = steady["mean"]
        self.baseline_completed_at = end = steady["rows"][-1]["end"]
        self.model_observer = OutputModelObserver(self.model_observer.settings)
        self.integral_bias = self.filtered_innovation = 0.0
        self.parameter_version += 1
        self.recovery_phase = "validated_local_mpc"
        self._event("model_adopted", now, slope_um_per_ul_min=self._slope,
                    validation_prediction_um=self._validation_prediction, validation_mean_um=steady["mean"],
                    training_source_end_s=self._fit_at, validation_source_start_s=steady["rows"][0]["start"],
                    one_dimensional_support_only=True, offline_rebase_at_s=end)

    def _update_at(self, item, start, end, now):
        command = super()._update_at(item, start, end, now)
        if command.freeze_feedback or command.suggested_stop:
            return command
        if self._pending_probe is not None:
            if (item.target_diameter_um != self._target_at_episode
                    or now - self._episode_at > self.recovery_settings.maximum_episode_s
                    or now > self.recovery_settings.deadline_s - self.recovery_settings.post_diagnostic_reserve_s):
                self._pending_probe = None
                return self._abort(item, now, "unconfirmed diagnostic expired or target changed")
            return self._diagnostic_command(item, self._pending_flow, now,
                                            "awaiting confirmed diagnostic node", pending=self._pending_probe)
        if self._steady_rows and abs(start - self._steady_rows[-1]["end"]) > 1e-7:
            self._steady_rows.clear()
        self._steady_rows.append(dict(start=start, end=end, mean=float(item.current_diameter_um),
                                      flows=[item.current_q1, item.current_q2], cv=item.measurement_noise_est))
        if self.recovery_phase == "tracking":
            return self._start_if_stalled(item, now, command) or command
        if self.recovery_phase not in {"probe", "validation", "pending_probe"}:
            return command
        flow = np.array([item.current_q1, item.current_q2])
        if self._episode_last_end is not None:
            self._diagnostic_volume += max(0.0, end - self._episode_last_end) * flow.sum() / 60.0
        self._episode_last_end = end
        settings = self.recovery_settings
        if (item.target_diameter_um != self._target_at_episode
                or now - self._episode_at > settings.maximum_episode_s
                or self._diagnostic_volume > settings.maximum_volume_ul
                or now > settings.deadline_s - settings.post_diagnostic_reserve_s):
            return self._abort(item, now, "diagnostic budget, deadline or target changed")
        if self.recovery_phase == "pending_probe":
            return self._diagnostic_command(item, self._first_flow, now, "awaiting confirmed diagnostic node", pending="probe")
        steady = self._recent_steady(flow)
        if self._node_committed_at is None or now - self._node_committed_at < settings.node_duration_s or steady is None:
            return self._diagnostic_command(item, flow, now, "observe complete diagnostic response")
        if self.recovery_phase == "probe":
            delta = steady["mean"] - self._origin["mean"]
            resolution = max(settings.response_floor_um, 2 * (steady["range_um"] + self._origin["range_um"]))
            if abs(delta) <= resolution or delta * self._nominal_change >= 0:
                return self._abort(item, now, "no resolved reversal of the tested action direction")
            self._slope = delta / (self._first_flow[self._axis] - self._origin["flow"][self._axis])
            self._fit_at = now
            self._validation_prediction = self._origin["mean"] + self._slope * (
                self._second_flow[self._axis] - self._origin["flow"][self._axis])
            self._event("candidate_frozen", now, slope_um_per_ul_min=self._slope,
                        validation_prediction_um=self._validation_prediction, response_resolution_um=resolution)
            return self._diagnostic_command(item, self._second_flow, now, "validate a distinct held-out diagnostic node",
                                            pending="validation")
        error = abs(steady["mean"] - self._validation_prediction)
        if error > settings.validation_error_um:
            return self._abort(item, now, "held-out action prediction failed")
        self._adopt_line(item, now, steady)
        return self._diagnostic_command(item, flow, now, "local model validated; next production action belongs to MPC")
