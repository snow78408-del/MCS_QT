"""Quantized restart-aware campaign control with shared five-arm supervision."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Sequence

import numpy as np

from ..pid_control.restart_response import RestartResidualModel
from ..vision.plug_geometry import plug_length_px_from_equivalent_diameter
from .chapter3_controllers import CalibratedPIController
from .chapter3_runtime import encoded_flow
from .decoupled_controller import TargetAuthority
from .models import FlowPair, PumpTransactionRecord, WindowObservation
from .protocols import ControllerAction
from .tier1_supervision import FaultTolerantSupervisoryGate, GateDecision, Tier1Metrology

ARMS = ("open_loop", "discrete_pi", "standard_mpc", "no_prior_mpc", "proposed")


@dataclass(frozen=True, slots=True)
class Tier1Settings:
    period_s: float = 10.0
    response_wait_s: float = 20.0
    transaction_s: float = 5.0
    transaction_deadline_s: float = 10.0
    response_tau_s: float = 19.0
    liquid_onset_s: float = 5.0
    horizon_windows: int = 6
    tolerance_um: float = 1.0
    max_step_ul_min: float = 22.0
    persistent_windows: int = 2
    filament_windows: int = 2
    min_coverage: float = .9
    quality_floor: float = .40
    transaction_weight: float = .55
    oil_weight: float = .06
    observer_process_variance: float = .004
    observer_gain_process_variance: float = .09
    observer_measurement_variance: float = .08
    observer_anchor_variance: float = .025
    observer_transient_scale_um: float = 4.0
    observer_settled_fraction: float = .88
    observer_k_min: float = .20
    observer_k_max: float = .75
    bias_limit_um: float = 7.0
    gain_bounds: tuple[float, float] = (-38.0, -1.0)
    tracking_weight: float = 1.0
    terminal_weight: float = 2.0
    uncertainty_weight: float = .04
    immediate_nominal_on_target_change: bool = False

    @classmethod
    def fast_live(
        cls,
        *,
        period_s: float = 3.0,
        response_wait_s: float = 12.0,
        horizon_s: float = 60.0,
        tolerance_um: float = 1.0,
        min_coverage: float = .75,
        immediate_nominal: bool = True,
    ) -> Tier1Settings:
        """Short-period live settings preserving the 60 s physical MPC horizon."""
        if not (math.isfinite(period_s) and period_s >= 1.5
                and math.isfinite(response_wait_s) and response_wait_s >= 8.0
                and math.isfinite(horizon_s) and horizon_s >= 30.0):
            raise ValueError("fast_live requires period_s >= 1.5, response_wait_s >= 8.0, horizon_s >= 30.0")
        horizon_windows = max(6, int(round(horizon_s / period_s)))
        return cls(
            period_s=float(period_s),
            response_wait_s=float(response_wait_s),
            horizon_windows=horizon_windows,
            tolerance_um=float(tolerance_um),
            min_coverage=float(min_coverage),
            immediate_nominal_on_target_change=bool(immediate_nominal),
        )

    def __post_init__(self) -> None:
        if type(self.immediate_nominal_on_target_change) is not bool:
            raise ValueError("immediate_nominal_on_target_change must be boolean")
        numbers = tuple(
            v for k, v in asdict(self).items()
            if k != "immediate_nominal_on_target_change" and isinstance(v, (float, int))
        ) + self.gain_bounds
        if not all(math.isfinite(x) for x in numbers):
            raise ValueError("Finite controller settings required")
        if (min(self.period_s, self.response_wait_s, self.transaction_s, self.response_tau_s,
                self.tolerance_um, self.max_step_ul_min, self.bias_limit_um,
                self.observer_measurement_variance, self.observer_anchor_variance,
                self.observer_process_variance, self.observer_gain_process_variance) <= 0
                or self.transaction_s > self.transaction_deadline_s
                or min(self.transaction_weight, self.oil_weight, self.liquid_onset_s,
                       self.observer_transient_scale_um, self.tracking_weight, self.terminal_weight,
                       self.uncertainty_weight) < 0
                or not 0 < self.observer_settled_fraction < 1
                or not 0 < self.observer_k_min <= self.observer_k_max < 1
                or not self.gain_bounds[0] < self.gain_bounds[1] < 0
                or not 0 < self.min_coverage <= 1 or not 0 <= self.quality_floor <= .5
                or any(type(v) is not int or v < 1 for v in
                       (self.horizon_windows, self.persistent_windows, self.filament_windows))):
            raise ValueError("Invalid Tier 1 controller bounds")


@dataclass(frozen=True, slots=True)
class HistoricalPrior:
    log_length_slope: float
    slope_sd: float
    quality: tuple[float, ...]
    mean_diameters_um: tuple[float | None, ...] = ()
    donor_ids: tuple[str, ...] = ()
    slope_unit: str = "log_length_ratio"

    def __post_init__(self) -> None:
        if (self.slope_unit not in {"log_length_ratio", "diameter_um_per_log_flow_ratio"}
                or not math.isfinite(self.log_length_slope) or not math.isfinite(self.slope_sd) or self.slope_sd <= 0
                or any(not 0 <= x <= 1 for x in self.quality)
                or any(d is not None and (not math.isfinite(d) or d <= 0) for d in self.mean_diameters_um)
                or len(set(self.donor_ids)) != len(self.donor_ids)):
            raise ValueError("Invalid chip-level historical prior")


class BoundedBiasObserver:
    def __init__(self, settings: Tier1Settings) -> None:
        self.settings = settings
        self.bias = 0.0
        self.variance = 1.0
        self.updates = 0

    def update(self, innovation: float) -> float:
        if not math.isfinite(innovation):
            raise ValueError("Finite accepted innovation required")
        s = self.settings
        predicted = self.variance + s.observer_process_variance
        weight = float(np.clip(predicted / (predicted + s.observer_measurement_variance),
                               s.observer_k_min, s.observer_k_max))
        self.bias = float(np.clip(self.bias + weight * innovation, -s.bias_limit_um, s.bias_limit_um))
        # Joseph form preserves the covariance interpretation with a clipped gain.
        self.variance = (1.0 - weight)**2 * predicted + weight**2 * s.observer_measurement_variance
        self.updates += 1
        return weight


class JointAnchorObserver:
    """Projected two-state filter in [µm, µm / ln(phi)] coordinates."""

    def __init__(self, settings: Tier1Settings, slope: float, slope_sd: float, anchor_um: float) -> None:
        self.s = settings
        self.theta = np.array([0.0, slope], dtype=float)
        # The independent x=0 acquisition anchors the bias only. Do not count it again.
        self.covariance = np.diag([settings.observer_anchor_variance, slope_sd**2])
        self._process = np.diag([settings.observer_process_variance, settings.observer_gain_process_variance])
        self._low = np.array([-settings.bias_limit_um, settings.gain_bounds[0]])
        self._high = np.array([settings.bias_limit_um, settings.gain_bounds[1]])
        self.steady_points = {0.0: (anchor_um, None)}
        self.updates = 0

    @property
    def bias(self) -> float:
        return float(self.theta[0])

    @property
    def slope(self) -> float:
        return float(self.theta[1])

    def update(self, residual_um: float, x: float, progress: float, *,
               steady_x: float, time_s: float, anchored_value_um: float) -> dict:
        if not (all(math.isfinite(v) for v in (residual_um, x, progress, steady_x, time_s, anchored_value_um))
                and 0 <= progress <= 1):
            raise ValueError("Finite admitted joint observation required")
        s = self.s
        h = np.array([1.0, x])
        variance = s.observer_measurement_variance + (
            s.observer_transient_scale_um * max(0.0, s.observer_settled_fraction - progress)
        )**2
        predicted = self.covariance + self._process
        cross = predicted @ h
        gain = cross / (float(h @ cross) + variance)
        # Clip the scalar measurement-direction gain without rotating the Kalman vector.
        leverage = float(h @ gain)
        gain *= min(1.0, s.observer_k_max / leverage)
        leverage = float(h @ gain)
        innovation = residual_um - float(h @ self.theta)
        unconstrained = self.theta + gain * innovation
        self.theta = np.clip(unconstrained, self._low, self._high)
        projection = self.theta - unconstrained
        update = np.eye(2) - np.outer(gain, h)
        posterior = update @ predicted @ update.T + variance * np.outer(gain, gain)
        self.covariance = (posterior + posterior.T) / 2.0
        self.updates += 1
        if progress >= s.observer_settled_fraction:
            self.steady_points[steady_x] = (anchored_value_um, time_s)
        return dict(innovation_um=innovation, observer_gain=leverage, observer_joint_gain=gain.tolist(),
                    projection_delta=projection.tolist(), measurement_variance_um2=variance,
                    flow_progress=progress, steady_points=len(self.steady_points),
                    observer_covariance=self.covariance.tolist())


class PriorGuidedRestartMPCController:
    """CampaignController with one encoded first move and a constant-tail horizon."""

    def __init__(self, *, grid_flows: Sequence[FlowPair], authority: TargetAuthority,
                 prior: HistoricalPrior, restart_model: RestartResidualModel,
                 metrology: Tier1Metrology | None = None, settings: Tier1Settings | None = None,
                 arm: str = "proposed", pi_restart_compensation: bool = False,
                 ungated_occlusion_comparator: bool = False) -> None:
        if arm not in ARMS or (ungated_occlusion_comparator and arm != "standard_mpc"):
            raise ValueError("Unsupported arm or comparator")
        self.name = arm
        self.settings = settings or Tier1Settings()
        self.metrology = metrology or Tier1Metrology()
        self.restart_model = restart_model
        self.grid = tuple(encoded_flow(f) for f in grid_flows)
        if (len(self.grid) < 2 or len(set(self.grid)) != len(self.grid)
                or len({f.q2_ul_min for f in self.grid}) != 1 or len(prior.quality) != len(self.grid)
                or (prior.mean_diameters_um and len(prior.mean_diameters_um) != len(self.grid))):
            raise ValueError("Use a distinct fixed-Q2 TS grid and align the prior to its rows")
        self.authority = authority
        self._support = {encoded_flow(f) for f, _ in authority.safe_support}
        if not self._support or not self._support.issubset(self.grid):
            raise ValueError("Current-chip safe support must be a nonempty subset of the encoded grid")
        self._prior = prior
        self._quality = dict(zip(self.grid, prior.quality, strict=True))
        if arm == "no_prior_mpc":
            self._quality = dict.fromkeys(self.grid, .5)
        self._baseline_map = dict(zip(self.grid, prior.mean_diameters_um or (None,) * len(self.grid), strict=True))
        self._use_restart = arm in {"no_prior_mpc", "proposed"} or (arm == "discrete_pi" and pi_restart_compensation)
        self._ungated = ungated_occlusion_comparator
        self._gate = FaultTolerantSupervisoryGate(min_coverage=self.settings.min_coverage,
                                                   filament_windows=self.settings.filament_windows)
        self._pi: CalibratedPIController | None = None
        self.last_audit: dict = {}

    def reset(self, context: dict) -> None:
        s = self.settings
        row = context["baseline_flow"]
        self.anchor = encoded_flow(FlowPair(row["q1_ul_min"], row["q2_ul_min"]))
        self.anchor_um = float(context["baseline_um"])
        if self.anchor not in self._support or not math.isfinite(self.anchor_um) or self.anchor_um <= 0:
            raise ValueError("A finite, independently admitted baseline anchor is required")
        jacobian = 1.0
        if self._prior.slope_unit == "log_length_ratio":
            m = self.metrology
            length = plug_length_px_from_equivalent_diameter(self.anchor_um, m.height_um, m.width_um,
                                                            m.volume_correction_factor)
            jacobian = self.anchor_um * length / (3 * (length - m.width_um / 3))
        historical = self.name != "no_prior_mpc"
        gain = float(np.clip(self._prior.log_length_slope * jacobian if historical else -6.0, *s.gain_bounds))
        gain_sd = max(2.5, self._prior.slope_sd * jacobian) if historical else 14.0
        second = context.get("second_anchor")
        if second is not None:
            external_flow, diameter = second
            second_flow = encoded_flow(external_flow)
            log_flow_delta = self._x(second_flow)
            if (second_flow not in self._support or abs(log_flow_delta) < .05
                    or not math.isfinite(diameter) or diameter <= 0):
                raise ValueError("Second anchor requires a separated safe flow and positive diameter")
        self.observer = JointAnchorObserver(s, gain, gain_sd, self.anchor_um)
        if second is not None:
            self.observer.update(diameter - self.anchor_um, log_flow_delta, 1.0, steady_x=log_flow_delta,
                                 time_s=0.0, anchored_value_um=diameter)
            self.observer.updates = 0
        self.initial_gain = self.observer.slope
        self._failed: set[FlowPair] = set()
        self._gate.reset()
        self._last_key: tuple[int, int] | None = None
        self._last_window_end = -math.inf
        self._error_sign = self._error_windows = 0
        self._nominal_step_pending = False
        self._target = None
        self._exploring = False
        self._last_readback: FlowPair | None = None
        self.last_audit = {}
        self.set_target(float(context["protocol"]["target_diameter_um"]))
        if self.name == "discrete_pi":
            local_gain = -.32  # Frozen nominal dD/dQ1; independent of held-out gain and donor slopes.
            self._pi = CalibratedPIController(grid_flows=sorted(self._support, key=lambda f: f.q1_ul_min),
                                             local_gain_um_per_ul_min=local_gain, delay_s=s.response_wait_s,
                                             tau_s=s.response_tau_s, max_step_ul_min=s.max_step_ul_min)
            self._pi.reset(dict(context, protocol=dict(context["protocol"], tolerance_um=s.tolerance_um,
                                                       window_period_s=s.period_s, min_window_coverage=s.min_coverage)))

    def set_exploring(self, exploring: bool) -> None:
        self._exploring = bool(exploring)

    def set_target(self, target_um: float) -> str:
        low, high = self.authority.confirmed_band_um
        if (not math.isfinite(target_um) or not low <= target_um <= high
                or not any(l <= target_um <= h for _, (l, h) in self.authority.safe_support)):
            self._target = None
            self._error_windows = self._error_sign = 0
            self._nominal_step_pending = False
            return "out_of_domain_rejected"
        if self._target != target_um:
            self._error_windows = self._error_sign = 0
            self._nominal_step_pending = bool(self.settings.immediate_nominal_on_target_change)
            if self._pi is not None:
                self._pi.set_target(target_um)
        self._target = target_um
        return "accepted"

    def _x(self, flow: FlowPair) -> float:
        return math.log(flow.ratio / self.anchor.ratio)

    def _steady(self, flow: FlowPair) -> float:
        return self.anchor_um + self.gain * self._x(flow) + self.observer.bias

    @property
    def gain(self) -> float:
        return self.observer.slope

    def _window_log_flow(self, window: WindowObservation, transactions: Sequence[PumpTransactionRecord]) -> float:
        s = self.settings
        old = self.anchor
        value = 0.0
        for tx in transactions:
            if not tx.ok:
                continue
            onset = float(tx.run_verified_s) + s.liquid_onset_s
            lo = max(0.0, window.source_start_s - onset)
            hi = max(0.0, window.source_end_s - onset)
            area = hi - lo + s.response_tau_s * (math.exp(-hi / s.response_tau_s) - math.exp(-lo / s.response_tau_s))
            value += (self._x(tx.readback) - self._x(old)) * area / (window.source_end_s - window.source_start_s)
            old = tx.readback
        return value

    def _reachable(self, current: FlowPair) -> list[FlowPair]:
        return [f for f in self.grid if f in self._support and f not in self._failed
                and abs(f.q1_ul_min - current.q1_ul_min) <= self.settings.max_step_ul_min + 1e-9]

    def _residual(self, sample: np.ndarray, times: Sequence[float]) -> np.ndarray:
        if not times or not self._use_restart:
            return np.zeros_like(sample)
        values = self.restart_model.kernel(sample[:, None] - np.asarray(times, dtype=float))
        return np.clip(values.sum(axis=1), -self.restart_model.maximum_total_um, self.restart_model.maximum_total_um)

    def _plan(self, current: FlowPair, when: float, observed_um: float,
              committed: list[float], target: float) -> tuple[FlowPair, float]:
        s = self.settings
        candidates = [current, *(f for f in self._reachable(current) if f != current
                                  and self._quality[f] >= s.quality_floor)]
        times = (np.arange(s.horizon_windows) + .5) * s.period_s
        predicted_now = observed_um - float(self._residual(np.asarray([when]), committed)[0])
        design = np.array([[1.0, self._x(flow)] for flow in candidates])
        terminal = self.anchor_um + design @ self.observer.theta
        moving = np.arange(len(candidates)) != 0
        delays = moving * (s.transaction_s + s.liquid_onset_s)
        decay = np.exp(-np.maximum(times - delays[:, None], 0.0) / s.response_tau_s)
        response = terminal[:, None] + (predicted_now - terminal[:, None]) * decay
        hold_residual = self._residual(when + times, committed)
        new_residual = self._residual(when + times, [*committed, when + s.transaction_s])
        residual = np.where(moving[:, None], new_residual, hold_residual)
        tracking = s.tracking_weight * np.mean(np.square(response + residual - target), axis=1)
        terminal_cost = s.terminal_weight * (terminal - target)**2
        transaction = moving * (s.transaction_weight if self._use_restart else 0.0)
        oil = s.oil_weight * np.array([flow.ratio for flow in candidates])
        uncertainty = s.uncertainty_weight * np.einsum("ij,jk,ik->i", design, self.observer.covariance, design)
        total = tracking + terminal_cost + transaction + oil + uncertainty
        best = min(range(len(candidates)), key=lambda i: (total[i], moving[i], candidates[i].ratio))
        self.last_audit["plan"] = [dict(flow=f.as_tuple(), steady_um=float(terminal[i]),
                                        tracking_cost=float(tracking[i]), terminal_cost=float(terminal_cost[i]),
                                        transaction_cost=float(transaction[i]), oil_cost=float(oil[i]),
                                        uncertainty_cost=float(uncertainty[i]), total_cost=float(total[i]))
                                   for i, f in enumerate(candidates)]
        return candidates[best], float(terminal[best])

    def propose(self, observation: WindowObservation, history: Sequence[WindowObservation],
                transactions: Sequence[PumpTransactionRecord]) -> ControllerAction:
        s = self.settings
        key = (observation.epoch, observation.window_index)
        self.last_audit = dict(gate="duplicate_or_stale_window", feedback_allowed=False, hold_feasible=None)
        if key == self._last_key or observation.source_end_s <= self._last_window_end:
            return ControllerAction("hold", reason="duplicate_or_stale_window")
        duration = observation.source_end_s - observation.source_start_s
        if not (s.period_s - .25 <= duration <= s.period_s + 1.5):
            return ControllerAction("hold", reason="invalid_observation_duration")
        self._last_key, self._last_window_end = key, observation.source_end_s
        raw_flow = observation.flow_readback
        canonical = encoded_flow(raw_flow) if raw_flow is not None else None
        legal = (
            raw_flow is not None
            and canonical is not None
            and raw_flow.matches(canonical, tol_ul_min=1e-4)
            and canonical in self._support
        )
        current = canonical if legal else raw_flow
        self.last_audit["hold_feasible"] = legal
        if current is not None and not legal:
            return ControllerAction("safe_stop", reason="unverified_encoded_readback")
        committed = [float(t.run_verified_s) for t in transactions if t.ok]
        restarting = bool(committed and observation.source_start_s < committed[-1] + s.response_wait_s - 1e-9)
        if current != self._last_readback:
            self._error_sign = self._error_windows = 0
        self._last_readback = current
        gate = self._gate.evaluate(observation, restarting=restarting, exploring=self._exploring,
                                   safe_anchor=self.anchor)
        if (self._ungated and gate.state == "occlusion_hold" and legal and not restarting
                and observation.center_um is not None and math.isfinite(observation.center_um)):
            gate = GateDecision("occlusion_unchecked_comparator", allow_measurement=True)
        self.last_audit.update(gate=gate.state, feedback_allowed=gate.allow_measurement,
                               filament_windows=gate.filament_windows, restarting=restarting)
        if gate.failed_flow is not None:
            failed_canonical = encoded_flow(gate.failed_flow)
            self._failed.add(failed_canonical if gate.failed_flow.matches(failed_canonical, tol_ul_min=1e-4) else gate.failed_flow)
            self.last_audit["failed_flow"] = gate.failed_flow.as_tuple()
        if gate.state == "safe_stop_required":
            return ControllerAction("safe_stop", reason=gate.state)
        if self._target is None:
            return ControllerAction("hold", reason="out_of_domain_rejected")
        if not gate.allow_measurement:
            self._error_sign = self._error_windows = 0
            if gate.fallback is not None:
                if gate.fallback in self._reachable(current):
                    return ControllerAction("feedback_correction", gate.fallback, gate.state)
                return ControllerAction("safe_stop", reason="safe_anchor_not_directly_reachable")
            if gate.state == "exploration_filament_boundary":
                safe = [f for f in self._reachable(current) if self._quality[f] >= s.quality_floor]
                if safe:
                    best = min(safe, key=lambda f: (-self._quality[f], abs(self._x(f) - self._x(current)), f.ratio))
                    return ControllerAction("nominal_step", best, gate.state)
                return ControllerAction("safe_stop", reason="exploration_has_no_safe_candidate")
            return ControllerAction("hold", reason=gate.state)
        assert current is not None and observation.center_um is not None
        measured = observation.center_um
        residual = (self.restart_model.window_mean(observation.source_start_s, observation.source_end_s, committed)
                    if self._use_restart and committed else 0.0)
        if self._pi is not None:
            adjusted = replace(observation, median_um=measured - residual) if self._use_restart else observation
            action = self._pi.propose(adjusted, history, transactions)
            if action.target_flow is not None and action.target_flow not in self._reachable(current):
                return ControllerAction("hold", reason="pi_candidate_not_safe")
            return action
        if self.name == "open_loop":
            fixed = [(f, d) for f, d in self._baseline_map.items() if f in self._support and d is not None]
            if not fixed:
                return ControllerAction("hold", reason="historical_mapping_missing")
            goal = min(fixed, key=lambda item: (abs(item[1] - self._target), item[0].ratio))[0]
            reachable = self._reachable(current)
            target = min([current, *reachable], key=lambda f: abs(self._x(f) - self._x(goal)))
            return self._action(current, target, None, bool(committed), "historical_open_loop")
        averaged_log_flow = self._window_log_flow(observation, transactions)
        age = (observation.source_start_s + observation.source_end_s) / 2 - committed[-1] - s.liquid_onset_s if committed else math.inf
        progress = -math.expm1(-max(0.0, age) / s.response_tau_s)
        self.last_audit.update(prior_bias_um=self.observer.bias, prior_slope_um=self.gain,
                               anchor_um=self.anchor_um, log_flow_delta=self._x(current),
                               observer_log_flow_delta=averaged_log_flow)
        self.last_audit.update(self.observer.update(measured - residual - self.anchor_um, averaged_log_flow, progress,
                                                   steady_x=self._x(current), time_s=observation.source_end_s,
                                                   anchored_value_um=measured - residual))
        steady = self._steady(current)
        self.last_audit.update(restart_residual_um=residual, bias_um=self.observer.bias,
                               slope_um=self.gain, observer_updates=self.observer.updates, steady_um=steady)
        error = measured - residual - self._target
        sign = 1 if error > s.tolerance_um else -1 if error < -s.tolerance_um else 0
        self._error_windows = self._error_windows + 1 if sign and sign == self._error_sign else int(bool(sign))
        self._error_sign = sign
        immediate_nominal = bool(self._nominal_step_pending and self._use_restart)
        persistence = 1 if immediate_nominal else (s.persistent_windows if self._use_restart else 1)
        if sign == 0:
            self._nominal_step_pending = False
            return ControllerAction("hold", reason="within_target_band", predicted_diameter_um=steady)
        if self._error_windows < persistence:
            return ControllerAction("hold", reason="persistent_deviation_not_confirmed")
        # An in-band steady forecast and a still-progressing measurement are evidence to wait.
        if (not immediate_nominal and self._use_restart and abs(steady - self._target) <= s.tolerance_um
                and progress < s.observer_settled_fraction):
            return ControllerAction("hold", reason="predicted_hold_recovering", predicted_diameter_um=steady)
        self._nominal_step_pending = False
        flow, prediction = self._plan(current, observation.source_end_s, measured, committed, self._target)
        return self._action(current, flow, prediction, bool(committed), "quantized_horizon")

    @staticmethod
    def _action(current: FlowPair, target: FlowPair, prediction: float | None,
                prior_move: bool, reason: str) -> ControllerAction:
        if current == target:
            return ControllerAction("hold", reason="hold_branch_preferred", predicted_diameter_um=prediction)
        return ControllerAction("feedback_correction" if prior_move else "nominal_step", target, reason, prediction)
