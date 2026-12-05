"""Controller arms for same-chip, fixed-water Chapter 3 comparisons."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from ..pid_control.model_library.decoupled_quality_mpc import (
    evaluate_event_trigger,
    plan_bounded_oil_trajectory,
    select_decoupled_target_index,
)
from .chapter3_runtime import encoded_flow
from .decoupled_controller import (
    DecoupledQualityMPCController,
)
from .models import FlowPair, PumpTransactionRecord, WindowObservation
from .protocols import ControllerAction


def _checked_grid(grid_flows: Sequence[FlowPair], max_step: float) -> tuple[FlowPair, ...]:
    grid = tuple(sorted(set(encoded_flow(flow) for flow in grid_flows), key=lambda flow: flow.q1_ul_min))
    if len(grid) < 2 or len({flow.q2_ul_min for flow in grid}) != 1:
        raise ValueError("Chapter 3 requires at least two encoded points at one fixed Q2")
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("A finite positive step limit is required")
    return grid


def _usable(observation: WindowObservation, coverage: float, filament_limit: float) -> bool:
    fraction = observation.filament_frame_fraction
    return (observation.is_valid(coverage) and observation.flow_readback is not None
            and (fraction is None or math.isfinite(fraction) and fraction <= filament_limit))


def _response_ready(observation: WindowObservation, transactions: Sequence[PumpTransactionRecord], delay: float) -> bool:
    return not transactions or observation.source_start_s >= float(transactions[-1].run_verified_s) + delay - 1e-9


class CalibratedPIController:
    """IMC-tuned local FOPDT PI with a deadband and conditional integration."""

    name = "pi"

    def __init__(
        self, *, grid_flows: Sequence[FlowPair], local_gain_um_per_ul_min: float,
        delay_s: float, tau_s: float, max_step_ul_min: float,
        tuning_lambda_s: float | None = None,
    ) -> None:
        gain = float(local_gain_um_per_ul_min)
        if (not all(math.isfinite(v) for v in (gain, delay_s, tau_s))
                or abs(gain) <= 1e-9 or tau_s <= 0 or delay_s < 0):
            raise ValueError("PI requires an identifiable signed gain, delay and time constant")
        self._grid = _checked_grid(grid_flows, max_step_ul_min)
        self._max_step = max_step_ul_min
        self._delay = delay_s
        self._lambda = max(10.0, delay_s, tau_s / 2) if tuning_lambda_s is None else float(tuning_lambda_s)
        if not math.isfinite(self._lambda) or self._lambda <= 0:
            raise ValueError("IMC tuning time must be positive")
        self.kp = tau_s / (gain * (self._lambda + delay_s))
        self.ki = self.kp / tau_s

    def reset(self, context: dict[str, Any]) -> None:
        protocol = context["protocol"]
        self._target = float(protocol["target_diameter_um"])
        self._epsilon = float(protocol["tolerance_um"])
        self._coverage = float(protocol["min_window_coverage"])
        self._period = float(protocol["window_period_s"])
        self._filament_limit = float(protocol.get("metadata", {}).get("chapter3", {}).get("max_filament_fraction", 0.25))
        self._base = float(context["baseline_flow"]["q1_ul_min"])
        self._integral = 0.0
        self._last_window = None

    def set_target(self, target_um: float) -> None:
        if not math.isfinite(target_um) or target_um <= 0:
            raise ValueError("A positive finite reference is required")
        if self._target != target_um:
            self._target = target_um
            self._integral = 0.0

    def propose(
        self, observation: WindowObservation, history: Sequence[WindowObservation],
        transactions: Sequence[PumpTransactionRecord],
    ) -> ControllerAction:
        if not _usable(observation, self._coverage, self._filament_limit):
            return ControllerAction("hold", reason="invalid_or_filament_window")
        if not _response_ready(observation, transactions, self._delay):
            return ControllerAction("hold", reason="liquid_response_wait")
        key = observation.epoch, observation.window_index
        if key == self._last_window:
            return ControllerAction("hold", reason="duplicate_observation")
        self._last_window = key
        error = self._target - float(observation.center_um)
        if abs(error) <= self._epsilon:
            return ControllerAction("hold", reason="within_target_band")
        current = observation.flow_readback
        assert current is not None
        reachable = [flow for flow in self._grid if abs(flow.q1_ul_min - current.q1_ul_min) <= self._max_step + 1e-9]
        if not reachable:
            return ControllerAction("hold", reason="no_reachable_grid_point")
        delta = self.ki * self._period * error
        command = self._base + self.kp * error + self._integral + delta
        low, high = reachable[0].q1_ul_min, reachable[-1].q1_ul_min
        if (command <= high or delta < 0) and (command >= low or delta > 0):
            self._integral += delta
        target = min(reachable, key=lambda flow: (abs(flow.q1_ul_min - command), not flow.matches(current)))
        if target.matches(current):
            return ControllerAction("hold", reason="quantized_current_flow")
        return ControllerAction("feedback_correction" if transactions else "nominal_step", target, "calibrated_pi")


class FixedModelMPCController(DecoupledQualityMPCController):
    """Freeze a common nominal solution and take bounded grid hops toward it."""

    arm_name = "fixed_mpc"
    online_feedback = False
    sparse_feedback = False

    def __init__(
        self, *, grid_flows: Sequence[FlowPair], delay_s: float,
        max_step_ul_min: float, persistent_error_windows: int = 2, **options: Any,
    ) -> None:
        if not math.isfinite(delay_s) or delay_s < 0.0:
            raise ValueError("The liquid response delay must be finite and nonnegative")
        if persistent_error_windows < 1:
            raise ValueError("At least one persistent window is required")
        self._delay = float(delay_s)
        grid = _checked_grid(grid_flows, max_step_ul_min)
        quality = options.get("prior_quality")
        if quality is not None:
            if len(quality) != len(grid_flows) or len(grid) != len(grid_flows):
                raise ValueError("Supply one quality score per distinct encoded grid point")
            by_flow = {encoded_flow(flow): score for flow, score in zip(grid_flows, quality)}
            options["prior_quality"] = [by_flow[flow] for flow in grid]
        super().__init__(
            self.arm_name, grid_flows=grid,
            max_step_ul_min=max_step_ul_min, enable_event_trigger=self.sparse_feedback,
            persistent_error_windows=persistent_error_windows if self.sparse_feedback else 1, **options,
        )

    def reset(self, context: dict[str, Any]) -> None:
        super().reset(context)
        protocol = context["protocol"]
        flow = context["baseline_flow"]
        current = self._nearest_grid_index(FlowPair(float(flow["q1_ul_min"]), float(flow["q2_ul_min"])))
        self._band = (
            self._to_log_ratio(max(1e-6, self._target_um - self._tolerance_um)),
            self._to_log_ratio(self._target_um + self._tolerance_um),
        )
        self._nominal_goal, _ = self._select(current)
        self._nominal_finished = self._nominal_goal is None
        self._updated_window = None
        options = protocol.get("metadata", {}).get("chapter3", {})
        self._filament_limit = float(options.get("max_filament_fraction", self._event_cfg.max_filament_fraction))

    def _select(self, current: int) -> tuple[int | None, dict[str, Any]]:
        assert self._belief is not None
        return select_decoupled_target_index(
            self._belief, self._band, [i for i in range(len(self._grid_pairs)) if i != current],
            self._quality, self._grid_tuples, current, quality_floor=self._quality_floor,
            probability_equivalence=self._prob_eq, max_step_ul_min=self._max_step,
        )

    def _hop(self, kind: str, hop: Sequence[float]) -> ControllerAction:
        assert self._belief is not None
        flow = FlowPair(*hop)
        index = self._grid_tuples.index(flow.as_tuple())
        prediction = self._to_diameter_um(float(self._belief.weights @ self._belief.means[:, index]))
        return ControllerAction(kind, flow, self.arm_name, prediction)

    def _confirmed_deviation(
        self, observation: WindowObservation, history: Sequence[WindowObservation],
        transactions: Sequence[PumpTransactionRecord], error: float,
    ) -> bool:
        recent = history[-self._persistent_error_windows:]
        if len(recent) != self._persistent_error_windows:
            return False
        return all(
            w.window_index == observation.window_index - len(recent) + i + 1
            and w.epoch == observation.epoch and w.flow_readback == observation.flow_readback
            and _response_ready(w, transactions, self._delay)
            and _usable(w, self._min_coverage, self._filament_limit)
            and (float(w.center_um) - self._target_um) * error > 0
            and abs(float(w.center_um) - self._target_um) > self._tolerance_um
            for i, w in enumerate(recent)
        )

    def propose(
        self, observation: WindowObservation, history: Sequence[WindowObservation],
        transactions: Sequence[PumpTransactionRecord],
    ) -> ControllerAction:
        if not _usable(observation, self._min_coverage, self._filament_limit):
            return ControllerAction("hold", reason="invalid_or_filament_window")
        assert observation.flow_readback is not None
        current = self._nearest_grid_index(observation.flow_readback)
        if not self._nominal_finished and current != self._nominal_goal:
            route = plan_bounded_oil_trajectory(
                observation.flow_readback.as_tuple(), self._grid_tuples[self._nominal_goal],
                [flow for i, flow in enumerate(self._grid_tuples) if self._quality[i] >= self._quality_floor],
                max_step_ul_min=self._max_step,
            )
            if route:
                return self._hop("nominal_step", route[0])
            return ControllerAction("hold", reason="no_reachable_nominal_path")
        self._nominal_finished = True
        if not self.online_feedback:
            return ControllerAction("hold", reason="frozen_nominal_point")
        if not _response_ready(observation, transactions, self._delay):
            return ControllerAction("hold", reason="liquid_response_wait")

        error = float(observation.center_um) - self._target_um
        key = observation.epoch, observation.window_index
        if key == self._updated_window:
            return ControllerAction("hold", reason="duplicate_observation")
        if self.sparse_feedback:
            if not self._confirmed_deviation(observation, history, transactions, error):
                return ControllerAction("hold", reason="persistent_deviation_not_confirmed")
            se = self._measurement_se_um(observation)
            if se is None or abs(error) <= self._tolerance_um + self._event_cfg.conformal_z * se:
                return ControllerAction("hold", reason="measurement_uncertainty")
        else:
            se = None

        previous = self._belief
        self._reanchor_for_persistent_drift(current, observation)
        if not self.sparse_feedback:
            self._updated_window = key
        if abs(error) <= self._tolerance_um:
            return ControllerAction("hold", reason="within_target_band")

        candidate, details = self._select(current)
        if candidate is None:
            if self.sparse_feedback:
                self._belief = previous
            return ControllerAction("hold", reason="no_feasible_feedback_candidate")
        assert self._belief is not None
        probabilities = np.asarray(self._belief.band_probabilities(self._band))
        if self.sparse_feedback:
            evidence = evaluate_event_trigger(
                measured_um=float(observation.center_um), target_um=self._target_um,
                tolerance_um=self._tolerance_um, stay_in_band_prob=float(probabilities[current]),
                candidate_in_band_prob=float(probabilities[candidate]), current_flow=self._grid_tuples[current],
                candidate_flow=self._grid_tuples[candidate], measurement_se_um=se,
                planned_restarts=len(details["trajectory"]), config=self._event_cfg,
            )
            if not evidence["should_actuate"]:
                self._belief = previous
                return ControllerAction("hold", reason=str(evidence["reason"]))
            self._updated_window = key
        elif probabilities[candidate] <= probabilities[current]:
            return ControllerAction("hold", reason="current_point_preferred")
        return self._hop("feedback_correction", details["trajectory"][0])


class StandardOnlineMPCController(FixedModelMPCController):
    """Per-window residual update with the shared quality and response gates."""

    arm_name = "online_mpc_no_gate"
    online_feedback = True


class AdaptiveSparseMPCController(FixedModelMPCController):
    """Residual update and actuation gated by persistence, uncertainty and restarts."""

    arm_name = "adaptive_mpc"
    online_feedback = True
    sparse_feedback = True
