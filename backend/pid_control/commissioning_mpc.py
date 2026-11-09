"""Explicit experimental MPC using a historical prior, without formal qualification.

This controller performs no device IO. Callers must gate fresh online measurement,
own a bounded experiment and commit a speculative copy only after verified pump
transactions. Historical timing is a prior, never a measured device delay.
"""

from __future__ import annotations

import copy
from dataclasses import replace
import math

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.spatial import ConvexHull

from .config import PIDConfig
from .diameter_pid import DiameterPIDController
from .historical_adapter import HistoricalResponseAdapter, MeasurementAnchor
from .models import PIDCommand, PIDInput
from .mpc import MPCSettings, output_bias_update
from ..pump_hardware.invariants import effective_q1_q2_gap


class HistoricalCommissioningMPCController(DiameterPIDController):
    """A bounded experimental path; not a PlantCalibrationRecord or promotion.

    ``propose_input`` leaves the live state untouched. The experiment runner
    replaces its controller with the returned copy only after command readback.
    An unsuccessful transaction discards that copy, including observer state.
    """

    def __init__(
        self,
        config: PIDConfig,
        adapter: HistoricalResponseAdapter,
        anchor: MeasurementAnchor,
        sample_period_s: float,
        *,
        experiment_id: str,
        model_source: str,
        experimental_authorized: bool,
        settings: MPCSettings | None = None,
        historical_validation_error_um: float | None = None,
    ) -> None:
        if experimental_authorized is not True:
            raise ValueError("explicit experimental authorization is required")
        if not experiment_id.strip() or not model_source.strip():
            raise ValueError("experiment and historical model source are required")
        if not math.isfinite(sample_period_s) or sample_period_s <= 0:
            raise ValueError("sample period must be positive and finite")
        if historical_validation_error_um is not None and (
            not math.isfinite(historical_validation_error_um) or historical_validation_error_um < 0
        ):
            raise ValueError("historical validation error must be finite and nonnegative")
        adapter._anchor(anchor)
        if anchor.q1 > 100 or anchor.q2 > 25:
            raise ValueError("anchor exceeds commissioning flow ceilings")
        self.adapter = copy.deepcopy(adapter)
        self.anchor = copy.deepcopy(anchor)
        self.experiment_id, self.model_source = experiment_id, model_source
        self.historical_validation_error_um = historical_validation_error_um
        self.settings = settings or MPCSettings()
        # Prediction spacing retains explicitly labelled historical timing.
        # The runner separately checks actual settling and fresh source windows.
        self.sample_period_s = max(float(sample_period_s), adapter.delay + adapter.tau)
        self._domain_a, self._domain_low, self._domain_high = self._support_constraints()
        bounded = replace(
            config,
            control_mode="MPC",
            q1_max=min(config.q1_max, 100.0),
            q2_max=min(config.q2_max, 25.0),
            total_flow_max=min(config.total_flow_max, 125.0),
            max_flow_change_per_cycle=min(config.max_flow_change_per_cycle, 1.0),
        )
        if bounded.max_flow_change_per_cycle <= 0:
            raise ValueError("positive commissioning step limit required")
        super().__init__(bounded)
        self.reset()

    @property
    def evidence(self) -> dict:
        return dict(
            controller="historical_commissioning_mpc",
            experiment_id=self.experiment_id,
            model_source=self.model_source,
            measurement_domain=self.anchor.measurement_domain,
            experimental_authorized=True,
            formal_mpc_qualified=False,
            cross_session_transfer_validated=False,
            timing_source="retrospective_binned_candidate_fit",
            delay_is_measured_device_response=False,
            historical_tau_s=self.adapter.tau,
            historical_delay_s=self.adapter.delay,
            historical_validation_error_um=self.historical_validation_error_um,
            anchor_source=self.anchor.source,
        )

    def reset(self) -> None:
        super().reset()
        self.offset_um, self.offset_variance = 0.0, 1.0
        self.last_plan: tuple[tuple[float, float], ...] = ()

    def propose_input(self, item: PIDInput) -> tuple[HistoricalCommissioningMPCController, PIDCommand]:
        candidate = copy.deepcopy(self)
        return candidate, candidate.update_input(item)

    def steady_diameter(self, flows: np.ndarray) -> float:
        return float(self.adapter.predict(self.anchor, flows)["conditional_diameter_um"])

    def _gradient(self, flows: np.ndarray) -> np.ndarray:
        prediction = self.adapter.predict(self.anchor, flows)
        current_anchor = replace(
            self.anchor, q1=float(flows[0]), q2=float(flows[1]), length_px=prediction["predicted_length_px"]
        )
        mapping = self.adapter.local_mapping(current_anchor)
        return (
            prediction["conditional_diameter_um"]
            * np.array(
                [
                    mapping["q1_log_diameter_sensitivity"],
                    mapping["q2_log_diameter_sensitivity"],
                ]
            )
            / flows
        )

    def _support_constraints(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        adapter = self.adapter
        if adapter.rank == 2:
            hull = ConvexHull((adapter.points - adapter.center) / adapter.scale)
            a = hull.equations[:, :2] / adapter.scale
            high = a @ adapter.center - hull.equations[:, 2]
            return a, np.full(len(a), -np.inf), high
        if adapter.rank != 1:
            raise ValueError("historical model lacks input support")
        axis = adapter.axes[:, 0]
        normal = np.array([-axis[1], axis[0]]) / adapter.scale
        along = axis / adapter.scale
        a = np.vstack([normal, along])
        fixed = float(normal @ adapter.center)
        origin = float(along @ adapter.center)
        # An axis-aligned hull is already enforced by the equal box bounds;
        # duplicating that equality makes SLSQP's reduced Jacobian singular.
        if np.count_nonzero(np.abs(normal) > 1e-12) == 1:
            return (
                along[None, :],
                np.array([origin + adapter.projected.min()]),
                np.array([origin + adapter.projected.max()]),
            )
        return (
            a,
            np.array([fixed, origin + adapter.projected.min()]),
            np.array([fixed, origin + adapter.projected.max()]),
        )

    def _frozen(self, item: PIDInput, reason: str, mode: str = "MPC") -> PIDCommand:
        command = super()._frozen(item, reason, "MPC")
        command.reason = "experimental historical MPC: " + command.reason
        command.control_owner = "MPC_COMMISSIONING"
        return command

    def update_input(self, item: PIDInput) -> PIDCommand:
        reason = self._validate_input(item)
        if reason:
            return self._frozen(item, reason)
        if not item.system_running or not math.isfinite(item.dt):
            return self._frozen(item, "running system and finite dt required")
        if item.frame_id <= 0 or (self._last_frame_id is not None and item.frame_id <= self._last_frame_id):
            return self._frozen(item, "stale or regressed frame_id")
        if not math.isfinite(item.measurement_noise_est) or item.measurement_noise_est < 0:
            return self._frozen(item, "invalid measurement CV")
        flows = np.array([item.current_q1, item.current_q2], float)
        cfg = self.config
        lower = np.maximum([cfg.q1_min, cfg.q2_min], self.adapter.points.min(axis=0))
        upper = np.minimum([cfg.q1_max, cfg.q2_max], self.adapter.points.max(axis=0))
        gap = effective_q1_q2_gap(cfg.min_q1_q2_gap)
        if (
            not self.adapter.supports(flows)
            or np.any(flows < lower)
            or np.any(flows > upper)
            or sum(flows) > cfg.total_flow_max
            or flows[0] - flows[1] < gap
        ):
            return self._frozen(item, "current flow outside declared historical/experimental domain")
        radius = (upper - lower) * self.settings.local_span_fraction
        if self._local_authority_enabled:
            point = np.array(self.operating_point)
            radius = np.minimum(radius, (upper - lower) * cfg.operating_point_local_span_fraction)
            lower, upper = np.maximum(lower, point - radius), np.minimum(upper, point + radius)
        lower, upper = np.maximum(lower, flows - radius), np.minimum(upper, flows + radius)
        try:
            nominal = self.steady_diameter(flows)
            gradient = self._gradient(flows)
            if not np.isfinite(gradient).all() or np.linalg.norm(gradient) < 1e-9:
                return self._frozen(item, "historical local model has no finite control authority")
            measured_std = (
                float(item.current_diameter_um) * item.measurement_noise_est / 100
                if self.settings.use_measurement_cv
                else 0.0
            )
            offset, variance, gain, residual = output_bias_update(
                float(item.current_diameter_um),
                nominal,
                self.offset_um,
                self.offset_variance,
                measured_std=measured_std,
                validation_error=self.historical_validation_error_um or 0.0,
                noise_floor=self.settings.observer_noise_floor_um,
                process_variance=self.settings.observer_process_variance_um2,
            )
            if abs(offset) > 0.25 * self.anchor.diameter(self.anchor.length_px):
                return self._frozen(item, "model mismatch exceeds experimental local range")
            for attempt in range(self.settings.trust_region_attempts):
                ratio = 0.5**attempt
                command = self._optimize(
                    item,
                    flows,
                    flows + ratio * (lower - flows),
                    flows + ratio * (upper - flows),
                    gap,
                    nominal,
                    gradient,
                    offset,
                    variance,
                )
                if "linearization error" not in command.reason:
                    if not command.freeze_feedback:
                        command.mpc_observer_gain, command.mpc_model_residual_um = gain, residual
                    return command
            return command
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError) as error:
            return self._frozen(item, f"numerical failure: {error}")

    def _optimize(self, item, flows, lower, upper, gap, nominal, gradient, offset, variance):
        n, period = self.settings.horizon, self.sample_period_s
        tau, delay = self.adapter.tau, self.adapter.delay
        times = np.arange(1, n + 1) * period
        current, target = float(item.current_diameter_um), item.target_diameter_um
        free = nominal + offset + (current - nominal - offset) * np.exp(-times / tau)
        scales = np.maximum(upper - lower, 1e-6)
        cumulative = np.kron(np.tril(np.ones((n, n))), np.diag(scales))
        response = np.zeros((n, 2 * n))
        for i, future in enumerate(times):
            for j in range(i + 1):
                elapsed = max(0.0, future - j * period - delay)
                response[i, 2 * j : 2 * j + 2] = (1 - np.exp(-elapsed / tau)) * gradient * scales
        output_scale = max(1.0, 0.05 * self.anchor.diameter(self.anchor.length_px))
        matrix, error = response / output_scale, (free - target) / output_scale
        hessian = matrix.T @ matrix + self.settings.move_weight * np.eye(2 * n)
        linear = matrix.T @ error
        phase = np.kron(np.eye(n), [[1.0, -2.0]]) @ cumulative
        gap_a = np.kron(np.eye(n), [[1.0, -1.0]]) @ cumulative
        summed = np.kron(np.eye(n), [[1.0, 1.0]]) @ cumulative
        support = np.kron(np.eye(n), self._domain_a) @ cumulative
        domain_current = self._domain_a @ flows
        constraint = LinearConstraint(
            np.vstack([cumulative, phase, gap_a, summed, support]),
            np.r_[
                np.tile(lower - flows, n),
                np.full(n, -flows[0] + 2 * flows[1]),
                np.full(n, gap - flows[0] + flows[1]),
                np.full(n, -np.inf),
                np.tile(self._domain_low - domain_current, n),
            ],
            np.r_[
                np.tile(upper - flows, n),
                np.full(n, np.inf),
                np.full(n, np.inf),
                np.full(n, self.config.total_flow_max - sum(flows)),
                np.tile(self._domain_high - domain_current, n),
            ],
        )
        limits = np.tile(np.where(upper - lower > 1e-12, self.config.max_flow_change_per_cycle / scales, 0.0), n)
        equal = np.isfinite(constraint.lb) & np.isfinite(constraint.ub) & (constraint.lb == constraint.ub)
        constraints = [LinearConstraint(constraint.A[~equal], constraint.lb[~equal], constraint.ub[~equal])]
        if equal.any():
            constraints.append(LinearConstraint(constraint.A[equal], constraint.lb[equal], constraint.ub[equal]))
        solved = minimize(
            lambda x: float(x @ hessian @ x + 2 * linear @ x),
            np.zeros(2 * n),
            jac=lambda x: 2 * (hessian @ x + linear),
            method="SLSQP",
            bounds=Bounds(-limits, limits),
            constraints=constraints,
            options={"maxiter": self.settings.max_iterations, "ftol": 1e-9},
        )
        if not solved.success or not np.isfinite(solved.x).all():
            return self._frozen(item, f"solver failed: {solved.message}")
        plan = flows + (cumulative @ solved.x).reshape(n, 2)
        moves = np.diff(np.vstack([flows, plan]), axis=0)
        if (
            np.any(plan < lower - 1e-7)
            or np.any(plan > upper + 1e-7)
            or np.any(plan[:, 0] < 2 * plan[:, 1] - 1e-7)
            or np.any(plan[:, 0] - plan[:, 1] < gap - 1e-7)
            or np.any(plan.sum(axis=1) > self.config.total_flow_max + 1e-7)
            or np.any(abs(moves) > self.config.max_flow_change_per_cycle + 1e-7)
            or not all(self.adapter.supports(q) for q in plan)
        ):
            return self._frozen(item, "solver returned an infeasible historical plan")
        exact = np.array([self.steady_diameter(q) for q in plan])
        nonlinear_error = float(np.max(abs(exact - (nominal + (plan - flows) @ gradient))))
        if nonlinear_error > self.settings.linearization_tolerance_um:
            return self._frozen(item, f"linearization error {nonlinear_error:.6f} um")
        # Shrinking toward the feasible current point preserves every hull,
        # ratio and box constraint while removing numerical slew overshoot.
        first = plan[0] - flows
        fraction = min(1.0, self.config.max_flow_change_per_cycle / max(1e-12, float(np.max(abs(first)))))
        first_a = np.vstack(
            [np.eye(2), -np.eye(2), [-1.0, 2.0], [-1.0, 1.0], [1.0, 1.0], self._domain_a, -self._domain_a]
        )
        first_b = np.r_[
            upper - flows,
            flows - lower,
            flows[0] - 2 * flows[1],
            flows[0] - flows[1] - gap,
            self.config.total_flow_max - sum(flows),
            self._domain_high - self._domain_a @ flows,
            self._domain_a @ flows - self._domain_low,
        ]
        for a, b in zip(first_a, first_b):
            if math.isfinite(b) and a @ first > 0:
                fraction = min(fraction, max(0.0, float(b / (a @ first))))
        q = flows + fraction * first
        if (
            not self.adapter.supports(q)
            or q[0] < 2 * q[1]
            or q[0] - q[1] < gap
            or sum(q) > self.config.total_flow_max
            or np.any(q < lower)
            or np.any(q > upper)
        ):
            return self._frozen(item, "first move outside historical support")
        self.offset_um, self.offset_variance = offset, variance
        self._last_frame_id = item.frame_id
        self.last_plan = tuple(tuple(float(v) for v in row) for row in plan)
        no_move = np.linalg.norm(q - flows) < 1e-8
        reason = (
            "experimental historical MPC holds: no feasible local error-reducing move"
            if no_move and abs(target - current) > self.config.diameter_deadband
            else "experimental historical MPC rolling optimization completed"
        )
        return PIDCommand(
            float(q[0]),
            float(q[1]),
            target - current,
            float(np.linalg.norm(q - flows)),
            False,
            False,
            reason,
            control_mode="MPC",
            control_owner="MPC_COMMISSIONING",
            frame_id=item.frame_id,
            mpc_prediction_um=tuple(float(v) for v in free + response @ solved.x),
            mpc_horizon_s=n * period,
            mpc_offset_um=offset,
            mpc_linearization_error_um=nonlinear_error,
            mpc_solver_iterations=int(getattr(solved, "nit", 0)),
        )
