"""Feedback identification for the experimental receding-horizon controller."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.optimize import least_squares

from .historical_adapter import flow_features
from .predictive_feedback import PredictiveFeedbackController


@dataclass(frozen=True)
class ParameterLearningSettings:
    minimum_windows: int = 8
    maximum_windows: int = 48
    update_interval_s: float = 30.0
    minimum_response_um: float = 0.3
    measurement_std_um: float = 0.2
    gain_scale_min: float = 0.4
    gain_scale_max: float = 2.5
    tau_scale_min: float = 0.4
    tau_scale_max: float = 2.5
    maximum_relative_step: float = 0.2
    validation_improvement_fraction: float = 0.05
    forgetting_time_s: float = 600.0
    channel_coefficients: bool = False

    def __post_init__(self) -> None:
        if (
            type(self.minimum_windows) is not int
            or type(self.channel_coefficients) is not bool
            or type(self.maximum_windows) is not int
            or not 6 <= self.minimum_windows <= self.maximum_windows <= 100
            or not all(
                math.isfinite(v) and v > 0
                for k, v in asdict(self).items()
                if k not in {"minimum_windows", "maximum_windows", "channel_coefficients"}
            )
            or not 0 < self.gain_scale_min < 1 < self.gain_scale_max <= 5
            or not 0 < self.tau_scale_min < 1 < self.tau_scale_max <= 5
            or self.maximum_relative_step > 0.5
            or self.validation_improvement_fraction >= 1
        ):
            raise ValueError("bounded finite parameter learning settings required")


class AdaptivePredictiveMPC(PredictiveFeedbackController):
    """Fit a gain multiplier and response time using actual committed inputs.

    The last two windows check a candidate fitted on earlier windows. Input
    directions, support, delay and MPC cost weights retain their current values.
    Each proposal owns its own parameter version through the existing copy and
    verified-transaction protocol.
    """

    def __init__(self, *args, parameter_settings: ParameterLearningSettings | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.response_path is not None or self.learned_residual is not None:
            raise ValueError("parameter identification requires an explicit jointly supported nominal model")
        if self.model_observer is None:
            raise ValueError("adaptive parameter MPC requires model_feedback=True")
        self.parameter_settings = parameter_settings or ParameterLearningSettings()
        self._prior_coefficients = self.adapter.coefficients.copy()
        self._prior_tau = self.adapter.tau
        self._parameter_rows: deque[dict] = deque(maxlen=self.parameter_settings.maximum_windows)
        self._parameters = self._initial_parameters()
        self._last_parameter_attempt: float | None = None
        self.parameter_version = 0
        self.parameter_updates: deque[dict] = deque(maxlen=100)
        self.last_parameter_diagnostic: dict = dict(status="collecting_excitation")

    def reset(self) -> None:
        if hasattr(self, "_prior_coefficients"):
            self.adapter.coefficients = self._prior_coefficients.copy()
            self.adapter.tau = self._prior_tau
            self._parameter_rows.clear()
            self._parameters = self._initial_parameters()
            self._last_parameter_attempt = None
            self.parameter_version = 0
            self.parameter_updates.clear()
            self.last_parameter_diagnostic = dict(status="collecting_excitation")
        super().reset()

    @property
    def evidence(self) -> dict:
        return dict(
            super().evidence,
            parameter_learning=dict(
                settings=asdict(self.parameter_settings),
                version=self.parameter_version,
                gain_scale=self._gain_scale(self._parameters),
                tau_s=self.adapter.tau,
                delay_s=self.adapter.delay,
                nuisance_fit_bias_um=float(self._parameters[-1]),
                windows=len(self._parameter_rows),
                last_update=self.last_parameter_diagnostic,
                updates=list(self.parameter_updates),
                coefficient_learning=self.parameter_settings.channel_coefficients,
                independent_channel_gains_identified=bool(
                    self.parameter_settings.channel_coefficients and self.parameter_version
                ),
                confidence_calibrated=False,
            ),
        )

    def _initial_parameters(self) -> np.ndarray:
        coefficients = self._prior_coefficients if self.parameter_settings.channel_coefficients else np.zeros(1)
        return np.r_[coefficients, 0.0, 0.0]

    def _gain_scale(self, parameters: np.ndarray) -> float | None:
        return None if self.parameter_settings.channel_coefficients else float(math.exp(parameters[0]))

    def _coefficients_for(self, parameters: np.ndarray) -> np.ndarray:
        if self.parameter_settings.channel_coefficients:
            return parameters[:-2].copy()
        return self._prior_coefficients * math.exp(parameters[0])

    def _parameter_prediction(self, rows: list[dict], parameters: np.ndarray) -> np.ndarray:
        return self._prepared_prediction(self._prepare_rows(rows), parameters)

    def _prepare_rows(self, rows: list[dict]) -> dict:
        """Freeze repeated flow features and window ages once per fit."""
        reference = flow_features((self.anchor.q1, self.anchor.q2), self.adapter.quadratic)
        flow_indices = {}
        projections = []
        feature_deltas = []
        before_indices, after_indices, row_indices = [], [], []
        start_ages, end_ages, durations = [], [], []
        for index, row in enumerate(rows):
            inputs = row["inputs"]
            indices = []
            for command in inputs:
                flow = tuple(command[1:])
                if flow not in flow_indices:
                    flow_indices[flow] = len(projections)
                    projections.append(
                        float((flow_features(flow, self.adapter.quadratic) - reference) @ self._prior_coefficients)
                    )
                    feature_deltas.append(flow_features(flow, self.adapter.quadratic) - reference)
                indices.append(flow_indices[flow])
            for j, after in enumerate(inputs[1:]):
                shift = after[0] + self.adapter.delay
                before_indices.append(indices[j])
                after_indices.append(indices[j + 1])
                row_indices.append(index)
                start_ages.append(max(0.0, row["start"] - shift))
                end_ages.append(max(0.0, row["end"] - shift))
                durations.append(row["end"] - row["start"])
        return dict(
            projections=np.asarray(projections),
            feature_deltas=np.asarray(feature_deltas).reshape(-1, len(self._prior_coefficients)),
            before=np.asarray(before_indices, int),
            after=np.asarray(after_indices, int),
            row=np.asarray(row_indices, int),
            count=len(rows),
            start=np.asarray(start_ages),
            end=np.asarray(end_ages),
            duration=np.asarray(durations),
            restart=np.array(
                [
                    self.restart_model.window_mean(
                        row["start"], row["end"], [command[0] for command in row["inputs"][1:]]
                    )
                    if self.restart_model
                    else 0.0
                    for row in rows
                ]
            ),
        )

    def _prepared_prediction(self, prepared: dict, parameters: np.ndarray) -> np.ndarray:
        log_lengths = (
            prepared["feature_deltas"] @ parameters[:-2]
            if self.parameter_settings.channel_coefficients
            else prepared["projections"] * math.exp(float(parameters[0]))
        )
        tau = self._prior_tau * math.exp(float(parameters[-2]))
        lengths = self.anchor.length_px * np.exp(log_lengths)
        steady = np.array([self.anchor.diameter(float(length)) for length in lengths])
        start, end = prepared["start"], prepared["end"]
        integrated = end - start + tau * (np.expm1(-end / tau) - np.expm1(-start / tau))
        effects = (steady[prepared["after"]] - steady[prepared["before"]]) * integrated / prepared["duration"]
        changes = np.bincount(prepared["row"], weights=effects, minlength=prepared["count"])
        return float(self.baseline_output) + changes + prepared["restart"] + float(parameters[-1])

    def _update_model_parameters(self, item, start: float, end: float, now: float) -> None:
        settings = self.parameter_settings
        records = list(self.history.records)
        context = dict(source_window_start=start, source_window_end=end, fit_attempted=False)
        if start < records[-1].committed_at_s + self.settings.restart_exclusion_s:
            self.last_parameter_diagnostic = dict(context, status="restart_window_excluded")
            return
        row = dict(
            start=start,
            end=end,
            measurement=float(item.current_diameter_um),
            inputs=[(r.committed_at_s, r.q1, r.q2) for r in records if r.committed_at_s <= end],
        )
        if self._parameter_rows and start < self._parameter_rows[-1]["end"]:
            self.last_parameter_diagnostic = dict(context, status="duplicate_or_overlapping_window")
            return
        prior_prediction = float(self._parameter_prediction([row], self._parameters)[0])
        self._parameter_rows.append(row)
        self.last_parameter_diagnostic = dict(
            context,
            status="collecting_excitation",
            prior_prediction_um=prior_prediction,
            observed_um=item.current_diameter_um,
            window_end=end,
        )
        if len(self._parameter_rows) < settings.minimum_windows or len(records) < 2:
            return
        if self._last_parameter_attempt is not None and end - self._last_parameter_attempt < settings.update_interval_s:
            self.last_parameter_diagnostic["status"] = "waiting_update_interval"
            return
        self._last_parameter_attempt = end
        rows = list(self._parameter_rows)
        if np.ptp(self._parameter_prediction(rows, self._initial_parameters())) < settings.minimum_response_um:
            self.last_parameter_diagnostic["status"] = "insufficient_response_excitation"
            return
        training, validation = rows[:-2], rows[-2:]
        if settings.channel_coefficients:
            directions = np.array(
                [
                    np.subtract(after[1:], before[1:])
                    for row in training
                    for before, after in zip(row["inputs"], row["inputs"][1:])
                ]
            )
            directions = directions / (self.domain.upper - self.domain.lower)
            singular = np.linalg.svd(directions, compute_uv=False)
            if len(singular) < 2 or singular[-1] < 0.05 * singular[0]:
                self.last_parameter_diagnostic["status"] = "independent_input_excitation_required"
                return
        prepared_training = self._prepare_rows(training)
        prepared_validation = self._prepare_rows(validation)
        target = np.array([r["measurement"] for r in training])
        weights = np.exp(-(end - np.array([r["end"] for r in training])) / (2 * settings.forgetting_time_s))

        def residual(parameters):
            errors = (
                (self._prepared_prediction(prepared_training, parameters) - target)
                * weights
                / settings.measurement_std_um
            )
            prior = (parameters - self._initial_parameters()) / np.r_[np.ones(len(parameters) - 1), 2.0]
            return np.r_[errors, prior]

        lower = [math.log(settings.gain_scale_min), math.log(settings.tau_scale_min), -3.0]
        upper = [math.log(settings.gain_scale_max), math.log(settings.tau_scale_max), 3.0]
        if settings.channel_coefficients:
            coefficient_limit = np.maximum(2.0, 2 * abs(self._prior_coefficients))
            lower = [*-coefficient_limit, math.log(settings.tau_scale_min), -3.0]
            upper = [*coefficient_limit, math.log(settings.tau_scale_max), 3.0]
        self.last_parameter_diagnostic['fit_attempted'] = True
        try:
            fitted = least_squares(residual, self._parameters, bounds=(lower, upper), loss="soft_l1", max_nfev=40)
        except (ValueError, OverflowError, FloatingPointError) as exc:
            self.last_parameter_diagnostic.update(status="fit_outside_numeric_domain", reason=str(exc))
            return
        if not fitted.success or not np.isfinite(fitted.x).all():
            self.last_parameter_diagnostic["status"] = "fit_unresolved"
            return
        # Reject a numerically rank-deficient dynamic response, including a
        # settled constant where gain, time constant and bias are confounded.
        jacobian = fitted.jac[: len(training)]
        singular = np.linalg.svd(jacobian, compute_uv=False)
        rank_threshold = 0.003 if settings.channel_coefficients else 0.01
        if len(singular) < len(self._parameters) or singular[-1] < rank_threshold * singular[0]:
            self.last_parameter_diagnostic["status"] = "parameters_not_separable"
            return
        step = math.log1p(settings.maximum_relative_step)
        candidate = self._parameters.copy()
        limits = np.r_[
            np.full(len(candidate) - 2, settings.maximum_relative_step if settings.channel_coefficients else step),
            step,
            0.25,
        ]
        candidate += np.clip(fitted.x - candidate, -limits, limits)
        actual = np.array([r["measurement"] for r in validation])
        before = float(np.mean((self._prepared_prediction(prepared_validation, self._parameters) - actual) ** 2))
        after = float(np.mean((self._prepared_prediction(prepared_validation, candidate) - actual) ** 2))
        if after >= before * (1 - settings.validation_improvement_fraction) or before - after < 0.0025:
            self.last_parameter_diagnostic.update(status="heldout_no_improvement", before_mse=before, after_mse=after)
            return
        old_nominal = self.predict_window(start, end)
        self.adapter.coefficients = self._coefficients_for(candidate)
        self.adapter.tau = self._prior_tau * math.exp(candidate[-2])
        self._parameters = candidate
        self._workpoint_grid = None
        # Preserve the same-window augmented output when the nominal model
        # changes, then let the existing observer consume the new innovation.
        nominal_shift = self.predict_window(start, end) - old_nominal
        limit = self.model_observer.settings.correction_limit_um
        self.model_observer.state[0] = float(np.clip(self.model_observer.state[0] - nominal_shift, -limit, limit))
        self.parameter_version += 1
        diagnostic = dict(
            context,
            fit_attempted=True,
            status="updated",
            version=self.parameter_version,
            window_end=end,
            gain_scale=self._gain_scale(candidate),
            tau_s=self.adapter.tau,
            nuisance_fit_bias_um=float(candidate[-1]),
            before_mse=before,
            after_mse=after,
            training_window_ends=[r["end"] for r in training],
            validation_window_ends=[r["end"] for r in validation],
            committed_transaction_ids=[r.transaction_id for r in records],
            model_coefficients=self.adapter.coefficients.tolist(),
            updated_before_mpc_solve=True,
        )
        self.last_parameter_diagnostic = diagnostic
        self.parameter_updates.append(diagnostic)
