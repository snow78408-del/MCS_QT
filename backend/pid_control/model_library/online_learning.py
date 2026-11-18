"""Numerical learners for offline causal experiments; no actuation or library writes."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class LearningSettings:
    coefficient_std: float = .25
    observation_std_log: float = .02
    scalar_regularization: float = .0001
    residual_alpha: float = .25
    cusum_allowance: float = .5
    cusum_threshold: float = 8.
    minimum_alarm_spacing: int = 3

    def __post_init__(self) -> None:
        positive = (self.coefficient_std, self.observation_std_log, self.scalar_regularization,
                    self.residual_alpha, self.cusum_allowance, self.cusum_threshold)
        if (not all(math.isfinite(v) and v > 0 for v in positive) or self.residual_alpha > 1
                or type(self.minimum_alarm_spacing) is not int or self.minimum_alarm_spacing < 1):
            raise ValueError("finite positive offline learning settings required")


class CoefficientPosterior:
    """Gaussian linear update around a frozen response prior.

    Covariance expresses declared model assumptions, not calibrated confidence.
    Repeated collinear observations leave the orthogonal prior unchanged.
    """

    def __init__(self, mean, settings: LearningSettings | None = None) -> None:
        self.settings = settings or LearningSettings()
        self.prior_mean = np.asarray(mean, float).copy()
        if self.prior_mean.ndim != 1 or not len(self.prior_mean) or not np.isfinite(self.prior_mean).all():
            raise ValueError("finite coefficient vector required")
        self.mean = self.prior_mean.copy()
        self.covariance = np.eye(len(self.mean)) * self.settings.coefficient_std ** 2
        self.information = np.zeros_like(self.covariance)
        self.updates = 0

    def forecast(self, features) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(features, float)
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("finite compatible regression features required")
        mean = x @ self.mean
        variance = np.einsum("...i,ij,...j->...", x, self.covariance, x)
        return mean, np.maximum(variance, 0.)

    def observe(self, features, observed_log_ratio: float, *, curve_slots: int) -> None:
        x = np.asarray(features, float)
        if (x.shape != self.mean.shape or not np.isfinite(x).all()
                or not math.isfinite(observed_log_ratio) or type(curve_slots) is not int or curve_slots < 1):
            raise ValueError("finite observation and declared curve-slot count required")
        # A curve has a fixed information budget, independent of how finely its
        # correlated time series was sampled. Missing slots do not add evidence.
        variance = self.settings.observation_std_log ** 2 * curve_slots
        cross = self.covariance @ x
        gain = cross / float(variance + x @ cross)
        mean = self.mean + gain * (observed_log_ratio - x @ self.mean)
        transition = np.eye(len(x)) - np.outer(gain, x)
        covariance = transition @ self.covariance @ transition.T + variance * np.outer(gain, gain)
        if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
            raise ValueError("nonfinite coefficient posterior update")
        self.mean = mean
        self.covariance = (covariance + covariance.T) / 2
        self.information += np.outer(x, x) / curve_slots
        self.updates += 1

    @property
    def evidence(self) -> dict:
        return dict(mean=self.mean.tolist(), covariance=self.covariance.tolist(), updates=self.updates,
                    feature_information_rank=int(np.linalg.matrix_rank(self.information, tol=1e-10)),
                    confidence_calibrated=False, physical_parameters_identified=False)


class RegularizedScale:
    def __init__(self, regularization: float = .0001) -> None:
        if not math.isfinite(regularization) or regularization <= 0:
            raise ValueError("positive scalar regularization required")
        self.regularization = regularization
        self.xx = self.xy = 0.
        self.count = 0

    def observe(self, nominal_log_ratio: float, observed_log_ratio: float) -> None:
        if not math.isfinite(nominal_log_ratio) or not math.isfinite(observed_log_ratio):
            raise ValueError("finite scalar observations required")
        self.xx += nominal_log_ratio ** 2
        self.xy += nominal_log_ratio * observed_log_ratio
        self.count += 1

    @property
    def scale(self) -> float:
        if not self.count:
            return 1.
        value = (self.xy / self.count + self.regularization) / (self.xx / self.count + self.regularization)
        return float(np.clip(value, .25, 4.))


class ResidualCUSUM:
    """Two-sided normalized-innovation detector; an alarm is not a fault diagnosis."""

    def __init__(self, settings: LearningSettings | None = None) -> None:
        self.settings = settings or LearningSettings()
        self.positive = self.negative = 0.
        self.index = 0
        self.last_alarm = -self.settings.minimum_alarm_spacing
        self.alarms = 0

    def observe(self, innovation: float, uncertainty: float, *, missing: bool = False) -> bool:
        if not math.isfinite(innovation) or not math.isfinite(uncertainty) or uncertainty <= 0:
            raise ValueError("finite innovation and positive normalization required")
        self.index += 1
        if missing:
            return False
        normalized = float(np.clip(innovation / uncertainty, -10., 10.))
        self.positive = max(0., self.positive + normalized - self.settings.cusum_allowance)
        self.negative = max(0., self.negative - normalized - self.settings.cusum_allowance)
        alarm = (max(self.positive, self.negative) > self.settings.cusum_threshold
                 and self.index - self.last_alarm >= self.settings.minimum_alarm_spacing)
        if alarm:
            self.positive = self.negative = 0.
            self.last_alarm = self.index
            self.alarms += 1
        return alarm


class CausalStepLearner:
    """One isolated step; receive each completed slot exactly once, in order."""

    methods = ("persistence", "nominal", "residual_ema", "scalar", "bayesian", "bayesian_regime")

    def __init__(self, coefficients, delta_features, *, tau_s: float, delay_s: float,
                 times_s, settings: LearningSettings | None = None) -> None:
        self.settings = settings or LearningSettings()
        self.coefficients = np.asarray(coefficients, float).copy()
        self.delta = np.asarray(delta_features, float).copy()
        self.times = np.asarray(times_s, float).copy()
        if (self.delta.shape != self.coefficients.shape or self.coefficients.ndim != 1
                or not np.isfinite(self.coefficients).all() or not np.isfinite(self.delta).all()
                or self.times.ndim != 1 or not len(self.times) or not np.isfinite(self.times).all()
                or self.times[0] < 0 or np.any(np.diff(self.times) <= 0)
                or not math.isfinite(tau_s) or tau_s <= 0 or not math.isfinite(delay_s) or delay_s < 0):
            raise ValueError("finite isolated-step model and ordered observation times required")
        self.tau = tau_s
        self.delay = delay_s
        self.posterior = CoefficientPosterior(self.coefficients, self.settings)
        self.regime_posterior = CoefficientPosterior(self.coefficients, self.settings)
        self.scalar = RegularizedScale(self.settings.scalar_regularization)
        self.detector = ResidualCUSUM(self.settings)
        self.last_index = -1
        self.last_log_ratio = self.residual = self.regime_bias = 0.
        self.regime_mode = False
        self.events: list[dict] = []

    def features_at(self, times) -> np.ndarray:
        times = np.asarray(times, float)
        if not np.isfinite(times).all() or np.any(times < 0):
            raise ValueError("finite nonnegative forecast times required")
        gain = -np.expm1(-np.maximum(times - self.delay, 0.) / self.tau)
        return gain[..., None] * self.delta

    def forecast(self, target_index: int) -> dict:
        if not self.last_index < target_index < len(self.times):
            raise ValueError("forecast target must be a future declared slot")
        x = self.features_at(self.times[target_index])
        nominal = float(x @ self.coefficients)
        bayes, variance = self.posterior.forecast(x)
        regime, regime_variance = self.regime_posterior.forecast(x)
        means = dict(persistence=self.last_log_ratio, nominal=nominal,
                     residual_ema=nominal + self.residual, scalar=nominal * self.scalar.scale,
                     bayesian=float(bayes), bayesian_regime=float(regime + self.regime_bias))
        if any(not math.isfinite(v) or abs(v) > 20 for v in means.values()):
            raise ValueError("unbounded offline log-length forecast")
        noise = self.settings.observation_std_log ** 2
        return dict(means=means, variances=dict(bayesian=float(variance + noise),
                                               bayesian_regime=float(regime_variance + noise)),
                    available_through_slot=self.last_index, confidence_calibrated=False)

    def observe_slot(self, index: int, log_ratio: float | None) -> None:
        if index != self.last_index + 1 or not 0 <= index < len(self.times):
            raise ValueError("each declared step slot must arrive once in sequence")
        if log_ratio is not None and not math.isfinite(log_ratio):
            raise ValueError("finite observed log length or an explicit missing slot required")
        self.last_index = index
        if log_ratio is None:
            self.detector.observe(0., 1., missing=True)
            return
        x = self.features_at(self.times[index])
        nominal = float(x @ self.coefficients)
        regime_prediction, regime_variance = self.regime_posterior.forecast(x)
        innovation = float(log_ratio - regime_prediction - self.regime_bias)
        unfinished = abs(float((self.delta - x) @ self.regime_posterior.mean))
        scale = math.sqrt(self.settings.observation_std_log ** 2 + float(regime_variance) + unfinished ** 2)
        alarm = self.detector.observe(innovation, scale)
        if alarm:
            self.regime_mode = True
            self.events.append(dict(slot=index, representative_time_s=float(self.times[index]),
                                    kind="unexplained_response_change", innovation_log=innovation))
        # The change-aware learner chooses parameter learning OR residual state
        # learning; it never explains the same innovation in both independently.
        if self.regime_mode:
            residual = float(log_ratio - regime_prediction)
            self.regime_bias += self.settings.residual_alpha * (residual - self.regime_bias)
        else:
            self.regime_posterior.observe(x, log_ratio, curve_slots=len(self.times))
        self.posterior.observe(x, log_ratio, curve_slots=len(self.times))
        self.scalar.observe(nominal, log_ratio)
        self.residual += self.settings.residual_alpha * (log_ratio - nominal - self.residual)
        self.last_log_ratio = log_ratio
