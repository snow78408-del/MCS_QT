"""Causal, hypothesis-pruned Bayesian change-point inference for offline studies."""
from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln, logsumexp


class BayesianChangeDetector:
    """Normal/inverse-gamma segments and Student-t posterior predictions.

    A change occurs BEFORE the current observation; run lengths count observed
    labels, not elapsed slots. Missing slots advance the hazard without adding
    an observation. Pruning and the persistence alarm are engineering choices,
    not a calibrated diagnosis or a claim of exact unbounded BOCPD inference.
    """

    def __init__(self, *, hazard: float = .02, maximum_hypotheses: int = 64,
                 alarm_probability: float = .8, minimum_observations: int = 6) -> None:
        if (not math.isfinite(hazard) or not 0 < hazard < 1 or type(maximum_hypotheses) is not int
                or not 4 <= maximum_hypotheses <= 256 or not math.isfinite(alarm_probability)
                or not 0 < alarm_probability < 1 or type(minimum_observations) is not int or minimum_observations < 2):
            raise ValueError("bounded Bayesian change-detection settings required")
        self.hazard = hazard
        self.maximum_hypotheses = maximum_hypotheses
        self.alarm_probability = alarm_probability
        self.minimum_observations = minimum_observations
        self.run_lengths = np.empty(0, dtype=int)
        self.log_weights = np.empty(0)
        self.mu = self.kappa = self.alpha = self.beta = np.empty(0)
        self.slots = self.observations = self.alarms = self._missing = 0
        self._previous_z = 0.
        self._last_alarm = -minimum_observations
        self.short_run_probability = self.change_probability = self.discarded_probability = 0.

    @staticmethod
    def _predictive(z, mu, kappa, alpha, beta):
        degrees = 2 * alpha
        scale2 = beta * (kappa + 1) / (alpha * kappa)
        return (gammaln((degrees + 1) / 2) - gammaln(degrees / 2)
                - .5 * np.log(degrees * np.pi * scale2)
                - (degrees + 1) / 2 * np.log1p((z - mu) ** 2 / (degrees * scale2)))

    @staticmethod
    def _updated(z, mu, kappa, alpha, beta):
        return ((kappa * mu + z) / (kappa + 1), kappa + 1, alpha + .5,
                beta + .5 * kappa / (kappa + 1) * (z - mu) ** 2)

    def observe(self, innovation: float, uncertainty: float, *, missing: bool = False) -> bool:
        if (not math.isfinite(innovation) or not math.isfinite(uncertainty) or uncertainty <= 0
                or type(missing) is not bool):
            raise ValueError("finite innovation and positive normalization required")
        self.slots += 1
        if missing:
            self._missing += 1
            self._previous_z = 0.
            return False
        z = float(np.clip(innovation / uncertainty, -50., 50.))
        prior = (np.array([0.]), np.array([.1]), np.array([2.]), np.array([2.]))
        if not self.observations:
            self.run_lengths = np.array([1])
            self.log_weights = np.array([0.])
            self.mu, self.kappa, self.alpha, self.beta = self._updated(z, *prior)
        else:
            log_survival = (self._missing + 1) * math.log1p(-self.hazard)
            hazard = -math.expm1(log_survival)
            prior_prediction = float(self._predictive(z, *prior)[0])
            growth = self.log_weights + log_survival + self._predictive(z, self.mu, self.kappa, self.alpha, self.beta)
            changed = math.log(hazard) + prior_prediction
            log_weights = np.r_[changed, growth]
            log_weights -= logsumexp(log_weights)
            lengths = np.r_[1, self.run_lengths + 1]
            new_parameters = self._updated(z, *prior)
            grown_parameters = self._updated(z, self.mu, self.kappa, self.alpha, self.beta)
            parameters = [np.r_[new, grown] for new, grown in zip(new_parameters, grown_parameters)]
            self.change_probability = float(math.exp(log_weights[0]))
            keep = np.argsort(log_weights)[-self.maximum_hypotheses:]
            retained = float(np.exp(log_weights[keep]).sum())
            self.discarded_probability = max(0., 1. - retained)
            self.run_lengths = lengths[keep]
            self.log_weights = log_weights[keep] - math.log(retained)
            self.mu, self.kappa, self.alpha, self.beta = [p[keep] for p in parameters]
        self.observations += 1
        self._missing = 0
        self.short_run_probability = float(np.exp(self.log_weights[self.run_lengths <= 3]).sum())
        persistent_sign = abs(z) >= 1. and abs(self._previous_z) >= 1. and z * self._previous_z > 0
        alarm = bool(self.observations >= self.minimum_observations and persistent_sign
                     and self.short_run_probability >= self.alarm_probability
                     and self.slots - self._last_alarm >= self.minimum_observations)
        self._previous_z = z
        if alarm:
            self.alarms += 1
            self._last_alarm = self.slots
        return alarm

    @property
    def evidence(self) -> dict:
        return dict(method="pruned_bayesian_change_point", change_probability=self.change_probability,
                    short_run_probability=self.short_run_probability, hypotheses=len(self.run_lengths),
                    discarded_probability=self.discarded_probability, observations=self.observations,
                    elapsed_slots=self.slots, alarms=self.alarms, confidence_calibrated=False)
