"""Opt-in research BO: expected improvement weighted by learned quality feasibility."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtr

from .optimizer import SafeBayesianOptimizer


def laplace_feasibility(x: np.ndarray, labels: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Logistic GP Laplace approximation; probabilities are not safety guarantees."""
    x, labels, query = np.asarray(x, float), np.asarray(labels, float), np.asarray(query, float)
    if (x.ndim != 2 or query.ndim != 2 or x.shape[1] != query.shape[1]
            or labels.shape != (len(x),) or not all(np.isfinite(a).all() for a in (x, labels, query))
            or not np.isin(labels, [0., 1.]).all()):
        raise ValueError("Invalid quality training data")
    if not len(x):
        return np.full(len(query), .5)
    kernel = SafeBayesianOptimizer._matern52(x, x) + np.eye(len(x)) * .01
    inverse = np.linalg.inv(kernel)

    def objective(f):
        probability = expit(f)
        return (.5 * f @ inverse @ f + np.sum(np.logaddexp(0, f) - labels * f),
                inverse @ f + probability - labels)

    result = minimize(objective, np.zeros(len(x)), jac=True, method="BFGS",
                      options=dict(maxiter=100, gtol=1e-6))
    if not np.isfinite(result.x).all() or np.linalg.norm(objective(result.x)[1], ord=np.inf) > 1e-4:
        # Unknown feasibility is preferable to silently treating a failed fit as safe.
        return np.full(len(query), .5)
    p = expit(result.x)
    covariance = np.linalg.inv(inverse + np.diag(p * (1 - p)))
    cross = SafeBayesianOptimizer._matern52(x, query)
    solved = inverse @ cross
    mean = cross.T @ inverse @ result.x
    variance = np.maximum(0., 1 - np.sum(cross * solved, axis=0)
                          + np.sum(solved * (covariance @ solved), axis=0))
    return expit(mean / np.sqrt(1 + np.pi * variance / 8))


class QualityConstrainedOptimizer(SafeBayesianOptimizer):
    """Explicit offline/experimental alternative; original hard success gates remain.

    Sensor failures are not evidence of a physical unstable region. Only valid
    windows with explicit worst-period quality metrics train the extra model.
    Initialization and confirmation still follow the original optimizer.
    """

    def quality_probability(self, candidates: np.ndarray) -> np.ndarray:
        grouped = {}
        for o in self._observations:
            if (o.period_count < self.config.evaluation_window_periods
                    or o.maximum_period_cv_percent is None or o.maximum_period_invalid_fraction is None
                    or not np.isfinite([o.maximum_period_cv_percent, o.maximum_period_invalid_fraction]).all()
                    or o.maximum_period_cv_percent < 0 or not 0 <= o.maximum_period_invalid_fraction <= 1):
                continue
            feasible = float(o.maximum_period_cv_percent <= self.config.maximum_diameter_cv_percent
                             and o.maximum_period_invalid_fraction <= self.config.maximum_invalid_fraction)
            key = (round(o.q1, 6), round(o.q2, 6))
            # Repeated frames/windows at the same point are not independent GP sites.
            grouped[key] = min(grouped.get(key, 1.), feasible)
        if not grouped:
            return np.full(len(candidates), .5)
        return laplace_feasibility(self._normalize(np.array(list(grouped))),
                                   np.array(list(grouped.values())), self._normalize(candidates))

    def _acquire_expected_improvement(self) -> tuple[float, float]:
        feasible = self._random_feasible(self.config.acquisition_candidates * 3)
        if len(feasible) < 32:
            raise RuntimeError("Feasible quality acquisition pool unavailable")
        candidates = np.asarray(feasible[:self.config.acquisition_candidates])
        x = self._normalize(np.asarray(self._x))
        query = self._normalize(candidates)
        y = np.asarray(self._y)
        y = (y - y.mean()) / max(float(y.std()), 1e-9)
        kernel = self._matern52(x, x) + np.eye(len(x)) * max(self.config.gp_noise, 1e-10)
        cross = self._matern52(x, query)
        solved = np.linalg.solve(kernel, cross)
        mean = cross.T @ np.linalg.solve(kernel, y)
        sigma = np.sqrt(np.maximum(1e-12, 1 - np.sum(cross * solved, axis=0)))
        improvement = y.min() - mean - .01
        z = improvement / sigma
        expected = improvement * ndtr(z) + sigma * np.exp(-z * z / 2) / np.sqrt(2 * np.pi)
        probability = self.quality_probability(candidates)
        weighted = expected * probability
        distance = np.linalg.norm(query[:, None] - x[None, :], axis=2)
        weighted[np.min(distance, axis=1) < 1e-4] = -np.inf
        index = int(np.argmax(weighted))
        self.last_quality_acquisition = dict(estimated_feasibility=float(probability[index]),
            expected_improvement=float(expected[index]), quality_model_is_calibrated=False)
        return tuple(map(float, candidates[index]))
