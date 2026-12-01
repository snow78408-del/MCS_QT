"""Finite-grid experimental design for goal-directed steady calibration."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from scipy.special import logsumexp, ndtr, ndtri

from .local_transition_goal import Flow, TransitionReference
from .models import valid_flows
from .steady_goal_transfer import _coordinates
from .steady_specialization import SteadyNode


LOCAL_LENGTH_LOG_FLOW = .16
LOCAL_SCALE_LOG_LENGTH = .10
OBSERVATION_FLOOR_LOG = .005
NEXT_MEASUREMENT_DISCOUNT = .8
_QUADRATURE = ((.1127016654, 5 / 18), (.5, 8 / 18), (.8872983346, 5 / 18))


@dataclass(frozen=True)
class CalibrationBelief:
    """One jointly distributed response curve per component of a Gaussian mixture."""

    means: np.ndarray
    covariance: np.ndarray
    log_weights: np.ndarray
    noise: float

    @property
    def weights(self) -> np.ndarray:
        return np.exp(self.log_weights)

    def predictive_sd(self) -> np.ndarray:
        variance = np.diagonal(self.covariance, axis1=1, axis2=2)
        return np.sqrt(np.maximum(variance, 0.) + self.noise**2)

    def observe(self, index: int, value: float, noise: float | None = None) -> CalibrationBelief:
        measurement_noise = self.noise if noise is None else max(noise, OBSERVATION_FLOOR_LOG)
        cross_covariance = self.covariance[:, :, index]
        variance = np.maximum(self.covariance[:, index, index], 0.) + measurement_noise**2
        error = value - self.means[:, index]
        means = self.means + cross_covariance * (error / variance)[:, None]
        covariance = self.covariance - (cross_covariance[:, :, None] * cross_covariance[:, None, :]
                                        / variance[:, None, None])
        log_weights = self.log_weights - .5 * (np.log(variance) + error**2 / variance)
        return CalibrationBelief(means, covariance, log_weights - logsumexp(log_weights), self.noise)

    def band_probabilities(self, band: tuple[float, float]) -> np.ndarray:
        sd = self.predictive_sd()
        inside = ndtr((band[1] - self.means) / sd) - ndtr((band[0] - self.means) / sd)
        return self.weights @ inside


def initial_belief(start: SteadyNode, grid: Sequence[Flow],
                   reference: TransitionReference | None = None) -> CalibrationBelief:
    """Anchor priors on the measured start. Expert curves share a latent identity across flows."""
    if start.flow not in grid or len(set(grid)) != len(grid) or any(not valid_flows(q) for q in grid):
        raise ValueError("A measured start and unique eligible grid settings are required")
    if reference is not None and any(
            shape.chip == start.chip or (shape.domain, shape.quality_scope) != (start.domain, start.quality_scope)
            for shape in reference.shapes):
        raise ValueError("The complete replay chip must be excluded from a compatible reference")

    coordinates = _coordinates(np.asarray(grid))
    distances = np.linalg.norm(coordinates[:, None, :] - coordinates[None, :, :], axis=2)
    scaled = math.sqrt(3.) * distances / LOCAL_LENGTH_LOG_FLOW
    kernel = (1 + scaled) * np.exp(-scaled)
    anchor = grid.index(start.flow)
    baseline = math.log(start.mean_ratio)
    noise = max(start.standard_error / start.mean_ratio, OBSERVATION_FLOOR_LOG)
    conditional = kernel - np.outer(kernel[:, anchor], kernel[anchor, :])
    local_sd = LOCAL_SCALE_LOG_LENGTH * np.sqrt(np.maximum(0., np.diag(conditional)))
    unit_sd = np.sqrt(np.maximum(1e-12, np.diag(conditional)))
    correlation = conditional / np.outer(unit_sd, unit_sd)
    means, covariances = [np.full(len(grid), baseline)], [LOCAL_SCALE_LOG_LENGTH**2 * conditional + noise**2]

    for shape in reference.shapes if reference is not None else ():
        values = shape(np.asarray(grid))
        if not np.isfinite(values[anchor]) or np.isfinite(values).sum() < 2:
            continue
        known = np.isfinite(values)
        means.append(np.where(known, baseline + values - values[anchor], baseline))
        scale = local_sd.copy()
        for index in np.flatnonzero(known):
            if index != anchor:
                scale[index] = reference.scale(shape.chip, coordinates[anchor], coordinates[index])
        # A donor only contributes a historical curve on settings within its support.
        # Outside that region, use the same private uncertainty and sever donor correlations.
        partition = known[:, None] == known[None, :]
        covariances.append(correlation * np.outer(scale, scale) * partition + noise**2)
    return CalibrationBelief(np.asarray(means), np.asarray(covariances),
                             np.full(len(means), -math.log(len(means))), noise)


def choose_calibration_index(belief: CalibrationBelief, band: tuple[float, float],
                             candidates: Sequence[int], successors: dict[int, list[int]]) -> int:
    """Score a measurement by current target entry and value of one further measurement."""
    if not candidates:
        raise ValueError("At least one reachable unmeasured setting is required")
    direct = belief.band_probabilities(band)
    sd = belief.predictive_sd()

    def score(index: int) -> tuple[float, float]:
        following = successors.get(index, [])
        if not following:
            return float(direct[index]), float(direct[index])
        expected = 0.
        for mean, sigma, weight in zip(belief.means[:, index], sd[:, index], belief.weights):
            below, above = ndtr((np.asarray(band) - mean) / sigma)
            # Condition only on observations which miss now. The exact probability
            # of hitting on the current measurement is already in direct[index].
            for lower, upper in ((0., below), (above, 1.)):
                mass = weight * (upper - lower)
                if mass < 1e-10:
                    continue
                for quantile, quadrature_weight in _QUADRATURE:
                    observation = mean + sigma * ndtri(lower + quantile * (upper - lower))
                    updated = belief.observe(index, float(observation))
                    expected += mass * quadrature_weight * float(np.max(updated.band_probabilities(band)[following]))
        return float(direct[index] + NEXT_MEASUREMENT_DISCOUNT * expected), float(direct[index])

    return max(candidates, key=score)
