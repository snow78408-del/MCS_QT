"""Source-bound historical shapes and first-action steady setpoint inversion."""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median
from typing import Sequence

import numpy as np
from scipy.interpolate import LinearNDInterpolator, PchipInterpolator

from ...vision.plug_geometry import DEFAULT_END_CORRECTION_WIDTHS, equivalent_sphere_diameter_px
from .models import valid_flows
from .steady_specialization import SteadyNode


def _coordinates(flow: np.ndarray) -> np.ndarray:
    oil, water = np.asarray(flow, dtype=float).T
    return np.stack((np.log(oil / water), np.log(oil + water)), axis=-1)


class HistoricalShape:
    """One historical chip's local shape, with interpolation inside its measured path."""

    def __init__(self, nodes: Sequence[SteadyNode]) -> None:
        if len({(n.chip, n.domain, n.quality_scope) for n in nodes}) != 1:
            raise ValueError("A historical shape needs one chip and measurement definition")
        self.chip, self.domain, self.quality_scope = nodes[0].chip, nodes[0].domain, nodes[0].quality_scope
        self.nodes = tuple(nodes)
        points = np.array([n.flow for n in nodes])
        if len(points) < 2 or len(np.unique(points, axis=0)) != len(points):
            raise ValueError("Distinct historical flow settings required")
        self.origin = points[0]
        delta = points - self.origin
        _, singular, axes = np.linalg.svd(delta, full_matrices=False)
        self.rank = int(np.sum(singular > 1e-7))
        log_sizes = np.log([n.mean_ratio for n in nodes])
        if self.rank == 1:
            self.axis = axes[0]
            distance = delta @ self.axis
            order = np.argsort(distance)
            self.curve = PchipInterpolator(distance[order], log_sizes[order], extrapolate=False)
        else:
            self.curve = LinearNDInterpolator(_coordinates(points), log_sizes, rescale=True)

    def __call__(self, flows: np.ndarray) -> np.ndarray:
        if self.rank == 2:
            return self.curve(_coordinates(flows))
        delta = flows - self.origin
        distance = delta @ self.axis
        deviation = np.max(np.abs(delta - distance[:, None] * self.axis), axis=1)
        return np.where(deviation <= 1e-6, self.curve(distance), np.nan)


@dataclass(frozen=True)
class _AdaptedShape:
    shape: HistoricalShape
    offset: float
    local_gain_adjustment: np.ndarray
    matching_rmse: float
    weight: float


class SteadyGoalModel:
    """Fit the local change and retain distinct historical shape candidates."""

    def __init__(self, calibration: Sequence[SteadyNode],
                 history: Sequence[HistoricalShape] = (), *, match_scale_log: float = .02) -> None:
        if (len({(n.chip, n.domain, n.quality_scope) for n in calibration}) != 1
                or len({n.flow for n in calibration}) != len(calibration)
                or not math.isfinite(match_scale_log) or match_scale_log <= 0):
            raise ValueError("Distinct current-chip calibration settings and positive matching scale required")
        chip, domain, quality = calibration[0].chip, calibration[0].domain, calibration[0].quality_scope
        if any(h.chip == chip or (h.domain, h.quality_scope) != (domain, quality) for h in history):
            raise ValueError("Historical candidates must exclude this chip and match its measurement definition")
        if len({h.chip for h in history}) != len(history):
            raise ValueError("One candidate per historical chip task is required")
        self.reference = calibration[0].flow
        self.measured_flows = np.array([n.flow for n in calibration])
        values = np.log([n.mean_ratio for n in calibration])
        # Log flows span exactly one dimension on fixed-channel data. A fit cannot
        # learn the second sensitivity from a curved change of coordinates.
        delta = np.log(self.measured_flows / self.reference)
        coefficients = np.linalg.lstsq(np.column_stack((np.ones(len(delta)), delta)), values, rcond=1e-7)[0]
        self.intercept, self.slope = coefficients[0], coefficients[1:]
        self.direction_projector = np.linalg.pinv(delta, rcond=1e-7) @ delta
        self.uses_history = bool(history)
        self.measured_log_length = {n.flow: float(y) for n, y in zip(calibration, values)}
        self.rough_error_log = max(float(median(n.standard_error / n.mean_ratio for n in calibration)), .005)
        match_scale_log = max(match_scale_log, self.rough_error_log)
        adapted = []
        for candidate in history:
            reference_values = candidate(self.measured_flows)
            if not np.isfinite(reference_values).all():
                continue
            residuals = values - reference_values
            mean_offset = float(np.mean(residuals))
            # Leave one calibration node out when judging whether the historical
            # shape transfers. One node gives an offset and no shape score.
            rmse = (float(np.sqrt(np.mean((residuals - mean_offset)**2))) * len(values)/(len(values)-1)
                    if len(values) > 1 else 0.)
            # Fit the residual to the measured local directions after ranking
            # the history. With two anchors this preserves both measurements.
            offset, *correction = np.linalg.lstsq(
                np.column_stack((np.ones(len(delta)), delta)), residuals, rcond=1e-7)[0]
            adapted.append((candidate, float(offset), np.asarray(correction), rmse))
        best = min((row[3] for row in adapted), default=0.)
        self.experts = [_AdaptedShape(candidate, offset, correction, rmse,
                         math.exp(-(rmse**2 - best**2) / (2 * match_scale_log**2)))
                        for candidate, offset, correction, rmse in sorted(adapted, key=lambda row: (row[3], row[0].chip))]

    def predict(self, flows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return log-length center, between-candidate scale and number of candidates."""
        flows = np.asarray(flows, dtype=float)
        if flows.ndim != 2 or flows.shape[1] != 2 or any(not valid_flows(tuple(q)) for q in flows):
            raise ValueError("Valid oil/water flow pairs required")
        delta = np.log(flows / self.reference)
        if not self.uses_history:
            identified = np.linalg.norm(delta - delta @ self.direction_projector, axis=1) < 1e-7
            return (np.where(identified, self.intercept + delta @ self.slope, np.nan),
                    np.full(len(flows), self.rough_error_log), identified.astype(int))
        if not self.experts:
            return np.full(len(flows), np.nan), np.full(len(flows), np.nan), np.zeros(len(flows), int)
        estimates = np.stack([expert.shape(flows) + expert.offset + delta @ expert.local_gain_adjustment
                              for expert in self.experts])
        inside = np.isfinite(estimates)
        weights = np.where(inside, np.array([e.weight for e in self.experts])[:, None], 0.)
        totals = weights.sum(axis=0)
        covered = totals > 0
        weights[:, covered] /= totals[covered]
        estimates = np.where(inside, estimates, 0.)
        center = (weights * estimates).sum(axis=0)
        spread = np.sqrt((weights * (estimates - center)**2).sum(axis=0) + self.rough_error_log**2)
        return np.where(covered, center, np.nan), np.where(covered, spread, np.nan), (weights > 0).sum(axis=0)


def admissible_first_goals(measured_flows, candidate_readbacks: Sequence[tuple[float, float]], *,
                           start: tuple[float, float], target_um: float, width_um: float,
                           max_step_ul_min: float, tolerance_um: float) -> list[tuple[float, float]]:
    if (start not in measured_flows or not valid_flows(start)
            or not all(math.isfinite(x) and x > 0 for x in
                       (target_um, width_um, max_step_ul_min, tolerance_um))):
        raise ValueError("Positive target, geometry, movement limit and tolerance required")
    return sorted({start, *(tuple(q) for q in candidate_readbacks if valid_flows(tuple(q))
        and max(abs(a-b) for a, b in zip(q, start)) <= max_step_ul_min + 1e-7)})


def choose_first_goal(model: SteadyGoalModel, candidate_readbacks: Sequence[tuple[float, float]], *,
                      start: tuple[float, float], target_um: float, width_um: float,
                      max_step_ul_min: float, tolerance_um: float) -> dict:
    """Find a one-transaction encoded pair, retaining a separate hold option."""
    admissible = admissible_first_goals(
        model.measured_log_length, candidate_readbacks, start=start, target_um=target_um,
        width_um=width_um, max_step_ul_min=max_step_ul_min, tolerance_um=tolerance_um)
    center, spread, count = model.predict(np.asarray(admissible))
    # The present measured baseline is the anchor for a first-action experiment.
    hold_index = admissible.index(start)
    # Measured points take precedence over the interpolated outcome.
    for i, q in enumerate(admissible):
        if q in model.measured_log_length:
            center[i] = model.measured_log_length[q]
            spread[i] = model.rough_error_log
            count[i] = max(count[i], 1)
    cutoff = DEFAULT_END_CORRECTION_WIDTHS
    eligible = [(i, q) for i, q in enumerate(admissible) if count[i] > 0 and center[i] > math.log(cutoff)]
    if not eligible:
        return dict(status="unsupported", one_move_supported=False, flow=None, execute=False)

    def diameter(log_length):
        return equivalent_sphere_diameter_px(width_um * math.exp(log_length), width_um, width_um)

    options = []
    for i, q in eligible:
        predicted = diameter(center[i])
        lo = diameter(max(center[i] - spread[i], math.log(cutoff + 1e-10)))
        hi = diameter(center[i] + spread[i])
        options.append(dict(flow=list(q), oil_water_ratio=q[0]/q[1], total_ul_min=sum(q),
                            predicted_um=predicted, sensitivity_span_um=[lo, hi],
                            active_candidates=int(count[i]), moves=int(i != hold_index),
                            nominal_error_um=abs(predicted-target_um),
                            worst_sensitivity_error_um=max(abs(lo-target_um), abs(hi-target_um))))
    best_nominal = min(options, key=lambda row: (row["nominal_error_um"], row["moves"], row["oil_water_ratio"]))
    within = [row for row in options if row["nominal_error_um"] <= tolerance_um]
    best = min(within, key=lambda row: (row["moves"], row["nominal_error_um"],
                                       row["worst_sensitivity_error_um"], row["oil_water_ratio"])) if within else best_nominal
    return dict(**best, status="predicted_in_band" if within else "closest_outside_band",
                one_move_supported=bool(within and best["moves"] == 1), available_options=len(options), execute=False,
                sensitivity_is_calibrated=False)
