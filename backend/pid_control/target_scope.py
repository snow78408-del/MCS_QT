"""Conditional target scope of the current predictor, not a chip-range certificate."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .predictive_feedback import PredictiveFeedbackController


def assess_target_scope(controller: PredictiveFeedbackController, target_um: float, *, grid_size: int = 31) -> dict:
    if (isinstance(target_um, bool) or not math.isfinite(target_um) or target_um <= 0
            or type(grid_size) is not int or not 5 <= grid_size <= 101):
        raise ValueError("positive finite requested target and bounded scope grid required")
    if controller.baseline_output is None:
        raise ValueError("a measured baseline is required before assessing target scope")
    if controller.response_path is not None:
        points = controller.response_path.candidates(controller.domain)
        kind = "measured_local_path"
    else:
        points = [np.array([a, b])
                  for a in np.linspace(controller.domain.q1_min, controller.domain.q1_max, grid_size)
                  for b in np.linspace(controller.domain.q2_min, controller.domain.q2_max, grid_size)]
        points.extend(np.asarray(point) for point in controller.adapter.points)
        kind = "supported_private_model" if controller.enforce_model_support else "declared_model_domain"
    points = [point for point in points if controller._flow_allowed(point)]
    if not points:
        raise ValueError("current model scope has no feasible sampled operating point")
    bias = controller.model_observer.bias_um if controller.model_observer is not None else controller.integral_bias
    offset = controller.baseline_output - controller.static_diameter((controller.anchor.q1, controller.anchor.q2)) + bias
    values = np.array([controller.static_diameter(point) + offset for point in points])
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("current model scope has invalid diameter predictions")
    tolerance = (target_um * controller.target_relative_tolerance if controller.target_relative_tolerance is not None
                 else controller.config.diameter_deadband)
    lower, upper = float(values.min()), float(values.max())
    center_supported = lower <= target_um <= upper
    band_overlap = upper >= target_um - tolerance and lower <= target_um + tolerance
    nearest = int(np.argmin(abs(values - target_um)))
    return dict(requested_target_um=float(target_um), acceptance_band_um=[target_um - tolerance, target_um + tolerance],
                nominal_sampled_diameter_range_um=[lower, upper], target_center_in_nominal_span=center_supported,
                status="nominal_center_supported" if center_supported else "band_overlap_only" if band_overlap
                else "outside_current_model_scope", scope_kind=kind, sampled_points=len(points),
                nearest_nominal_flow_ul_min=points[nearest].tolist(), nearest_nominal_diameter_um=float(values[nearest]),
                interpretation="finite-grid model estimate; no continuous physical reachability claim",
                whole_chip_range_verified=False, live_control_qualification_granted=False)
