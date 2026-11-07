"""Conditional geometric sensitivity; no optical calibration is inferred here."""
from __future__ import annotations

import math

from .plug_geometry import effective_area_px2


def diameter_bounds(*, length_px: tuple[float, float], scale_um_per_px: tuple[float, float],
                    height_um: tuple[float, float], width_um: tuple[float, float],
                    correction: tuple[float, float] = (1., 1.)) -> tuple[float, float]:
    """Conservative interval arithmetic, including the shared width's two effects.

    Area increases in either positive cross-section dimension. Filled axial
    extent is bounded separately, retaining an enclosure even when extrema
    of area and end correction cannot occur at the same width.
    """
    for pair in (length_px, scale_um_per_px, height_um, width_um, correction):
        if len(pair) != 2 or not all(math.isfinite(v) and v > 0 for v in pair) or pair[0] > pair[1]:
            raise ValueError("Positive ordered finite uncertainty bounds required")
    extent = (length_px[0] * scale_um_per_px[0] - width_um[1] / 3,
              length_px[1] * scale_um_per_px[1] - width_um[0] / 3)
    if extent[0] <= 0:
        raise ValueError("Uncertainty includes a nonphysical plug extent")
    areas = (effective_area_px2(height_um[0], width_um[0]),
             effective_area_px2(height_um[1], width_um[1]))
    return tuple((6 * c * a * e / math.pi) ** (1 / 3)
                 for c, a, e in zip(correction, areas, extent))


def sensitivity_budget(length_px: float, scale_um_per_px: float, *, height_um: float = 50.,
                       width_um: float = 50., length_error_px: float = 0.,
                       scale_relative_error: float = 0., height_error_um: float = 0.,
                       width_error_um: float = 0., correction_relative_error: float = 0.) -> dict:
    """One-factor and joint sensitivity for explicitly supplied error scenarios."""
    centers = dict(length_px=length_px, scale_um_per_px=scale_um_per_px,
                   height_um=height_um, width_um=width_um, correction=1.)
    errors = dict(length_px=length_error_px, scale_um_per_px=scale_um_per_px * scale_relative_error,
                  height_um=height_error_um, width_um=width_error_um, correction=correction_relative_error)
    if any(not math.isfinite(v) or v < 0 for v in errors.values()):
        raise ValueError("Finite nonnegative sensitivity scenarios required")
    nominal = {k: (v, v) for k, v in centers.items()}
    diameter_bounds(**nominal)
    bounds = {k: (centers[k] - errors[k], centers[k] + errors[k]) for k in centers}
    cases = {}
    for name in centers:
        case = dict(nominal, **{name: bounds[name]})
        lo, hi = diameter_bounds(**case)
        cases[name] = [lo, hi]
    return dict(nominal_diameter_um=diameter_bounds(**nominal)[0],
                individual_scenario_ranges_um=cases, combined_scenario_range_um=diameter_bounds(**bounds),
                scenarios=errors, physical_scale_certified=False, confidence_interval=False,
                note="Conditional on supplied physical geometry, scale and plug formula; scenarios are not measured calibration uncertainty.")
