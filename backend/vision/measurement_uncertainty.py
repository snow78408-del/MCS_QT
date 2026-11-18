"""Propagate empirical optical error to conditional plug diameter feedback."""
from __future__ import annotations

import math

from .plug_geometry import DEFAULT_END_CORRECTION_WIDTHS


def diameter_error_allowance(lengths, diameters, width: float, error_model: dict | None) -> float | None:
    """First-order error allowance, shared across frames, not a confidence bound.

    The endpoint error can be systematic. Repeated frames must not divide this
    allowance by sqrt(frame_count). Channel geometry uncertainty is separate.
    """
    if error_model is None:
        return None
    relative = float(error_model['relative_length_allowance'])
    if not math.isfinite(relative) or relative < 0 or not math.isfinite(width) or width <= 0:
        raise ValueError('Finite nonnegative optical error and positive width required')
    if len(lengths) != len(diameters):
        raise ValueError('Matched optical lengths and diameters required')
    allowances = []
    for length, diameter in zip(lengths, diameters):
        filled = length-DEFAULT_END_CORRECTION_WIDTHS*width
        if not math.isfinite(length) or not math.isfinite(diameter) or filled <= 0 or diameter <= 0:
            raise ValueError('Positive valid plug lengths and diameters required')
        allowances.append(diameter*length*relative/(3*filled))
    return max(allowances) if allowances else None
