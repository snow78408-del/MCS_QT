"""Finite-window engineering checks for bounded fluctuations and centre drift."""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..optimization.models import OptimizationObservation


@dataclass(frozen=True)
class SteadyWindowMetrics:
    mean_um: float
    trend_excursion_um: float
    residual_noise_um: float
    combined_cv_percent: float | None


def steady_window_metrics(observations: list[OptimizationObservation]) -> SteadyWindowMetrics:
    """Equal-duration period means; do not count frames as independent droplets.

    A linear trend distinguishes a changing centre from an alternating signal.
    Residual scatter supplies an engineering noise allowance, not a statistical
    confidence guarantee or proof of stationarity from three observations.
    """
    values=[o.diameter_um for o in observations]
    if len(values)<2 or any(v is None or not math.isfinite(v) or v<=0 for v in values):
        raise ValueError("At least two finite positive period means required")
    n=len(values);mean=sum(values)/n;center=(n-1)/2
    denominator=sum((i-center)**2 for i in range(n))
    slope=sum((i-center)*(v-mean) for i,v in enumerate(values))/denominator
    residuals=[v-mean-slope*(i-center) for i,v in enumerate(values)]
    # Two-period legacy configurations cannot estimate residual noise; use
    # only the declared drift floor until more periods are configured.
    noise=math.sqrt(sum(r*r for r in residuals)/(n-2)) if n>2 else 0.
    cvs=[o.diameter_cv_percent for o in observations]
    combined=None
    if all(c is not None and math.isfinite(c) and c>=0 for c in cvs):
        variance=sum((v*c/100)**2+(v-mean)**2 for v,c in zip(values,cvs))/n
        combined=100*math.sqrt(variance)/mean
    return SteadyWindowMetrics(mean,abs(slope)*(n-1),noise,combined)
