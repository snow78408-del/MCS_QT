from __future__ import annotations

import pytest

from backend.optimization import OptimizationObservation
from backend.orchestrator.steady_window import steady_window_metrics


def observations(values,cv=1.):
    return [OptimizationObservation(1,50.,20.,x,10.,cv,10) for x in values]


def test_bounded_oscillations_have_no_centre_drift():
    m=steady_window_metrics(observations([73.,77.,73.,77.,73.]))
    assert m.trend_excursion_um==pytest.approx(0.)
    assert m.combined_cv_percent<5.


def test_monotonic_motion_is_drift_even_with_small_within_window_cv():
    m=steady_window_metrics(observations([71.,73.,75.,77.,79.]))
    assert m.trend_excursion_um==pytest.approx(8.)
    assert m.residual_noise_um==pytest.approx(0.)


def test_between_period_fluctuation_is_not_hidden_by_tiny_within_period_cv():
    m=steady_window_metrics(observations([60.,90.,60.],cv=.1))
    assert m.trend_excursion_um==0.
    assert m.combined_cv_percent>5.


def test_unknown_dispersion_does_not_turn_into_zero_dispersion():
    assert steady_window_metrics(observations([75.,75.,75.],cv=None)).combined_cv_percent is None
    with pytest.raises(ValueError):steady_window_metrics(observations([75.,float('nan'),75.]))


def test_legacy_two_period_window_is_supported_without_inventing_noise():
    m=steady_window_metrics(observations([74.,75.]))
    assert m.trend_excursion_um==1. and m.residual_noise_um==0.
