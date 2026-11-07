from __future__ import annotations

from dataclasses import replace
import numpy as np

from backend.optimization import BayesianOptimizationConfig, OptimizationObservation
from backend.optimization.constrained_search import QualityConstrainedOptimizer, laplace_feasibility


def optimizer() -> QualityConstrainedOptimizer:
    return QualityConstrainedOptimizer(BayesianOptimizationConfig(target_diameter_um=70., q1_min=40., q1_max=100.,
        q2_min=10., q2_max=25., measured_response_delay_ms=1000., settling_time_ms=2000.,
        response_delay_source="synthetic_fixture", acquisition_candidates=64), initial_point=(60., 20.))


def observation(candidate, **kwargs):
    return replace(OptimizationObservation(candidate.candidate_id, candidate.q1, candidate.q2, 70., 10., 2., 20,
        period_count=3, diameter_standard_error_um=.01, maximum_period_cv_percent=2.,
        maximum_period_invalid_fraction=.02, invalid_fraction=.02), **kwargs)


def test_logistic_gp_ranks_observed_quality_and_keeps_unknown_uncertainty():
    x = np.array([[.1, .2], [.15, .2], [.8, .8], [.85, .8]])
    p = laplace_feasibility(x, np.array([1, 1, 0, 0]), np.array([[.12, .2], [.82, .8]]))
    assert 0 < p[1] < .5 < p[0] < 1
    assert laplace_feasibility(np.empty((0, 2)), np.empty(0), np.array([[.5, .5]]))[0] == .5


def test_bad_sensor_data_never_becomes_a_negative_physical_quality_label():
    bo = optimizer(); c = bo.ask()
    bo.tell(observation(c, measurement_valid=False))
    assert bo.status().invalid_observation_count == 1
    assert bo.quality_probability(np.array([[60., 20.]]))[0] == .5


def test_low_feasibility_does_not_weaken_target_confirmation_gates():
    bo = optimizer(); c = bo.ask()
    bo.tell(observation(c, diameter_cv_percent=20., maximum_period_cv_percent=20.))
    assert bo.status().confirmation_count == 0 and not bo.status().completed
    assert bo.quality_probability(np.array([[60., 20.]]))[0] < .5


def test_missing_worst_period_metrics_cannot_train_a_positive_quality_site():
    bo = optimizer(); c = bo.ask()
    bo.tell(observation(c, maximum_period_cv_percent=None, maximum_period_invalid_fraction=None))
    assert bo.quality_probability(np.array([[60., 20.]]))[0] == .5


def test_confirming_same_point_does_not_pretend_repeated_windows_are_independent_gp_sites():
    bo = optimizer(); c = bo.ask(); bo.tell(observation(c))
    a = bo.quality_probability(np.array([[60., 20.]]))[0]
    c = bo.ask(); bo.tell(observation(c))
    assert bo.quality_probability(np.array([[60., 20.]]))[0] == a
