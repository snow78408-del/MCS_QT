import numpy as np
import pytest

from tools.probabilistic_response_lab import state_prediction, interval, interval_score, fit_distribution, predict_package


def test_student_update_limits_isolated_spike():
    plan = np.full(30, 70.)
    history = [70., 70., 70., 100.]
    robust = state_prediction(plan, 70., history, 10, 'student_level')
    normal = state_prediction(plan, 70., history, 10, 'normal_level_fast')
    assert 70 < robust < normal


def test_missing_slots_advance_trend_and_target():
    plan = np.arange(70., 100.)
    assert state_prediction(plan, 70., [None]*3, 30, 'normal_level_fast') == 75.
    with pytest.raises(ValueError):
        state_prediction(plan, 70., [70.]*25, 60, 'log_level')
    with pytest.raises(ValueError):
        state_prediction(plan, 70., [0.], 10, 'log_level')


def test_interval_error_sign_and_log_transform():
    bounds = interval(dict(family='normal', parameters=[.1, .001]), 70., 70.)
    assert 76 < bounds[0] < bounds[1] < 78
    bounds = interval(dict(family='lognormal', parameters=[np.log(2), .001]), 70., 70.)
    assert 139 < bounds[0] < bounds[1] < 141


def test_interval_score_penalizes_misses_and_width():
    y = np.array([10.])
    assert interval_score(y, np.array([9.]), np.array([11.]))[0] == 2
    assert interval_score(y, np.array([11.]), np.array([12.]))[0] == 21


def test_distribution_fit_is_finite_for_realistic_residuals():
    x = np.random.default_rng(3).normal(0, .02, 100)
    rows = [dict(errors=x.tolist(), log_ratios=np.log1p(x).tolist())]
    for family in ('normal', 'student4', 'skewnormal', 'lognormal'):
        fitted = fit_distribution(rows, family)
        a, b = interval(fitted, 70., 70.)
        assert 0 < a < b and np.isfinite([a,b]).all()


def test_package_uses_only_completed_history_and_preserves_time():
    package = dict(schema='probabilistic-response-lab-v1', flow_model=None,
                   policy={'30':'normal_level_fast'}, distributions={'30':{'normal':dict(family='normal', parameters=[0,.02])}})
    result = predict_package(package, base=70., q_before=[70,20], q_after=[70,25], completed_bins=[71.,None], horizon_s=30)
    assert result['target_interval_s'] == [40,50]
    assert result['predicted_length_px'] == state_prediction(np.full(30,70.),70.,[71.,None],30,'normal_level_fast')
    assert result['candidate_90_percent_ranges']['normal'][0] < result['predicted_length_px']
