from copy import deepcopy

import numpy as np
import pytest

from tools.historical_adaptive_prediction import fit_past, predict, predict_from_history


def pair(date: str, size: float) -> dict:
    return dict(date=date, group=date+'/a', uid=date+'/a', q0=np.array([70., 20.]),
                q1=np.array([70., 25.]), base=70., pre=np.full(30, 70.), post=np.full(30, size))


def test_future_dates_cannot_change_fitted_model():
    pairs = [pair('20261016', 65.), pair('20261026', 60.)]
    expected = fit_past(pairs, '20261026')
    pairs[-1]['post'][:] = 10000.
    assert fit_past(pairs, '20261026') == expected
    assert expected['full']['training_groups'] == ['20261016/a']


def test_missing_bins_keep_forecast_time_and_last_value():
    planned = np.arange(70., 100.)
    assert predict(planned, 70., [72., None, 75.], 30, 'flow') == 75.
    assert predict(planned, 70., [72., None, 75.], 30, 'last') == 75.
    assert predict(planned, 70., [72., None], 10, 'last') == 72.
    with pytest.raises(ValueError):
        predict(planned, 70., [72.] * 25, 60, 'flow')


def test_positive_drift_extrapolates_without_unbounded_spike():
    planned = np.full(30, 70.)
    history = [70., 70.5, 71., 71.5, 72., 72.5]
    assert predict(planned, 70., history, 60, 'drift') > predict(planned, 70., history, 60, 'offset')
    assert predict(planned, 70., [70., 70., 70., 10000.], 60, 'drift') < 75.


def test_callable_api_does_not_mutate_history_or_model():
    package = dict(schema='historical-adaptive-offline-v1', models=dict(full=None, q2=None),
                   policy={'10': 'offset'}, error_radius_relative={'10': .05})
    original = deepcopy(package)
    history = [71., None, 72.]
    result = predict_from_history(package, base=70., q_before=[70, 20], q_after=[70, 25], completed_bins=history)
    assert result['target_interval_s'] == [30, 40]
    assert result['empirical_error_range_px'][0] < result['predicted_length_px']
    assert package == original and history == [71., None, 72.]
    with pytest.raises(ValueError):
        predict_from_history(package, base=70., q_before=[0, 20], q_after=[70, 25], completed_bins=[])
