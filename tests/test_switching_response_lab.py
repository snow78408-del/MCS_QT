import numpy as np

from tools.switching_response_lab import forecast_history


def test_confirmed_reset_rejects_one_spike_but_tracks_persistent_step():
    plan = np.full(30,70.)
    spike = forecast_history(plan,70.,[70.,70.,80.],10,'reset_confirmed')
    step = forecast_history(plan,70.,[70.,70.,80.,80.],10,'reset_confirmed')
    assert not spike['events']
    assert step['events'][0]['available_at_s'] == 40
    assert step['predicted_length_px'] == 80.


def test_mixing_does_not_score_unmatured_long_horizon():
    plan = np.full(30,70.)
    result = forecast_history(plan,70.,[80.,80.,80.,80.,80.],60,'adaptive_mix')
    np.testing.assert_allclose(result['weights'],[1/3]*3)
    matured = forecast_history(plan,70.,[80.]*7,60,'adaptive_mix')
    assert not np.allclose(matured['weights'],[1/3]*3)


def test_missing_breaks_confirmation_and_keeps_time():
    plan = np.full(30,70.)
    result = forecast_history(plan,70.,[80.,None,80.],30,'reset_confirmed')
    assert result['events'] == []
