from __future__ import annotations

import numpy as np
import pytest

from tools.post_pump_unified_model import flow_basis
from tools.precision_dynamics_lab import feature, filtered_logs, fit_arx, forecast_arx, select_model


def synthetic_pairs() -> list[dict]:
    rows = []
    for i, (q0, q1) in enumerate([([50, 20], [70, 20]), ([70, 20], [70, 25]),
                                 ([80, 25], [60, 25]), ([70, 25], [70, 20])]):
        effect = (flow_basis(q1) - flow_basis(q0)) @ np.array([.03, -.05])
        x, post = 0., []
        for _ in range(30):
            x = .8 * x + effect
            post.append(60 * np.exp(x))
        rows.append(dict(uid=str(i), date="20261008", group=str(i), base=60., q0=np.array(q0),
                         q1=np.array(q1), pre=np.full(30, 60.), post=np.array(post)))
    return rows


def test_identifies_two_input_recursion_and_forecasts_without_post_observations():
    pairs = synthetic_pairs()
    model = fit_arx(pairs, ridge=1e-9)
    p = pairs[0]
    value = forecast_arx(model, pre=p["pre"], base=60., q0=p["q0"], q1=p["q1"], completed=[], horizon_s=60)
    assert value == pytest.approx(p["post"][5], abs=.002)
    assert model["input_change_rank"] == 2
    assert model["control_authorized"] is False


def test_filter_does_not_fill_missing_slots_or_use_future_values():
    a, _ = filtered_logs([60., None, 66.], 60., .2)
    b, _ = filtered_logs([60., None, 66., 1000.], 60., .2)
    np.testing.assert_allclose(a, b[:3], equal_nan=True)
    assert np.isnan(a[1])


def test_missing_observation_is_predicted_without_compressing_time():
    p = synthetic_pairs()[0]
    model = fit_arx(synthetic_pairs(), ridge=1e-9)
    value = forecast_arx(model, pre=p["pre"], base=60., q0=p["q0"], q1=p["q1"],
                         completed=[float(p["post"][0]), None], horizon_s=30)
    assert value == pytest.approx(p["post"][4], abs=.003)


def test_step_delay_and_invalid_history_are_explicit():
    np.testing.assert_allclose(feature([0.], 0, [70, 20], [70, 25], 1, 1, False), 0)
    assert np.any(feature([0.], 1, [70, 20], [70, 25], 1, 1, False) != 0)
    p = synthetic_pairs()[0]
    with pytest.raises(ValueError, match="positive"):
        forecast_arx(fit_arx(synthetic_pairs()), pre=p["pre"], base=60., q0=p["q0"], q1=p["q1"],
                     completed=[0.], horizon_s=10)
    with pytest.raises(ValueError, match="forecast contract"):
        forecast_arx(fit_arx(synthetic_pairs()), pre=p["pre"], base=60., q0=p["q0"], q1=p["q1"],
                     completed=[60.] * 29, horizon_s=30)


def test_single_date_uses_fixed_model_instead_of_selecting_on_future_date():
    model, trials = select_model(synthetic_pairs(), nonlinear=False)
    assert trials == []
    assert model["training_dates"] == ["20261008"]
    assert model["order"] == 1 and model["delay"] == 0 and model["ridge"] == .01
