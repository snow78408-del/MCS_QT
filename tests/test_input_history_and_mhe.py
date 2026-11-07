from __future__ import annotations

import math
import numpy as np
import pytest

from backend.pid_control.input_history import AppliedInput, CommittedInputHistory
from backend.pid_control.moving_horizon import disturbance_forecast


def test_two_channel_delays_and_future_transactions_do_not_change_the_past():
    ledger = CommittedInputHistory()
    ledger.commit(AppliedInput("initial", 0., 50., 20.))
    ledger.commit(AppliedInput("step", 10., 55., 22.))
    settings = dict(baseline_output=60., gains=(1., -1.), taus_s=(5., 5.), delays_s=(2., 20.))
    assert ledger.local_response(11., **settings) == 60.
    expected = 60. + 5*(1-math.exp(-1/5))
    assert ledger.local_response(13., **settings) == pytest.approx(expected)
    ledger.commit(AppliedInput("future", 100., 40., 20.))
    assert ledger.local_response(13., **settings) == pytest.approx(expected)
    ledger.commit(AppliedInput("future_stop", 101., 0., 0., running=False))
    assert ledger.local_response(13., **settings) == pytest.approx(expected)
    assert ledger.at(9.).transaction_id == "initial"


def test_ledger_refuses_regressed_duplicate_or_truncated_response_histories():
    ledger = CommittedInputHistory(2)
    ledger.commit(AppliedInput("a", 0., 50., 20.))
    with pytest.raises(ValueError):
        ledger.commit(AppliedInput("a", 1., 51., 20.))
    with pytest.raises(ValueError):
        ledger.commit(AppliedInput("b", 0., 51., 20.))
    ledger.commit(AppliedInput("b", 1., 51., 20.))
    ledger.commit(AppliedInput("c", 2., 52., 20.))
    assert len(ledger.records) == 2 and ledger.truncated
    with pytest.raises(ValueError):
        ledger.at(0.)
    with pytest.raises(ValueError):
        ledger.local_response(3., baseline_output=60., gains=(1., 1.), taus_s=(1., 1.), delays_s=(0., 0.))


def test_stop_is_recorded_but_never_spliced_into_a_continuous_flow_fit():
    ledger = CommittedInputHistory()
    ledger.commit(AppliedInput("initial", 0., 50., 20.))
    ledger.commit(AppliedInput("stop", 10., 0., 0., running=False))
    assert not ledger.at(11.).running
    with pytest.raises(ValueError):
        ledger.local_response(12., baseline_output=60., gains=(1., 1.), taus_s=(1., 1.), delays_s=(0., 0.))


def test_mhe_constant_bias_and_missing_slots_use_only_completed_observations():
    planned = np.full(30, 60.)
    a = disturbance_forecast(planned, [62., None, 62., 62.], horizon_steps=3)
    assert a["prediction"] == pytest.approx(62.)
    assert a["observations"] == 3 and not a["control_authorized"]
    assert disturbance_forecast(planned, [None]*4, horizon_steps=3)["prediction"] == 60.
    future_changed = planned.copy(); future_changed[10:] = 100.
    assert disturbance_forecast(future_changed, [62., None, 62., 62.], horizon_steps=3) == a


def test_mhe_forecast_separates_known_flow_response_from_a_constant_output_offset():
    plan = np.arange(60., 90.)
    a = disturbance_forecast(plan, list(plan[:10]+2.), horizon_steps=6)
    assert a["prediction"] == pytest.approx(plan[15]+2.)
    with pytest.raises(ValueError):
        disturbance_forecast(plan, [60.]*28, horizon_steps=6)
    with pytest.raises(ValueError):
        disturbance_forecast(plan, [float("nan")], horizon_steps=1)
