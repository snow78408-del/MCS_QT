from __future__ import annotations

import numpy as np
import pytest

from backend.pid_control.predictive_feedback import PredictiveFeedbackController
from test_predictive_feedback import predictive
from test_commissioning_mpc import measurement
from tools.benchmark_adaptive_predictive import controller_for
from tools.run_live_historical_mpc_trial import make_controller, validate_model_feedback_options


@pytest.mark.parametrize("penalty", [-1.0, float("nan"), True])
def test_invalid_transaction_cost_is_rejected(penalty):
    model = predictive()
    with pytest.raises(ValueError, match="transaction"):
        PredictiveFeedbackController(
            model.config,
            model.adapter,
            model.anchor,
            10.0,
            experiment_id="test",
            model_source="synthetic",
            experimental_authorized=True,
            transaction_penalty_um2=penalty,
        )


def test_transaction_cost_derivative_matches_the_planning_objective(monkeypatch):
    import backend.pid_control.predictive_feedback as module

    model = predictive(minimum_prediction_horizon_s=160.0)
    model.transaction_penalty_um2 = 0.1
    original = module.minimize
    checked = []

    def inspect(fun, seed, **kwargs):
        point = np.asarray(seed) + np.tile([0.13, -0.07], model.settings.horizon)
        finite = []
        for index in range(len(point)):
            delta = np.zeros_like(point)
            delta[index] = 1e-6
            finite.append((fun(point + delta) - fun(point - delta)) / 2e-6)
        np.testing.assert_allclose(kwargs["jac"](point), finite, rtol=2e-4, atol=2e-4)
        checked.append(True)
        return original(fun, seed, **kwargs)

    monkeypatch.setattr(module, "minimize", inspect)
    candidate, command = model.propose_at(
        measurement(target_diameter_um=78.0), window_start=60.0, window_end=70.0, decision_at=70.0
    )
    assert checked and not command.freeze_feedback
    assert candidate.last_restart_evaluation["future_only_improvement_credited"] is False
    assert candidate.last_restart_evaluation["transaction_penalty_um2"] == 0.1


def test_live_factory_can_construct_the_same_adaptive_mpc_used_offline():
    from backend.pid_control.adaptive_predictive import AdaptivePredictiveMPC

    model = predictive()
    actual = make_controller(
        "predictive-feedback",
        model.config,
        model.adapter,
        model.anchor,
        10.0,
        experiment_id="test",
        model_source="synthetic",
        experimental_authorized=True,
        model_feedback=True,
        parameter_learning=True,
        transaction_penalty_um2=0.1,
    )
    assert isinstance(actual, AdaptivePredictiveMPC)
    assert actual.parameter_settings.maximum_relative_step == 0.1
    assert actual.settings.horizon == 6
    assert controller_for("parameter_adaptive_mpc", dict(transaction_penalty_um2=0.1)).transaction_penalty_um2 == 0.1


def test_unsupported_live_learning_combination_fails_before_devices():
    from types import SimpleNamespace

    args = SimpleNamespace(
        controller="predictive-feedback",
        model_feedback=True,
        adaptive_parameters=True,
        response_path="incompatible-path.json",
        residual_model=None,
        transaction_penalty=0.0,
    )
    with pytest.raises(ValueError, match="adaptive"):
        validate_model_feedback_options(args)
