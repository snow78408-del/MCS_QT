from __future__ import annotations

import math

import numpy as np
import pytest

from backend.pid_control.adaptive_predictive import AdaptivePredictiveMPC, ParameterLearningSettings
from backend.pid_control.input_history import AppliedInput
from test_adaptive_predictive import adaptive
from test_commissioning_mpc import measurement
from test_settled_response import window


def channel_controller():
    prior = adaptive()
    prior.adapter.quadratic = False
    prior.adapter.coefficients = prior.adapter.coefficients[:2].copy()
    model = AdaptivePredictiveMPC(
        prior.config,
        prior.adapter,
        prior.anchor,
        10.0,
        experiment_id="channel-test",
        model_source="synthetic-only",
        experimental_authorized=True,
        model_feedback=True,
        error_gears=False,
        parameter_settings=ParameterLearningSettings(
            channel_coefficients=True,
            minimum_windows=10,
            maximum_relative_step=0.3,
            update_interval_s=20.0,
            validation_improvement_fraction=0.1,
        ),
    )
    model.initialize_baseline(window((60.0, 22.0), 75.0, 0.0, 1), (60.0, 22.0))
    return model


def test_separate_coefficients_can_learn_a_response_outside_positive_scaling():
    model = channel_controller()
    for index, start in enumerate(range(70, 660, 10)):
        if start in (70, 210, 310, 450):
            flow = {70: (64.0, 22.0), 210: (56.0, 22.0), 310: (60.0, 24.0), 450: (62.0, 20.0)}[start]
            model.history.commit(AppliedInput(str(start), start - 5.0, *flow))
        row = dict(
            start=float(start),
            end=float(start + 10),
            inputs=[(r.committed_at_s, r.q1, r.q2) for r in model.history.records],
        )
        observed = float(model._parameter_prediction([row], np.array([-0.15, -0.4, math.log(1.5), 0.2]))[0])
        latest = model.history.records[-1]
        model._update_model_parameters(
            measurement(frame_id=index + 1, current_q1=latest.q1, current_q2=latest.q2, current_diameter_um=observed),
            start,
            start + 10,
            start + 10,
        )
    assert model.parameter_version > 0
    assert model.adapter.coefficients[1] < 0.0
    assert model.evidence["parameter_learning"]["independent_channel_gains_identified"]
    assert model.evidence["parameter_learning"]["gain_scale"] is None
    assert all(max(r["training_window_ends"]) < min(r["validation_window_ends"]) for r in model.parameter_updates)
    coefficients = model.adapter.coefficients.copy()
    model.reset()
    assert len(model._parameters) == 4 and model.parameter_version == 0
    np.testing.assert_allclose(model.adapter.coefficients, model._prior_coefficients)
    assert not np.allclose(coefficients, model.adapter.coefficients)


def test_single_axis_excitation_keeps_unsupported_channel_parameters_fixed():
    model = channel_controller()
    model.history.commit(AppliedInput("one", 65.0, 64.0, 22.0))
    for index, start in enumerate(range(70, 400, 10)):
        model._update_model_parameters(
            measurement(frame_id=index + 1, current_q1=64.0, current_diameter_um=76.0), start, start + 10, start + 10
        )
    assert model.parameter_version == 0
    assert model.last_parameter_diagnostic["status"] in {
        "independent_input_excitation_required",
        "waiting_update_interval",
    }


def test_channel_prediction_matches_the_actual_mpc_dynamic_model():
    model = channel_controller()
    model.history.commit(AppliedInput("one", 65.0, 64.0, 22.0))
    model.history.commit(AppliedInput("two", 85.0, 64.0, 24.0))
    parameters = np.array([-0.15, -0.4, math.log(1.5), 0.2])
    model.adapter.coefficients = parameters[:2].copy()
    model.adapter.tau = model._prior_tau * math.exp(parameters[-2])
    rows = [dict(start=90.0, end=100.0, inputs=[(r.committed_at_s, r.q1, r.q2) for r in model.history.records])]
    assert model._parameter_prediction(rows, parameters)[0] == pytest.approx(
        model.predict_window(90.0, 100.0) + 0.2, abs=1e-10
    )
    assert model._parameter_prediction([], parameters).size == 0


def test_channel_mode_requires_an_explicit_boolean():
    with pytest.raises(ValueError):
        ParameterLearningSettings(channel_coefficients=1)
