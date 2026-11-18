from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math

import numpy as np
import pytest

from backend.pid_control.adaptive_predictive import AdaptivePredictiveMPC, ParameterLearningSettings
from backend.pid_control.config import PIDConfig
from backend.pid_control.input_history import AppliedInput
from test_commissioning_mpc import controller, measurement
from test_settled_response import window


def adaptive():
    prior = controller()
    result = AdaptivePredictiveMPC(
        PIDConfig(max_flow_change_per_cycle=2.0),
        prior.adapter,
        prior.anchor,
        10.0,
        experiment_id="synthetic-only",
        model_source="unit-test",
        experimental_authorized=True,
        model_feedback=True,
        error_gears=False,
    )
    result.initialize_baseline(window((60.0, 22.0), 75.0, 0.0, 1), (60.0, 22.0))
    return result


def observations(model):
    for index, start in enumerate(range(70, 420, 10)):
        if start == 70:
            model.history.commit(AppliedInput("one", 65.0, 64.0, 22.0))
        if start == 210:
            model.history.commit(AppliedInput("two", 205.0, 56.0, 22.0))
        if start == 310:
            model.history.commit(AppliedInput("three", 305.0, 60.0, 24.0))
        row = dict(
            start=float(start),
            end=float(start + 10),
            inputs=[(r.committed_at_s, r.q1, r.q2) for r in model.history.records],
        )
        value = float(model._parameter_prediction([row], np.array([math.log(1.6), math.log(1.5), 0.0]))[0])
        current = model.history.records[-1]
        yield (
            measurement(current_q1=current.q1, current_q2=current.q2, current_diameter_um=value, frame_id=index + 1),
            row,
        )


def test_feedback_updates_actual_coefficients_and_time_constant_with_later_window_checks():
    model = adaptive()
    original = model.adapter.coefficients.copy()
    for item, row in observations(model):
        model._update_model_parameters(item, row["start"], row["end"], row["end"])
    assert model.parameter_version > 0
    assert not np.allclose(model.adapter.coefficients, original)
    assert model.adapter.tau != 30.0
    for update in model.parameter_updates:
        assert update['fit_attempted'] is True
        assert update['source_window_end'] == max(update['validation_window_ends'])
        assert max(update["training_window_ends"]) < min(update["validation_window_ends"])
        assert update["after_mse"] < update["before_mse"]
        assert update["updated_before_mpc_solve"]
    assert model.evidence["parameter_learning"]["gain_scale"] > 1.0


def test_a_constant_offset_without_actuation_cannot_change_gains():
    model = adaptive()
    for index in range(30):
        start = 60.0 + 10 * index
        model._update_model_parameters(
            measurement(current_diameter_um=78.0, frame_id=index + 1), start, start + 10, start + 10
        )
    assert model.parameter_version == 0
    assert model.adapter.tau == 30.0
    assert model.last_parameter_diagnostic['fit_attempted'] is False
    np.testing.assert_allclose(model.adapter.coefficients, model._prior_coefficients)


@pytest.mark.parametrize("problem", ["vision", "pump", "flow", "time"])
def test_invalid_feedback_does_not_enter_parameter_learning(problem):
    model = adaptive()
    item = measurement()
    end = 70.0
    if problem == "vision":
        item = replace(item, vision_valid=False)
    if problem == "pump":
        item = replace(item, pump_communication_ok=False)
    if problem == "flow":
        item = replace(item, current_q1=61.0)
    if problem == "time":
        end = 59.0
    candidate, command = model.propose_at(item, window_start=60.0, window_end=end, decision_at=70.0)
    assert command.freeze_feedback
    assert not candidate._parameter_rows and candidate.parameter_version == 0


def test_restart_overlap_is_excluded_and_duplicate_windows_cannot_add_information():
    model = adaptive()
    model.history.commit(AppliedInput("one", 65.0, 64.0, 22.0))
    item = measurement(current_q1=64.0, current_diameter_um=75.5)
    model._update_model_parameters(item, 65.0, 75.0, 75.0)
    assert not model._parameter_rows
    model._update_model_parameters(item, 75.0, 85.0, 85.0)
    model._update_model_parameters(item, 75.0, 85.0, 85.0)
    assert len(model._parameter_rows) == 1


def test_candidate_copy_cannot_mutate_original_parameter_state_or_model():
    original = adaptive()
    original.history.commit(AppliedInput("one", 65.0, 64.0, 22.0))
    candidate = deepcopy(original)
    for item, row in observations(adaptive()):
        # Use a separate complete committed-input history for this copy.
        candidate.history.records.clear()
        for j, (stamp, q1, q2) in enumerate(row["inputs"]):
            candidate.history.commit(AppliedInput(f"input-{j}", stamp, q1, q2))
        candidate._update_model_parameters(item, row["start"], row["end"], row["end"])
    assert candidate.parameter_version > 0
    assert original.parameter_version == 0 and not original._parameter_rows
    np.testing.assert_array_equal(original.adapter.coefficients, original._prior_coefficients)


def test_reset_restores_prior_and_removes_private_transient_learning():
    model = adaptive()
    for item, row in observations(model):
        model._update_model_parameters(item, row["start"], row["end"], row["end"])
    assert model.parameter_version > 0
    model.reset()
    assert not model._parameter_rows and not model.parameter_updates and model.parameter_version == 0
    assert model.adapter.tau == 30.0 and not model.history.records
    np.testing.assert_array_equal(model.adapter.coefficients, model._prior_coefficients)


def test_future_observations_do_not_rewrite_recorded_parameter_versions():
    model = adaptive()
    previous = None
    for item, row in observations(model):
        model._update_model_parameters(item, row["start"], row["end"], row["end"])
        if model.parameter_updates and previous is None:
            previous = deepcopy(model.parameter_updates[0])
    assert previous is not None and model.parameter_updates[0] == previous
    assert len(model._parameter_rows) <= model.parameter_settings.maximum_windows


def test_observation_does_not_create_committed_commands():
    model = adaptive()
    for index in range(10):
        start = 60.0 + index * 10
        candidate, command = model.propose_at(
            measurement(frame_id=index + 1, current_diameter_um=75.1),
            window_start=start,
            window_end=start + 10,
            decision_at=start + 10,
        )
        assert len(candidate.history.records) == 1
        assert model.parameter_version == 0


def test_actual_mpc_solve_consumes_the_learned_prediction_parameters(monkeypatch):
    model = adaptive()
    for item, row in observations(model):
        model._update_model_parameters(item, row["start"], row["end"], row["end"])
    captured = []
    original = AdaptivePredictiveMPC._solve

    def inspect(candidate, *args, **kwargs):
        captured.append((candidate.adapter.coefficients.copy(), candidate.adapter.tau, candidate.parameter_version))
        return original(candidate, *args, **kwargs)

    monkeypatch.setattr(AdaptivePredictiveMPC, "_solve", inspect)
    row = dict(start=420.0, end=430.0, inputs=[(r.committed_at_s, r.q1, r.q2) for r in model.history.records])
    observed = float(model._parameter_prediction([row], np.array([math.log(1.6), math.log(1.5), 0.0]))[0])
    candidate, command = model.propose_at(
        measurement(current_q1=60.0, current_q2=24.0, current_diameter_um=observed, frame_id=100),
        window_start=420.0,
        window_end=430.0,
        decision_at=430.0,
    )
    assert not command.freeze_feedback, command.reason
    assert captured and captured[0][2] > 0
    np.testing.assert_allclose(captured[0][0], candidate.adapter.coefficients)
    assert not np.allclose(captured[0][0], candidate._prior_coefficients)
    assert candidate.last_plan and command.mpc_prediction_um


def test_fit_failure_keeps_the_current_prediction_model_available(monkeypatch):
    import backend.pid_control.adaptive_predictive as module

    model = adaptive()
    coefficients = model.adapter.coefficients.copy()

    def unavailable(*args, **kwargs):
        raise ValueError("synthetic numeric failure")

    monkeypatch.setattr(module, "least_squares", unavailable)
    for item, row in observations(model):
        model._update_model_parameters(item, row["start"], row["end"], row["end"])
    assert model.parameter_version == 0
    np.testing.assert_array_equal(model.adapter.coefficients, coefficients)
    assert model.last_parameter_diagnostic["status"] in {"fit_outside_numeric_domain", "waiting_update_interval"}


@pytest.mark.parametrize("gain,tau,bias", [(1.0, 1.0, 0.0), (0.7, 1.8, 0.25), (1.7, 0.6, -0.3)])
def test_prepared_window_prediction_matches_committed_input_superposition(gain, tau, bias):
    model = adaptive()
    model.history.commit(AppliedInput("one", 65.0, 64.0, 22.0))
    model.history.commit(AppliedInput("two", 205.0, 56.0, 22.0))
    model.history.commit(AppliedInput("three", 305.0, 60.0, 24.0))
    rows = [
        dict(start=start, end=start + 10, inputs=[(r.committed_at_s, r.q1, r.q2) for r in model.history.records])
        for start in (70.0, 150.0, 220.0, 320.0, 400.0)
    ]
    parameters = np.array([math.log(gain), math.log(tau), bias])
    actual = model._parameter_prediction(rows, parameters)
    model.adapter.coefficients = model._prior_coefficients * gain
    model.adapter.tau = model._prior_tau * tau
    expected = [model.predict_window(row["start"], row["end"]) + bias for row in rows]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def test_prepared_features_are_owned_and_reusable_across_fit_iterations():
    model = adaptive()
    rows = [dict(start=70.0, end=80.0, inputs=[(0.0, 60.0, 22.0), (65.0, 64.0, 22.0)])]
    prepared = model._prepare_rows(rows)
    expected = model._prepared_prediction(prepared, np.zeros(3))
    rows[0]["inputs"][1] = (65.0, 56.0, 22.0)
    rows[0]["end"] = 90.0
    np.testing.assert_array_equal(model._prepared_prediction(prepared, np.zeros(3)), expected)


@pytest.mark.parametrize(
    "settings", [dict(maximum_relative_step=1.0), dict(minimum_windows=3), dict(tau_scale_max=float("inf"))]
)
def test_unbounded_or_unidentifiable_configuration_is_rejected(settings):
    with pytest.raises(ValueError, match="bounded"):
        ParameterLearningSettings(**settings)
