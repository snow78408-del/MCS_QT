from __future__ import annotations

import pytest

from backend.pid_control.survey_dynamics import (
    SurveySimulationProfile,
    fit_survey_dynamics,
    response_windows,
    validate_survey_dynamics,
)
from backend.pid_control.model_observer import ModelObserverSettings, OutputModelObserver
from test_predictive_feedback import predictive
from test_commissioning_mpc import measurement


def test_distinct_units_and_explicit_window_noise_are_not_cv_percent():
    assert SurveySimulationProfile().noise_input(80, 0.2) == (0, 0.2)
    assert SurveySimulationProfile(noise_contract="relative_window_proxy_percent").noise_input(80, 0.2) == (0.25, None)
    assert SurveySimulationProfile(noise_contract="legacy_um_as_cv").noise_input(80, 0.2) == (0.2, None)
    for sigma in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            SurveySimulationProfile().noise_input(80, sigma)


def test_explicit_mean_noise_is_logged_separately_and_default_estimator_is_preserved():
    c = predictive()
    default, _ = c.propose_at(measurement(measurement_noise_est=10), window_start=60, window_end=70, decision_at=70)
    explicit, cmd = c.propose_at(
        measurement(measurement_noise_est=10, measurement_mean_noise_um=0.1),
        window_start=60,
        window_end=70,
        decision_at=70,
    )
    assert not cmd.freeze_feedback
    assert default.last_feedback["residual_mean_noise_um"] == 1
    assert explicit.last_feedback["residual_mean_noise_um"] == 0.1
    assert explicit.last_feedback["droplet_cv_percent"] == 10
    assert explicit.last_feedback["mean_noise_source"] == "explicit_window_mean_um"
    assert c.last_feedback == {}


@pytest.mark.parametrize("value", [0, -1, True, float("nan"), float("inf"), "0.1"])
def test_invalid_explicit_noise_freezes_before_observer_or_action(value):
    c = predictive()
    c.model_observer = OutputModelObserver()
    candidate, cmd = c.propose_at(
        measurement(measurement_mean_noise_um=value), window_start=60, window_end=70, decision_at=70
    )
    assert cmd.freeze_feedback and candidate.model_observer.updated_at is None
    assert candidate._proposal is None and c._last_frame_id is None


def test_observer_noise_floor_default_and_explicit_profile_remain_distinct():
    default = OutputModelObserver()
    tuned = OutputModelObserver(ModelObserverSettings(mean_noise_floor_um=0.05))
    default.observe(0, 10, 0.1, 0.1)
    tuned.observe(0, 10, 0.1, 0.1)
    assert default.last_update["measurement_noise_um"] == 0.25
    assert tuned.last_update["measurement_noise_um"] == 0.1
    for value in (0, float("nan"), 10):
        with pytest.raises(ValueError):
            ModelObserverSettings(mean_noise_floor_um=value)


def fixture():
    def steady(q):
        return 73 + 0.26 * (q - 100)

    commands = [dict(time_s=t, q1=q) for t, q in ((0, 100), (60, 102), (134, 100), (208, 98), (282, 100))]
    samples = [dict(start_s=float(t), end_s=float(t + 10)) for t in range(0, 390, 10)]
    response = response_windows(samples, commands, steady, 45, 10)
    for row, x in zip(samples, response):
        row["measured_um"] = 73.3 + 1.15 * x
    return steady, commands, samples


def test_causal_identification_recovers_delayed_response_without_scoring_truth():
    steady, commands, samples = fixture()
    fit = fit_survey_dynamics(samples, commands, steady)
    assert fit["tau_s"] == pytest.approx(45, abs=0.05)
    assert fit["delay_s"] == pytest.approx(10, abs=0.05)
    assert fit["gain_scale"] == pytest.approx(1.15, abs=0.001)
    contaminated = [dict(row, scoring_true_um=-999, hidden_tau_s=150) for row in samples]
    assert fit_survey_dynamics(contaminated, commands, steady) == fit
    assert not fit["physical_parameters_identified"] and not fit["control_authorized"]


def test_validation_cannot_refit_and_poor_validation_remains_rejected():
    steady, commands, samples = fixture()
    fit = fit_survey_dynamics(samples, commands, steady)
    saved = dict(fit)
    good = validate_survey_dynamics(fit, samples, commands, steady)
    assert good["conditional_fit_usable"] and not good["physical_validation_passed"]
    shifted = [dict(row, measured_um=row["measured_um"] + 1) for row in samples]
    assert not validate_survey_dynamics(fit, shifted, commands, steady)["conditional_fit_usable"]
    assert fit == saved
    with pytest.raises(ValueError):
        fit_survey_dynamics(samples[:10], commands, steady)
    with pytest.raises(ValueError):
        response_windows(samples, commands[::-1], steady, 45, 10)


def test_offline_calibration_preserves_transaction_gaps_and_its_separate_budget():
    from backend.pid_control.survey_counterfactual import ConditionalSurveyPath
    from tools.optimize_survey_counterfactual import calibration

    path = ConditionalSurveyPath((90.0, 100.0, 110.0), (71.0, 74.0, 77.0), 20.0, "synthetic-only")
    scenario = dict(tau_s=30.0, delay_s=10.0, gain=1.0, bias_um=0.0, noise_um=0.1)
    result = calibration(path, scenario, 123, [(100, 60), (102, 70), (100, 70), (98, 70), (100, 120)])
    assert not result["real_hardware_used"]
    assert result["elapsed_with_stop_s"] == 436
    assert max(result["volume_with_stop_upper_ul"]) < 1000
    assert len(result["samples"]) == 39
    assert result["samples"][6]["start_s"] - result["samples"][5]["end_s"] == 4
    assert all(set(row) == {"start_s", "end_s", "measured_um"} for row in result["samples"])
    assert all(abs(a["q1"] - b["q1"]) <= 2 for a, b in zip(result["commands"], result["commands"][1:]))
