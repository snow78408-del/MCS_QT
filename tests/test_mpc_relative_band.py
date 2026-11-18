from __future__ import annotations

from dataclasses import replace

import pytest

from backend.orchestrator.mpc_target import MPCTargetTracker, TargetTrackingSettings
from backend.pid_control.predictive_feedback import PredictiveFeedbackController
from test_predictive_feedback import predictive
from test_commissioning_mpc import measurement
from test_mpc_target_tracking import period
from test_settled_response import window


def band_controller():
    prior = predictive()
    model = PredictiveFeedbackController(
        prior.config,
        prior.adapter,
        prior.anchor,
        10.0,
        experiment_id="band-test",
        model_source="synthetic-only",
        experimental_authorized=True,
        model_feedback=True,
        target_relative_tolerance=0.05,
        transaction_penalty_um2=0.3,
        error_gears=False,
    )
    model.initialize_baseline(window((60.0, 22.0), 68.0, 0.0, 1), (60.0, 22.0))
    return model


def test_sixty_eight_um_is_an_accepted_stable_workpoint_for_a_seventy_um_target():
    model = band_controller()
    candidate, command = model.propose_at(
        measurement(current_diameter_um=68.0, target_diameter_um=70.0),
        window_start=60.0,
        window_end=70.0,
        decision_at=70.0,
    )
    assert not command.freeze_feedback
    assert (command.q1, command.q2) == pytest.approx((60.0, 22.0), abs=1e-7)
    assert candidate.config.diameter_deadband == pytest.approx(3.5)
    assert model.config.diameter_deadband != candidate.config.diameter_deadband
    assert command.p_term == command.i_term == command.d_term == 0.0
    coordinate = candidate.evidence["planned_ratio_total"][0]
    assert coordinate["q1_over_q2"] == pytest.approx(command.q1 / command.q2)
    assert coordinate["total_flow_ul_min"] == pytest.approx(command.q1 + command.q2)


def test_relative_band_rescales_when_user_changes_target():
    model = band_controller()
    for index, target in enumerate((70.0, 80.0)):
        candidate, command = model.propose_at(
            measurement(frame_id=index + 1, current_diameter_um=68.0, target_diameter_um=target),
            window_start=60.0 + index * 10,
            window_end=70.0 + index * 10,
            decision_at=70.0 + index * 10,
        )
        assert not command.freeze_feedback
        assert candidate.config.diameter_deadband == pytest.approx(0.05 * target)


def test_band_goal_preserves_raw_cv_without_using_it_as_a_control_objective():
    tracker = MPCTargetTracker(
        70.0, 75.0, 0.0, TargetTrackingSettings(relative_tolerance=0.05, maximum_cv_percent=None)
    )
    tracker.record_transaction("verified", 0.0, (60.0, 22.0), (62.0, 22.0))
    for end in range(10, 181, 10):
        row = period(end, mean=68.0)
        row["cv_percent"] = 10.4
        tracker.observe(row, now=float(end))
    assert tracker.phase == "succeeded" and tracker.active_arrival_proven
    assert tracker.tolerance_um == 3.5
    assert tracker.last_hold["within_windows"] == 12


@pytest.mark.parametrize("value", [0.0, -0.1, 1.0, float("nan"), True])
def test_invalid_relative_bands_cannot_enable_control(value):
    with pytest.raises(ValueError):
        replace(TargetTrackingSettings(), relative_tolerance=value)
