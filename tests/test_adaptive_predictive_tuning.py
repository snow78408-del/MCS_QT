from __future__ import annotations

import pytest

from tools.benchmark_adaptive_predictive import controller_for
from tools.tune_adaptive_predictive import candidates, score


def test_declared_training_profiles_are_unique_valid_controller_settings():
    profiles = candidates()
    assert len(profiles) == 21
    assert len({p["profile_id"] for p in profiles}) == len(profiles)
    for profile in profiles:
        controller = controller_for("parameter_adaptive_mpc", profile)
        assert controller.settings.horizon >= 2 and controller.parameter_version == 0
        assert controller.model_observer is not None


def row(mae, complete, arrival=None):
    return dict(
        mae_um=mae,
        transactions=20,
        elapsed_compute_s=1.0,
        parameter_updates=2,
        decision_compute_p50_ms=10.0,
        decision_compute_p95_ms=20.0,
        phase_holds=[dict(complete_measured_hold=complete, first_measured_60s_hold_s=arrival)],
    )


def test_tuning_scores_retained_hold_failures_and_censored_arrival_times():
    unsuccessful = score([row(1.0, False, None)])
    assert unsuccessful["mean_hold_time_with_180s_failure_cost"] == 180.0
    assert unsuccessful["completed_holds"] == 0 and unsuccessful["holds"] == 1
    successful = score([row(1.05, True, 120.0)])
    assert successful["objective"] < unsuccessful["objective"]


def test_controller_profile_applies_learning_and_mpc_parameters():
    profile = dict(
        mpc=dict(horizon=6, minimum_prediction_horizon_s=120.0, move_weight=0.3),
        learning=dict(minimum_windows=12, maximum_relative_step=0.05),
        observer=dict(bias_walk_std_um_per_10s=0.15),
    )
    model = controller_for("parameter_adaptive_mpc", profile)
    assert model.settings.horizon == 6 and model.settings.move_weight == 0.3
    assert model.parameter_settings.minimum_windows == 12
    assert model.model_observer.settings.bias_walk_std_um_per_10s == pytest.approx(0.15)
