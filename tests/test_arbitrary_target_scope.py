from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from backend.pid_control.model_library.offline_control import SimulationCase, TwoLagPlant, synthetic_anchor
from backend.pid_control.predictive_feedback import PredictiveFeedbackController
from backend.pid_control.response_path import ObservedResponsePath
from tools.benchmark_adaptive_predictive import controller_for, initialize, run_case
from tools.benchmark_arbitrary_targets import calibrate, declared_families, fit_target_free_model, profile_for, score_schedule
from test_settled_response import window


def initialized(profile=None, initial=(60.0, 22.0), diameter=75.0):
    model = controller_for("parameter_adaptive_mpc", profile, initial_flow=initial)
    plant = TwoLagPlant(SimulationCase("test", "development", reference_diameter_um=diameter), 901,
                        initial_flow=initial)
    initialize(model, plant, measured_anchor=True)
    return model


@pytest.mark.parametrize("diameter", [45.0, 63.417, 97.123, 140.0])
def test_measured_anchor_and_plant_are_not_locked_to_75(diameter):
    model = initialized(diameter=diameter)
    assert model.baseline_output == pytest.approx(diameter, abs=0.04)
    assert model.anchor.diameter(model.anchor.length_px) == pytest.approx(diameter, abs=0.04)
    assert model.assess_target_scope(diameter)["requested_target_um"] == diameter
    assert synthetic_anchor(diameter).diameter(synthetic_anchor(diameter).length_px) == pytest.approx(diameter)


@pytest.mark.parametrize("flow", [(50.0, 20.0), (63.17, 23.81), (70.0, 25.0)])
def test_baseline_history_and_geometric_anchor_follow_the_actual_starting_flows(flow):
    model = initialized(initial=flow, diameter=85.0)
    assert (model.anchor.q1, model.anchor.q2) == flow
    assert (model.history.records[-1].q1, model.history.records[-1].q2) == flow
    assert model.anchor.diameter(model.anchor.length_px) == pytest.approx(model.baseline_output, abs=1e-4)


@pytest.mark.parametrize("target", [float("nan"), float("inf"), -10.0, 0.0, True])
def test_invalid_target_requests_are_rejected(target):
    with pytest.raises(ValueError):
        initialized().assess_target_scope(target)


def test_scope_requires_a_measured_baseline():
    with pytest.raises(ValueError, match="baseline"):
        controller_for("parameter_adaptive_mpc").assess_target_scope(70.0)


def test_local_path_range_does_not_become_whole_chip_range_by_allowing_five_percent():
    prior = controller_for("parameter_adaptive_mpc")
    model = PredictiveFeedbackController(prior.config, prior.adapter, synthetic_anchor(), 10.0,
            experiment_id="synthetic-path", model_source="unit-test", experimental_authorized=True,
            model_feedback=True, target_relative_tolerance=0.05,
            response_path=ObservedResponsePath((60.0, 22.0), (0.0, 2.0), -1.0,
                                                (0.0, 1.0), 0.01, "synthetic-path"))
    model.initialize_baseline(window((60.0, 22.0), 75.0, 0.0, 1), (60.0, 22.0))
    report = model.assess_target_scope(78.0)
    assert report["status"] == "band_overlap_only" and not report["target_center_in_nominal_span"]
    assert report["scope_kind"] == "measured_local_path" and not report["whole_chip_range_verified"]
    assert model.assess_target_scope(100.0)["status"] == "outside_current_model_scope"
    assert model.assess_target_scope(74.6137)["status"] == "nominal_center_supported"


@pytest.fixture(scope="module")
def calibration():
    return calibrate(declared_families()[1], 901)


def test_private_forward_model_is_fitted_and_validated_without_target_labels(calibration):
    fit = calibration["fit"]
    assert fit["accepted_for_offline_study"] and fit["fitted_without_targets"]
    assert not set(fit["adaptation_sources"]) & set(fit["validation_sources"])
    assert max(row["relative_error"] for row in fit["validation"]) <= 0.02
    assert not fit["whole_chip_range_verified"] and not fit["formal_mpc_qualified"]


def test_validation_source_cannot_be_reused_as_a_calibration_label(calibration):
    invalid = deepcopy(calibration["validation"])
    invalid[0]["synthetic_source"] = calibration["adaptation"][0]["synthetic_source"]
    with pytest.raises(ValueError, match="distinct"):
        fit_target_free_model(calibration["adaptation"], invalid)


def test_one_fitted_model_retargets_without_a_refit_or_a_reset(calibration):
    profile = profile_for(calibration["fit"])
    coefficients = deepcopy(profile["nominal_model"]["coefficients"])
    sequence = ((600.0, 73.5137), (1200.0, 102.1283), (1800.0, 84.3617), (2400.0, 77.3271))
    result = run_case(declared_families()[1], 901, "parameter_adaptive_mpc", 2400, profile,
                      initial_flow=(70.0, 25.0), target_schedule=sequence, noise_seed=32901)
    scores = score_schedule(result)
    assert profile["nominal_model"]["coefficients"] == coefficients
    assert len(scores) == 4 and all(score["passed"] for score in scores)
    assert all(score["initially_outside_band"] and score["goal"]["outcome"]["active_arrival_proven"] for score in scores)
    assert all(score["actual_transactions"] > 0 for score in scores)
    assert [score["target_um"] for score in scores] == [target for _, target in sequence]
    assert np.isfinite(result["summary"]["forecast_rmse_um"])
