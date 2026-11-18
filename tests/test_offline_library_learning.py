from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from backend.pid_control.model_library.online_learning import (
    CausalStepLearner, CoefficientPosterior, RegularizedScale, ResidualCUSUM,
)
from backend.pid_control.model_library.offline_replay import evaluate_causal_replay, forecast_step
from backend.pid_control.model_library.learning import predict_lengths
from test_model_library import experiment, expert


def regular_record(uid="future", *, after=(65., 22.), before=(60., 22.), count=12, session="20261002/a"):
    record = replace(experiment(uid, after, before=before, geometry=None), times_s=tuple(5. + 10 * np.arange(count)),
                     lengths_px=(100.,) * count, session_id=session)
    return replace(record, lengths_px=tuple(predict_lengths(expert(), record)))


def test_posterior_learns_only_excited_coefficient_subspace():
    posterior = CoefficientPosterior([0., 0.])
    original = posterior.covariance.copy()
    for _ in range(20):
        posterior.observe([1., 0.], .5, curve_slots=20)
    assert posterior.mean[0] > .45
    assert posterior.mean[1] == 0.
    assert posterior.covariance[1, 1] == original[1, 1]
    assert posterior.evidence["feature_information_rank"] == 1
    assert np.linalg.eigvalsh(posterior.covariance).min() >= -1e-12
    assert not posterior.evidence["physical_parameters_identified"]


def test_curve_information_budget_does_not_grow_with_sampling_density():
    sparse = CoefficientPosterior([0., 0.])
    dense = CoefficientPosterior([0., 0.])
    sparse.observe([.1, .2], .15, curve_slots=1)
    for _ in range(30):
        dense.observe([.1, .2], .15, curve_slots=30)
    np.testing.assert_allclose(sparse.mean, dense.mean, atol=1e-12)
    np.testing.assert_allclose(sparse.covariance, dense.covariance, atol=1e-12)


@pytest.mark.parametrize("features,observed,slots", [([math.nan, 0.], .1, 10), ([1., 0.], math.inf, 10),
                                                    ([1.], .1, 10), ([1., 0.], .1, 0)])
def test_invalid_posterior_observations_do_not_change_state(features, observed, slots):
    posterior = CoefficientPosterior([0., 0.])
    before = posterior.evidence
    with pytest.raises(ValueError):
        posterior.observe(features, observed, curve_slots=slots)
    assert posterior.evidence == before


def test_regularized_scalar_retains_prior_until_data_arrives_and_is_bounded():
    scale = RegularizedScale()
    assert scale.scale == 1.
    scale.observe(.1, .2)
    assert 1.9 < scale.scale < 2.
    scale.observe(100., -100.)
    assert scale.scale == .25


def test_detector_rejects_isolated_small_noise_and_marks_sustained_innovation():
    detector = ResidualCUSUM()
    assert not any(detector.observe(.1 * (-1) ** i, 1.) for i in range(30))
    alarms = [detector.observe(3., 1.) for _ in range(8)]
    assert any(alarms)
    before = (detector.positive, detector.negative)
    assert not detector.observe(0., 1., missing=True)
    assert (detector.positive, detector.negative) == before


def test_step_missing_slots_preserve_clock_without_adding_information():
    learner = CausalStepLearner([.2, .1], [.3, .2], tau_s=30., delay_s=0., times_s=[5., 15., 25.])
    before = learner.posterior.evidence
    learner.observe_slot(0, None)
    assert learner.posterior.evidence == before
    assert learner.forecast(1)["available_through_slot"] == 0
    with pytest.raises(ValueError, match="once in sequence"):
        learner.observe_slot(0, .1)
    with pytest.raises(ValueError, match="future"):
        learner.forecast(0)


def test_change_aware_learner_freezes_slow_parameters_and_updates_only_residual_state():
    times = 5. + 10 * np.arange(15)
    learner = CausalStepLearner([.2, 0.], [1., 0.], tau_s=2., delay_s=0., times_s=times)
    for i in range(5):
        learner.observe_slot(i, float(learner.features_at(times[i]) @ learner.coefficients))
    before = learner.regime_posterior.evidence
    learner.observe_slot(5, 1.2)
    assert learner.regime_mode and learner.events
    assert learner.regime_posterior.evidence == before
    assert learner.regime_bias > 0.
    learner.observe_slot(6, 1.2)
    assert learner.regime_posterior.evidence == before


def test_replay_forecasts_are_invariant_to_unseen_suffix_and_missing_mask():
    record = regular_record()
    changed = replace(record, lengths_px=record.lengths_px[:2] + (None, 200., 150., None, 170., 200., None, 100., 180., None))
    first, _ = forecast_step(record, expert())
    second, _ = forecast_step(changed, expert())
    first = [r for r in first if r["origin_s"] <= 20.]
    second = [r for r in second if r["origin_s"] <= 20.]
    assert first == second


def test_replay_uses_bin_completion_as_availability_not_bin_center():
    rows, _ = forecast_step(regular_record(), expert())
    row = next(r for r in rows if r["origin_s"] == 10. and r["horizon_s"] == 10)
    assert row["available_through_slot"] == 0
    assert row["target_slot"] == 1 and row["target_window_s"] == [10., 20.]
    assert row["target_representative_time_s"] == 15.


def test_replay_rejects_unknown_pump_era_and_irregular_time_slots():
    with pytest.raises(ValueError, match="admitted"):
        forecast_step(replace(regular_record(), pump_status="unknown"), expert())
    with pytest.raises(ValueError, match="ten-second bin"):
        forecast_step(replace(regular_record(count=3), times_s=(5., 15., 26.)), expert())


def test_forward_replay_keeps_dates_separate_and_retains_all_coverage_failures():
    records = [regular_record("earlier-a", before=(50., 20.), after=(70., 20.), session="20261001/a"),
               regular_record("earlier-b", before=(50., 25.), after=(70., 25.), session="20261001/b"),
               regular_record("earlier-c", before=(70., 20.), after=(70., 25.), session="20261001/c"),
               regular_record("future"), replace(regular_record("outside"), q_before=(65., 22.), q_after=(75., 22.))]
    # Construct the unsupported record without asking the reference predictor to extrapolate.
    records[-1] = replace(records[-1], lengths_px=(100.,) * 12)
    result = evaluate_causal_replay(records)
    assert not result["control_counterfactual"] and not result["cross_chip_transfer_verified"]
    assert all(all(d < f["evaluation_date"] for d in f["training_dates"]) for f in result["folds"])
    assert any(r["record_id"] == "outside" for r in result["exclusions"])
    assert result["common_supported_curves"] == ["future"]
    assert result["summary_common_support"]["quadratic/10/bayesian"]["curves"] == 1


def test_replay_cannot_train_on_validation_or_invalid_records():
    rejected = replace(regular_record(), role="validation")
    result = evaluate_causal_replay([rejected])
    assert result["available_curves"] == 0 and not result["folds"] and not result["forecasts"]
