from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from backend.pid_control.model_library.trajectory_learning import (
    KernelPrior, NeuralTrajectoryPrior, RecordedSequence, fit_kernel_prior, fit_neural_trajectory_prior,
    history_features, replay_sequence, sequence_arrays,
)


def sequence(chip="chip1", uid="sequence1", after=(60., 22.)):
    values = tuple(50. * math.exp(.02 * (1 - math.exp(-t / 30.))) for t in range(10, 310, 10))
    return RecordedSequence(uid, chip, uid, "synthetic-test-domain", "registered_candidate",
        tuple(range(10, 310, 10)), values, (50., 20.), (dict(at_s=0., flow=list(after)),),
        50., 0., {"synthetic-unit-test": "a" * 64})


def training():
    return [sequence(f"training-chip-{i}", f"training-{i}-{j}", (55. + j * 5, 20. + j)) for i in range(3) for j in range(2)]


def test_response_kernel_includes_completed_commands_and_restart_separately():
    seq = sequence(after=(50., 20.))
    x = history_features(seq, 10.)
    assert not np.any(x[:6]) and np.all(x[6:] > 0)
    assert np.all(history_features(seq, 100.)[6:] < x[6:])


def test_future_input_does_not_affect_current_forecast():
    first = sequence()
    changed = replace(first, inputs=first.inputs + (dict(at_s=65., flow=[65., 24.]),))
    np.testing.assert_array_equal(history_features(first, 90., known_through_s=60.), history_features(changed, 90., known_through_s=60.))
    assert not np.allclose(history_features(first, 90.), history_features(changed, 90.))


def test_private_replay_is_causal_to_future_values_and_missingness():
    model = KernelPrior(fit_kernel_prior(training()))
    seq = sequence("held-out", "held-out")
    changed = replace(seq, lengths_px=seq.lengths_px[:10] + (None, 100., 110.) + seq.lengths_px[13:])
    a = replay_sequence(seq, model, method="bayesian_private")
    b = replay_sequence(changed, model, method="bayesian_private")
    assert [r["prediction_log_ratio"] for r in a if r["available_through_s"] <= 100.] == [r["prediction_log_ratio"] for r in b if r["available_through_s"] <= 100.]


def test_chip_leak_and_mixed_quality_or_measurement_domains_rejected():
    train = training()
    model = KernelPrior(fit_kernel_prior(train))
    with pytest.raises(ValueError, match="leaked"):
        replay_sequence(train[0], model, method="shared")
    with pytest.raises(ValueError, match="separately"):
        fit_kernel_prior([train[0], replace(train[1], quality_scope="optical_consensus_candidate")])
    with pytest.raises(ValueError):
        replace(train[0], operator_excluded=True)
    with pytest.raises(ValueError):
        replace(train[0], pump_status="unknown")
    with pytest.raises(ValueError, match="same capture"):
        fit_kernel_prior([train[0], replace(train[1], source_session=train[0].source_session)])


def test_missing_observations_keep_their_slots_and_baseline_availability():
    seq = sequence()
    seq = replace(seq, lengths_px=(None,) + seq.lengths_px[1:], baseline_end_s=20.)
    x, y, positions = sequence_arrays(seq)
    assert positions[0] == 2 and x.shape == (28, 8) and len(y) == 28


def test_models_preserve_source_and_do_not_grant_control_qualification():
    payload = fit_kernel_prior(training())
    assert len(payload["training_sequences"]) == 6 and len(payload["training_chips"]) == 3
    assert not payload["physical_size_validated"] and not payload["control_authorized"]
    np.linalg.cholesky(np.asarray(payload["covariance"]))


def test_real_feature_neural_meta_training_runs_on_disjoint_sequences():
    torch = pytest.importorskip("torch")
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        state = torch.get_rng_state().clone()
        payload = fit_neural_trajectory_prior(training(), iterations=3)
        assert torch.equal(state, torch.get_rng_state())
        assert payload == fit_neural_trajectory_prior(training(), iterations=3)
        model = NeuralTrajectoryPrior(payload)
        np.testing.assert_allclose(model.features(np.zeros(8)), 0.)
        assert len(replay_sequence(sequence("held-out", "new"), model, method="bayesian_private")) > 0
        repeated = [replace(s, source_session=s.chip_group) for s in training()]
        with pytest.raises(ValueError, match="independent support/query"):
            fit_neural_trajectory_prior(repeated, iterations=1)
    finally:
        torch.set_num_threads(old)
