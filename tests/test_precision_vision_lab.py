from __future__ import annotations

import numpy as np
import pytest

from tools.precision_vision_lab import (ContextPhaseModel, aggregate, intervals_from_probability,
                                       paired_length_errors, phase_features, refine_shadow_with_context, training_targets)


def test_features_preserve_transverse_shape_and_ignore_uniform_intensity_offset():
    image = np.random.default_rng(3).normal(120, 20, (30, 200)).astype(np.float32)
    a = phase_features(image)
    assert a.shape == (200, 84)
    np.testing.assert_allclose(a, phase_features(image + 10), atol=2e-6)
    assert not np.allclose(a, phase_features(image[::-1]))


def test_uncertain_and_truncated_objects_are_never_labelled_as_background():
    labels, valid = training_targets(100, [dict(kind="complete", interval=[10., 30.]),
        dict(kind="uncertain", interval=[40., 50.]), dict(kind="truncated", interval=[80., 99.])])
    assert labels[20] == 1 and valid[20]
    assert not valid[10] and not valid[30]
    assert not valid[40:51].any() and not valid[80:].any()
    assert labels[65] == 0 and valid[65]


def test_complete_objects_use_subpixel_crossings_and_reject_edge_and_long_filament():
    probability = np.zeros(400, np.float32)
    probability[:40] = 1  # Left-truncated thread is not a complete drop.
    probability[60:111] = 1
    probability[130:350] = 1  # Continuous body beyond the explicit length support.
    result = intervals_from_probability(probability, 30, .5)
    assert len(result) == 1
    assert result[0] == pytest.approx([59.5, 110.5], abs=.05)


@pytest.mark.parametrize("probability", [np.full(100, np.nan), np.full(100, -1.), np.full(100, 2.)])
def test_probability_contract_rejects_nonfinite_or_unbounded_values(probability):
    with pytest.raises(ValueError):
        intervals_from_probability(probability, 30, .5)


def test_no_detection_cannot_win_by_hiding_false_negatives():
    good = dict(tp=1, fp=0, fn=0, length_errors_px=[2.], endpoint_errors_px=[1., 1.], status="annotated")
    empty = dict(tp=0, fp=0, fn=1, length_errors_px=[], endpoint_errors_px=[], status="annotated")
    assert aggregate([good])["selection_loss"] < aggregate([empty])["selection_loss"]
    assert aggregate([empty])["length_mae_px"] is None


def test_paired_comparison_uses_the_same_manual_objects():
    rows = [dict(id="a", method="old", truth=[[10, 40], [60, 90]], intervals=[[10, 40]]),
            dict(id="a", method="new", truth=[[10, 40], [60, 90]], intervals=[[12, 38], [60, 90]])]
    result = paired_length_errors(rows)
    assert result["common_manual_objects"] == 1
    assert result["methods"]["old"]["length_mae_px"] == 0
    assert result["methods"]["new"]["length_mae_px"] == 4


def test_model_roundtrip_and_rejects_control_authority(tmp_path):
    torch = pytest.importorskip("torch")
    model = ContextPhaseModel()
    x = phase_features(np.random.default_rng(2).normal(120, 10, (30, 100)).astype(np.float32))
    path = tmp_path / "phase.pt"
    model.save(path)
    loaded = ContextPhaseModel.load(path)
    np.testing.assert_array_equal(model.predict(x), loaded.predict(x))
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["control_authorized"] = True
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="contract"):
        ContextPhaseModel.load(path)


def test_context_refinement_never_adds_bodies_or_accepts_ambiguous_or_large_changes():
    original = [(20, 60), (90, 130)]
    assert refine_shadow_with_context(original, [(22, 58), (150, 190)], 200) == [(22., 58.), (90., 130.)]
    assert refine_shadow_with_context(original, [(22, 58), (23, 59)], 200) == original
    assert refine_shadow_with_context(original, [(10, 60)], 200) == original
    assert refine_shadow_with_context([], [(20, 60)], 200) == []
