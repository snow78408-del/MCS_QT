from __future__ import annotations

import json

import numpy as np
import pytest

from backend.vision.reference_endpoints import (ReferenceEndpointModel, endpoint_context_features,
                                               phase_probability_intervals, refine_endpoint_heatmaps)


def checkpoint(path, **changes):
    metadata = dict(schema="reference-endpoint-forest-v1", control_authorized=False, feature_kind="raw",
                    threshold=.55, radius_fraction=.4, move_penalty=0., head_scale=[1., 1., 1.])
    arrays = dict(roots=np.array([0]), left=np.array([1, -1, -1]), right=np.array([2, -1, -1]),
                  feature=np.array([0, -2, -2]), threshold=np.array([0., -2., -2.]),
                  values=np.array([[.5, .1, .1], [.2, .05, .05], [.8, .2, .2]]))
    metadata.update(changes.pop("metadata", {}))
    arrays.update(changes)
    np.savez(path, metadata=json.dumps(metadata), **arrays)
    return path


def test_array_forest_evaluates_branches_without_training_dependencies(tmp_path):
    model = ReferenceEndpointModel(checkpoint(tmp_path / "model.npz"))
    image = np.zeros((32, 200), np.float32)
    image[:, 90:] = 30
    features = endpoint_context_features(image)
    scores = model.predict_scores(image)
    expected = np.where(features[:, 0, None] <= 0, [.2, .05, .05], [.8, .2, .2])
    np.testing.assert_allclose(scores, expected)
    assert not model.arrays["values"].flags.writeable


def test_grouped_forest_traversal_preserves_more_than_one_tree_chunk(tmp_path):
    count = 70
    path = checkpoint(tmp_path / "many_trees.npz", roots=np.arange(count),
                      left=np.full(count, -1), right=np.full(count, -1), feature=np.full(count, -2),
                      threshold=np.zeros(count), values=np.tile([.2, .4, .6], (count, 1)))
    model = ReferenceEndpointModel(path)
    np.testing.assert_allclose(model.predict_scores(np.zeros((32, 200))),
                               np.tile([.2, .4, .6], (200, 1)))


def test_local_endpoint_mlp_uses_declared_weights_at_original_columns(tmp_path):
    rng = np.random.default_rng(83)
    hidden = rng.normal(0, .05, (8, 204))
    bias = rng.normal(0, .1, 8)
    output = rng.normal(0, .1, (8, 2))
    intercept = np.array([.05, -.03])
    path = checkpoint(tmp_path/'local.npz',
        metadata=dict(local_correction=dict(feature_kind='raw', strength=.375, architecture='context_mlp_v1')),
        local_hidden_coef=hidden,local_hidden_intercept=bias,local_coef=output,local_intercept=intercept)
    model = ReferenceEndpointModel(path)
    image = rng.normal(80, 20, (32, 200)).astype(np.float32)
    expected = np.clip(np.tanh(endpoint_context_features(image)@hidden.T+bias)@output+intercept, -.8, .8)
    np.testing.assert_allclose(model.local_endpoint_shifts(image), expected)
    assert not model.arrays['local_hidden_coef'].flags.writeable


@pytest.mark.parametrize('change', ['dimension','nonfinite','oversized','architecture'])
def test_invalid_local_endpoint_mlp_is_rejected(tmp_path, change):
    settings=dict(feature_kind='raw', strength=.375, architecture='context_mlp_v1')
    arrays=dict(local_hidden_coef=np.zeros((8,204)),local_hidden_intercept=np.zeros(8),
        local_coef=np.zeros((8,2)),local_intercept=np.zeros(2))
    if change=='dimension':
        arrays['local_coef']=np.zeros((7,2))
    elif change=='nonfinite':
        arrays['local_hidden_intercept'][0]=np.nan
    elif change=='oversized':
        arrays['local_hidden_coef']=np.zeros((129,204))
    else:
        settings['architecture']='unknown'
    with pytest.raises(ValueError,match='local endpoint'):
        ReferenceEndpointModel(checkpoint(tmp_path/'invalid_local.npz',metadata=dict(local_correction=settings),**arrays))


def test_shared_endpoint_maps_are_computed_once_for_both_phase_models(tmp_path, monkeypatch):
    model = ReferenceEndpointModel(checkpoint(tmp_path / "model.npz"))
    calls = []

    def scores(image):
        calls.append(image.shape)
        result = np.zeros((200, 3))
        result[40:101, 0] = 1.
        return result

    monkeypatch.setattr(model, "predict_scores", scores)
    original, cnn = model.predict_and_refine(np.zeros((32, 200)), [[41., 101.]])
    assert len(calls) == 1 and len(original["intervals"]) == len(cnn["intervals"]) == 1


@pytest.mark.parametrize("changes", [
    dict(left=np.array([0, -1, -1])),
    dict(right=np.array([9, -1, -1])),
    dict(feature=np.array([204, -2, -2])),
    dict(values=np.full((3, 3), np.nan)),
    dict(values=np.full((3, 3), 2.)),
    dict(metadata=dict(control_authorized=True)),
    dict(metadata=dict(head_scale=[0, 1, 1])),
    dict(metadata=dict(threshold="0.5")),
    dict(metadata=dict(radius_fraction=True)),
    dict(metadata=dict(local_correction="invalid")),
])
def test_corrupted_or_authorizing_models_are_rejected(tmp_path, changes):
    with pytest.raises(ValueError):
        ReferenceEndpointModel(checkpoint(tmp_path / "invalid.npz", **changes))


@pytest.mark.parametrize("kind", ["raw", "rowcenter"])
def test_features_are_offset_invariant_and_preserve_context(kind):
    image = np.random.default_rng(5).normal(70, 4, (32, 200)).astype(np.float32)
    features = endpoint_context_features(image, kind)
    assert features.shape == (200, 204)
    np.testing.assert_allclose(features, endpoint_context_features(image + 8, kind), atol=2e-5)


def test_endpoint_heads_recover_truncated_seed_without_changing_body_count():
    x = np.arange(240)
    scores = np.zeros((240, 3))
    scores[:, 1] = np.exp(-.5 * ((x - 50.2) / 2.) ** 2)
    scores[:, 2] = np.exp(-.5 * ((x - 110.3) / 2.) ** 2)
    result = refine_endpoint_heatmaps([(66., 104.)], scores, 36, .7, 0.)
    assert len(result) == 1
    assert result[0] == pytest.approx((50.2, 110.3), abs=.08)


def test_flat_endpoint_scores_preserve_seed_and_overlaps_are_rejected():
    assert refine_endpoint_heatmaps([(30., 80.)], np.zeros((160, 3)), 32, .7, 0.) == [(30., 80.)]
    with pytest.raises(ValueError):
        refine_endpoint_heatmaps([(30., 80.), (75., 110.)], np.zeros((160, 3)), 32, .7, 0.)


def test_masked_object_is_retained_as_excluded_and_empty_stays_unresolved(tmp_path, monkeypatch):
    model = ReferenceEndpointModel(checkpoint(tmp_path / "model.npz"))
    scores = np.zeros((240, 3))
    scores[40:101, 0] = 1.
    monkeypatch.setattr(model, "predict_scores", lambda image: scores)
    image = np.zeros((32, 240), np.uint8)
    result = model.predict(image, ignored_ranges=[(60, 65)])
    assert result["seed_count"] == 1 and result["intervals"] == []
    assert result["excluded"][0]["reason"] == "explicit_uncertain_or_occluded_region"
    assert result["frame_status"] == "unresolved" and result["control_authorized"] is False


def test_linear_local_correction_uses_image_context_and_preserves_intervals(tmp_path, monkeypatch):
    path = checkpoint(tmp_path / "model.npz", local_coef=np.zeros((204, 2)),
                      local_intercept=np.array([.1, -.1]),
                      metadata=dict(local_correction=dict(feature_kind="raw", strength=.5)))
    model = ReferenceEndpointModel(path)
    scores = np.zeros((240, 3))
    scores[40:101, 0] = 1.
    monkeypatch.setattr(model, "predict_scores", lambda image: scores)
    result = model.predict(np.zeros((32, 240), np.uint8))
    assert result["intervals"][0] == pytest.approx([39.5 + 1.55, 100.5 - 1.55], abs=.2)


def test_probability_decoder_retains_existing_subpixel_contract():
    values = np.zeros(300)
    values[60:121] = 1
    assert phase_probability_intervals(values, 32, .5)[0] == pytest.approx([59.5, 120.5], abs=.05)


@pytest.mark.parametrize("start,end", [(3, 64), (136, 197)])
def test_probability_decoder_keeps_complete_bodies_near_both_edges(start, end):
    values = np.zeros(200)
    values[start:end] = 1.
    assert phase_probability_intervals(values, 32, .5) == pytest.approx(
        np.array([[start - .5, end - .5]]), abs=.05)


@pytest.mark.parametrize("start,end", [(0, 61), (139, 200)])
def test_probability_decoder_rejects_bodies_without_two_visible_crossings(start, end):
    values = np.zeros(200)
    values[start:end] = 1.
    assert phase_probability_intervals(values, 32, .5) == []


@pytest.mark.parametrize("ranges", [[(10, 5)], [(0, np.nan)], [[1, 2, 3]]])
def test_invalid_occlusion_coordinates_are_rejected(tmp_path, ranges):
    model = ReferenceEndpointModel(checkpoint(tmp_path / "model.npz"))
    with pytest.raises(ValueError):
        model.predict(np.zeros((32, 200), np.uint8), ignored_ranges=ranges)


def test_replay_entry_uses_original_geometry_and_artifact_coordinates(tmp_path, monkeypatch):
    import cv2
    from tools.replay_endpoint_repair import replay_image

    model_path = checkpoint(tmp_path / "model.npz")
    image_path = tmp_path / "source.png"
    mask_path = tmp_path / "mask.png"
    walls_path = tmp_path / "walls.json"
    image = np.full((60, 260), 80, np.uint8)
    mask = np.zeros_like(image)
    mask[15:40, 65:70] = 255
    assert cv2.imwrite(str(image_path), image) and cv2.imwrite(str(mask_path), mask)
    walls_path.write_text(json.dumps([dict(x1=0, y1=10 / 60, x2=259 / 260, y2=10 / 60),
                                      dict(x1=0, y1=42 / 60, x2=259 / 260, y2=42 / 60)]))

    def scores(self, gray):
        values = np.zeros((gray.shape[1], 3))
        values[40:101, 0] = 1.
        return values

    monkeypatch.setattr(ReferenceEndpointModel, "predict_scores", scores)
    result = replay_image(model_path, image_path, walls_path, tmp_path / "replay", "right_to_left", mask_path)
    assert result["view_shape"][0] == 32 and result["source_shape"] == [60, 260]
    assert result["intervals"] == [] and len(result["excluded"]) == 1
    assert result["fixed_artifact_ranges"]
    assert result["real_hardware_operations"] == 0 and result["physical_measurement_accepted"] is False
    assert (tmp_path / "replay/result.json").exists()
