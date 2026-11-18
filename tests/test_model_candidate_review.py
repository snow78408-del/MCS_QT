from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vision.model_review import DinoCandidateClassifier, ReviewedEndpointModel, axial_phase_evidence


def test_wider_context_retains_neck_outside_original_candidate_view():
    from backend.vision.model_review import dino_candidate_crops
    image=np.zeros((32,500),np.uint8)
    image[:,275:290]=123
    original=dino_candidate_crops(image,[[150.,200.]],'candidate_context_v1')
    wider=dino_candidate_crops(image,[[150.,200.]],'candidate_context_v1',context_margin_scale=3.)
    np.testing.assert_array_equal(original[0],wider[0])
    assert original[1].max()==0 and wider[1].max()==123
    assert len(original)==len(wider)==2 and wider[1].shape[1]>original[1].shape[1]


@pytest.mark.parametrize('scale',[True,0.,.5,5.,float('nan')])
def test_invalid_context_scale_is_rejected(scale):
    from backend.vision.model_review import dino_candidate_crops
    with pytest.raises(ValueError,match='context margin'):
        dino_candidate_crops(np.zeros((32,100),np.uint8),[],'candidate_context_v1',context_margin_scale=scale)


def test_head_binds_context_scale_and_encoder_resolution(tmp_path):
    path=tmp_path/'head.npz'
    metadata=dict(backbone_sha256='bound',production_authorized=False,feature_layout='candidate_context_v1',
                  review_task='phase_and_extent',context_margin_scale=3.,encoder_image_size=224)
    np.savez(path,coef=np.zeros((2,4)),intercept=np.zeros(2),classes=[0,1],metadata=json.dumps(metadata))
    calls=[]
    def encode(crops,**kwargs):
        calls.append([c.shape for c in crops]);return np.ones((len(crops),2))
    with pytest.raises(ValueError,match='input resolution'):
        DinoCandidateClassifier(path,SimpleNamespace(image_size=112,encode_many=encode),'bound')
    model=DinoCandidateClassifier(path,SimpleNamespace(image_size=224,encode_many=encode),'bound')
    image=np.zeros((32,500),np.uint8)
    serial=model.review_candidates(image,[[150.,200.]])
    assert calls[0][1][1]>200
    assert model.review_frames([(image,[[150.,200.]])])[0]==serial


def channel_image():
    image = np.full((32, 300), 40, np.uint8)
    image[24:30, 40:100] = 100
    image[24:30, 160:220] = 100
    return image


@pytest.mark.parametrize('groups',[['chip_a','chip_b'],None,['chip_a'],['chip_a','chip_a'],['chip_a','']])
def test_multi_chip_cnn_checkpoint_requires_explicit_distinct_groups(tmp_path,groups):
    import torch
    from backend.vision.model_review import CurrentChipCnn
    from backend.vision.learned_phase import build_native_context_network
    path=tmp_path/'cnn.pt'
    torch.save(dict(schema='rough-phase-cnn-v1',production_authorized=False,
        training_method='multi_chip_review_training',training_chip_groups=groups,
        architecture='native_context_cnn_v1',photometric_gain=1.,threshold=.5,
        input_preprocessing=dict(channel_span_px=31,row_center=True),
        state_dict=build_native_context_network().state_dict()),path)
    if groups==['chip_a','chip_b']:
        model=CurrentChipCnn(path)
        assert model.probability(np.zeros((32,100),np.uint8)).shape==(100,)
    else:
        with pytest.raises(ValueError,match='distinct explicit training groups'):
            CurrentChipCnn(path)


class FakeEndpoint:
    metadata = dict(flow_direction="right_to_left")

    def __init__(self, intervals):
        self.intervals = intervals
        self.calls = 0

    def predict(self, gray, *, ignored_ranges=()):
        self.calls += 1
        return dict(intervals=self.intervals, excluded=[])

    def refine_candidates(self, gray, intervals, *, ignored_ranges=()):
        self.calls += 1
        return dict(intervals=intervals, excluded=[])

    def predict_and_refine(self, gray, intervals, *, ignored_ranges=()):
        self.calls += 1
        return dict(intervals=self.intervals, excluded=[]), dict(intervals=intervals, excluded=[])


def reviewer(original, cnn, scores):
    endpoint = FakeEndpoint(original)
    classified = []

    def classify(gray, intervals):
        classified.extend(intervals)
        return scores

    model = ReviewedEndpointModel(endpoint, SimpleNamespace(propose=lambda image: cnn),
                                  SimpleNamespace(scores=classify))
    return model, endpoint, classified


def test_actual_review_path_checks_cnn_and_classifier_and_rejects_gap():
    model, endpoint, classified = reviewer([[40, 100], [150, 175]], [[41, 101]], [.9, .1])
    result = model.predict(channel_image())
    assert result["intervals"] == [[40, 100]]
    assert result["candidate_reviews"][1]["status"] == "model_rejected_phase"
    assert endpoint.calls == 1 and len(classified) == 2
    assert result["model_calls"] == dict(endpoint=1, cnn=1, dino_crops=2)
    assert result["physical_measurement_accepted"] is False


@pytest.mark.parametrize("invalid", [False, True])
def test_dino_batch_preserves_candidate_order_and_checks_all_features(tmp_path, invalid):
    path = tmp_path / "head.npz"
    np.savez(path, coef=np.array([[1., -1.]]), intercept=np.array([0.]), classes=[0, 1],
             metadata=json.dumps(dict(backbone_sha256="bound", production_authorized=False)))
    calls = []

    def encode_many(crops):
        calls.append([crop.shape for crop in crops])
        return np.array([[1., 0.], [0., np.nan if invalid else 1.]])

    encoder = SimpleNamespace(encode_many=encode_many)
    model = DinoCandidateClassifier(path, encoder, "bound")
    image = np.zeros((32, 200))
    assert model.scores(image, []) == [] and calls == []
    if invalid:
        with pytest.raises(ValueError, match="feature"):
            model.scores(image, [[20, 60], [110, 160]])
    else:
        scores = model.scores(image, [[20, 60], [110, 160]])
        assert scores[0] > .5 > scores[1]
    assert len(calls) == 1 and len(calls[0]) == 2


def test_dino_encoder_bounds_batches_and_preserves_order():
    from backend.vision.model_bundle import DinoEncoder

    torch = pytest.importorskip("torch")
    calls = []

    def process(*, images, **kwargs):
        calls.append(len(images))
        values = [np.asarray(image)[0, 0, 0] for image in images]
        return dict(values=torch.tensor(values, dtype=torch.float32))

    class Model:
        config = SimpleNamespace(hidden_size=2)

        def __call__(self, *, values):
            return SimpleNamespace(last_hidden_state=torch.stack((values, values + 1), dim=1)[:, None])

    encoder = DinoEncoder.__new__(DinoEncoder)
    encoder.torch, encoder.processor, encoder.model = torch, process, Model()
    assert encoder.encode_many([]).shape == (0, 2) and calls == []
    images = [np.full((10, 20), value, np.uint8) for value in range(9)]
    np.testing.assert_array_equal(encoder.encode_many(images), np.array([[i, i + 1] for i in range(9)]))
    assert calls == [4, 4, 1]
    calls.clear()
    np.testing.assert_array_equal(encoder.encode_many(images, batch_size=8), np.array([[i, i + 1] for i in range(9)]))
    assert calls == [8, 1]
    for invalid in (True, 0, 33):
        with pytest.raises(ValueError, match='batch size'):
            encoder.encode_many(images, batch_size=invalid)
    np.testing.assert_array_equal(encoder(images[3]), [3, 4])


def test_multiframe_dino_review_keeps_empty_frames_and_candidate_identity(tmp_path):
    path = tmp_path / 'head.npz'
    np.savez(path, coef=np.array([[1., -1., .1, -.1], [-1., 1., -.1, .1]]), intercept=np.zeros(2), classes=[0, 1],
        metadata=json.dumps(dict(backbone_sha256='bound', production_authorized=False,
                                 feature_layout='candidate_context_v1', review_task='phase_and_extent')))
    calls = []

    def encode_many(crops, *, batch_size=4):
        calls.append((len(crops), batch_size))
        return np.asarray([[float(np.mean(crop)) + 1., 200. - float(np.mean(crop))] for crop in crops])

    model = DinoCandidateClassifier(path, SimpleNamespace(encode_many=encode_many), 'bound')
    frames = [(np.full((32, 220), 20, np.uint8), [[20., 60.], [90., 150.]]),
              (np.zeros((32, 220), np.uint8), []),
              (np.full((32, 220), 180, np.uint8), [[30., 100.]])]
    serial = [model.review_candidates(image, pairs) for image, pairs in frames]
    calls.clear()
    batched = model.review_frames(frames, encoder_batch_size=16)
    assert calls == [(6, 16)]
    assert [result['encoder_crops'] for result in batched] == [4, 0, 2]
    assert batched == serial
    with pytest.raises(ValueError, match='source frames'):
        model.review_frames(frames * 6)
    with pytest.raises(ValueError, match='batch size'):
        model.review_frames(frames, encoder_batch_size=64)
    assert model.review_frames([(frames[0][0], [])]) == [dict(reviews=[], encoder_crops=0)]


def test_identical_crops_reuse_encoding_but_keep_endpoint_features_and_frame_scope(tmp_path):
    from backend.vision.model_review import ENDPOINT_CONTEXT_LAYOUT

    path = tmp_path / 'head.npz'
    # Four DINO features plus two endpoints with 84 native features each.
    coef = np.zeros((2, 172))
    coef[0, 4], coef[1, 88] = 2., -2.
    np.savez(path, coef=coef, intercept=np.zeros(2), classes=[0, 1], metadata=json.dumps(dict(
        backbone_sha256='bound', production_authorized=False, feature_layout=ENDPOINT_CONTEXT_LAYOUT,
        review_task='phase_and_extent')))
    calls = []

    def encode_many(crops, *, batch_size=4):
        calls.append((len(crops), batch_size))
        return np.tile([1., 2.], (len(crops), 1))

    model = DinoCandidateClassifier(path, SimpleNamespace(encode_many=encode_many), 'bound')
    image = np.random.default_rng(42).integers(0, 255, (32, 220), dtype=np.uint8)
    # Both pairs have identical integer crop bounds, different subpixel endpoints.
    pairs = [[40.375, 100.375], [40.5, 100.5]]
    serial = model.review_candidates(image, pairs)
    assert calls == [(2, 4)] and serial['encoder_crops'] == 2
    assert serial['reviews'][0] != serial['reviews'][1]
    calls.clear()
    batched = model.review_frames([(image, pairs), (image.copy(), pairs)], encoder_batch_size=16)
    assert calls == [(4, 16)] and batched == [serial, serial]
    calls.clear()
    assert model.review_candidates(image, pairs) == serial
    assert calls == [(2, 4)]  # No state leaks to a later invocation.


def test_cnn_additions_receive_endpoint_refinement_and_dino_review():
    model, _, _ = reviewer([[40, 100]], [[41, 101], [160, 220]], [.9, .8])
    result = model.predict(channel_image())
    assert result["intervals"] == [[40, 100], [160, 220]]
    assert result["candidate_reviews"][1]["source"] == "cnn_addition"


def test_fast_preparation_defers_dino_until_reviewing_the_same_frame():
    model, endpoint, classified = reviewer([[40, 100]], [[41, 101]], [.9])
    image = channel_image()
    prepared = model.prepare(image)
    assert classified == [] and endpoint.calls == 1
    result = model.review(image, prepared)
    assert len(classified) == 1 and result["intervals"] == [[40, 100]]


def test_two_supporting_models_accept_a_candidate_and_preserve_disagreement():
    model, _, _ = reviewer([[40, 100]], [], [.9])
    result = model.predict(channel_image())
    assert result["intervals"] == [[40, 100]]
    assert result["candidate_reviews"][0]["model_disagreement"] is True
    assert result["candidate_reviews"][0]["supporting_models"] == 2


@pytest.mark.parametrize("original,cnn", [([[40, 100]], []), ([], [[40, 100]])])
def test_weak_dino_with_only_one_phase_model_preserves_uncertainty(original, cnn):
    model, _, _ = reviewer(original, cnn, [.5447])
    result = model.predict(channel_image())
    assert result["intervals"] == []
    assert result["candidate_reviews"][0]["status"] == "weak_dino_single_phase_support"
    assert result["candidate_reviews"][0]["supporting_models"] == 2
    assert result["single_phase_dino_minimum_score"] == .6


def test_one_model_cannot_accept_a_gap_and_two_phase_models_can_override_a_weak_dino_vote():
    model, _, _ = reviewer([[40, 100]], [], [.4])
    assert model.predict(channel_image())["intervals"] == []
    model, _, _ = reviewer([[40, 100]], [[41, 101]], [.4999])
    result = model.predict(channel_image())
    assert result["intervals"] == [[40, 100]]
    assert result["candidate_reviews"][0]["votes"] == dict(endpoint=True, cnn=True, dino=False)


def test_overlapping_approved_candidates_are_both_marked_uncertain():
    model, _, _ = reviewer([[40, 100], [160, 220]], [[10, 55], [60, 105], [160, 220]], [.9, .9, .9])
    result = model.predict(channel_image())
    assert result["intervals"] == [[160, 220]]
    assert sum(row["status"] == "overlapping_model_proposals" for row in result["candidate_reviews"]) == 2


def test_normalized_model_agreement_cannot_override_missing_raw_phase_signal():
    model, _, _ = reviewer([[40, 100]], [[40, 100]], [.9])
    result = model.predict(np.full((32, 300), 80, np.uint8))
    assert result["intervals"] == []
    assert result["candidate_reviews"][0]["status"] == "insufficient_raw_phase_evidence"
    assert result["model_calls"] == dict(endpoint=1, cnn=1, dino_crops=1)


def test_raw_phase_gate_excludes_fixed_spot_and_accepts_supported_single_body():
    image = np.tile(np.linspace(80, 110, 519), (35, 1)).astype(np.uint8)
    image[4:31, 205:217] = 0
    assert not axial_phase_evidence(image, [(205., 217.)])["sufficient"]
    image[26:32, 300:340] = 160
    assert axial_phase_evidence(image, [(205., 217.)])["sufficient"]


def test_raw_phase_gate_preserves_noise_only_uncertainty():
    image = np.random.default_rng(9).normal(50, 3, (35, 519))
    assert not axial_phase_evidence(image)["sufficient"]


@pytest.mark.parametrize("values", [[], [float("nan")], [2.]])
def test_incomplete_or_invalid_review_scores_fail_explicitly(values):
    model, _, _ = reviewer([[40, 100]], [[40, 100]], values)
    with pytest.raises(ValueError):
        model.predict(np.zeros((32, 300)))


def test_dino_head_validates_backbone_and_uses_actual_encoder(tmp_path):
    path = tmp_path / "head.npz"
    metadata = dict(backbone_sha256="bound", production_authorized=False)
    np.savez(path, coef=np.array([[1., -1.]]), intercept=np.array([0.]), classes=[0, 1],
              metadata=json.dumps(metadata))
    calls = []

    def encode(image):
        calls.append(image.shape)
        return np.array([1., 0.])

    model = DinoCandidateClassifier(path, encode, "bound")
    assert model.scores(np.zeros((32, 200)), [[40, 100]])[0] > .5
    assert len(calls) == 1
    with pytest.raises(ValueError, match="binding"):
        DinoCandidateClassifier(path, encode, "changed")
