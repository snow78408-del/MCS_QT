from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vision.model_review import DinoCandidateClassifier, ReviewedEndpointModel
from backend.vision.recognition_feedback import RecognitionFeedbackPolicy, review_with_feedback


def prepared_frame():
    gray = np.zeros((32, 300), np.uint8)
    probability = np.zeros(300)
    probability[40:100] = 0.9
    probability[160:220] = 0.45
    prepared = dict(
        frame_sha256=hashlib.sha256(gray.tobytes()).hexdigest(),
        frame_shape=list(gray.shape),
        cnn_probability=probability,
        cnn_threshold=0.55,
        cnn_proposals=[[39.6, 99.4]],
        cnn_refined=[[50.0, 88.0]],
        candidates=[dict(interval=[50.0, 88.0], source="endpoint_model", cnn_agreement=True)],
        excluded=[],
        ignored_ranges=[],
        raw_phase_evidence=dict(sufficient=True),
        unclosed_structure_ranges=[],
    )
    return gray, prepared


def test_feedback_redecodes_threshold_and_repairs_short_body_with_actual_review():
    gray, prepared = prepared_frame()
    classified = []

    def classify(image, pairs):
        np.testing.assert_array_equal(image, gray)
        classified.extend(pairs)
        return [0.9 if b - a > 55 else 0.1 for a, b in pairs]

    result = review_with_feedback(gray, prepared, SimpleNamespace(scores=classify), RecognitionFeedbackPolicy())
    assert len(result["intervals"]) == 2 and all(b - a > 55 for a, b in result["intervals"])
    assert result["feedback_changed"]
    assert result["selected_parameters"][1]["cnn_threshold"] == 0.4
    assert result["model_calls"]["dino_crops"] == len(classified)
    assert result["model_calls"]["dino_encoder_crops"] == 2 * len(classified)
    assert len({tuple(p) for p in classified}) == len(classified)
    assert prepared["candidates"][0]["interval"] == [50.0, 88.0]


def test_rejected_extent_cannot_be_approved_by_two_old_phase_votes():
    gray, prepared = prepared_frame()
    result = review_with_feedback(
        gray, prepared, SimpleNamespace(scores=lambda image, pairs: [0.1] * len(pairs)), RecognitionFeedbackPolicy()
    )
    assert not result["intervals"]
    assert all(r["status"] == "extent_or_cnn_disagreement" for r in result["candidate_reviews"])


@pytest.mark.parametrize('whole_body_supported', [False, True])
def test_nearby_cnn_runs_require_independent_whole_body_support_before_merging(whole_body_supported):
    gray, prepared = prepared_frame()
    probability = np.zeros(gray.shape[1])
    probability[40:100] = .9
    probability[108:168] = .9
    pairs = [[39.5, 99.5], [107.5, 167.5]]
    endpoint_pairs = [[39.5, 167.5]] if whole_body_supported else pairs
    prepared.update(cnn_probability=probability, cnn_proposals=pairs, cnn_refined=endpoint_pairs,
                    candidates=[dict(interval=pair, source='endpoint_model', cnn_agreement=True)
                                for pair in endpoint_pairs])
    seen = []

    def classify(image, candidates, feature_cache):
        seen.extend(candidates)
        return dict(reviews=[dict(phase_score=.99, extent_score=.99 if b-a > 100 else .7)
                             for a, b in candidates], encoder_crops=2*len(candidates))

    result = review_with_feedback(gray, prepared, SimpleNamespace(review_candidates=classify),
                                  RecognitionFeedbackPolicy(early_stop_extent_score=.95))
    merged = [row for row in result['candidate_reviews'] if row.get('merged_cnn_intervals')]
    assert bool(merged) is whole_body_supported
    if not whole_body_supported:
        assert len(result['intervals']) == 2
        assert all(b-a < 100 for a, b in seen)
    else:
        assert any(b-a > 100 for a, b in result['intervals'])


def test_trained_endpoint_consistency_selects_aligned_ends_after_phase_review():
    gray, prepared = prepared_frame()
    prepared['candidates']=[dict(interval=p,source='endpoint_model',cnn_agreement=True)
        for p in ([49.,109.],[50.,110.])]
    shifts=np.full((gray.shape[1],2),.8)
    shifts[50,0]=0.
    shifts[110,1]=0.
    prepared['local_endpoint_shifts']=shifts
    classified=[]
    def classify(image,pairs):
        classified.extend(pairs)
        return [.9]*len(pairs)
    result=review_with_feedback(gray,prepared,SimpleNamespace(scores=classify),
        RecognitionFeedbackPolicy(local_endpoint_consistency_weight=.5))
    assert [50.,110.] in result['intervals']
    assert [49.,109.] not in result['intervals']
    assert [50.,110.] in classified


def test_endpoint_consistency_requires_real_same_frame_residuals():
    gray,prepared=prepared_frame()
    with pytest.raises(ValueError,match='trained endpoint residuals'):
        review_with_feedback(gray,prepared,SimpleNamespace(scores=lambda *_:[]),
            RecognitionFeedbackPolicy(local_endpoint_consistency_weight=.3))


def test_endpoint_consistency_accepts_float32_clipping_boundary_only():
    gray,prepared=prepared_frame()
    prepared['local_endpoint_shifts']=np.full((gray.shape[1],2),.8,dtype=np.float32)
    classifier=SimpleNamespace(scores=lambda image,pairs:[.9]*len(pairs))
    review_with_feedback(gray,prepared,classifier,RecognitionFeedbackPolicy(local_endpoint_consistency_weight=.3))
    prepared['local_endpoint_shifts'][0,0]=.81
    with pytest.raises(ValueError,match='bounded trained'):
        review_with_feedback(gray,prepared,classifier,RecognitionFeedbackPolicy(local_endpoint_consistency_weight=.3))


def test_precision_first_policy_does_not_override_negative_extent_with_phase_votes():
    gray, prepared = prepared_frame()
    classifier = SimpleNamespace(review_candidates=lambda image, pairs, feature_cache: dict(
        reviews=[dict(phase_score=.99, extent_score=.3) for _ in pairs], encoder_crops=2*len(pairs)))
    result = review_with_feedback(gray, prepared, classifier,
                                  RecognitionFeedbackPolicy(weak_extent_recovery=False))
    assert not result['intervals']


def test_extent_feedback_tests_changed_endpoints_on_the_actual_image():
    gray, prepared = prepared_frame()
    seen = []
    def classify(image, pairs, feature_cache):
        np.testing.assert_array_equal(image, gray)
        seen.extend(pairs)
        return dict(reviews=[dict(phase_score=.99, extent_score=.99 if b-a>43 else .6)
                              for a,b in pairs], encoder_crops=2*len(pairs))
    result = review_with_feedback(gray, prepared, SimpleNamespace(review_candidates=classify),
                                  RecognitionFeedbackPolicy(endpoint_search_fraction=.08))
    shifted = [r for r in result['candidate_reviews'] if r['source'] == 'endpoint_feedback']
    assert shifted and all(r['interval'] in seen for r in shifted)
    assert result['model_calls']['dino_crops'] <= 32


def test_feedback_can_translate_a_body_without_changing_its_length():
    gray, prepared = prepared_frame()
    margin = .08*(gray.shape[0]-1)
    target = [50.-margin, 88.-margin]
    def classify(image, pairs, feature_cache):
        return dict(reviews=[dict(phase_score=.99, extent_score=.99 if np.allclose(pair, target) else .6)
                             for pair in pairs], encoder_crops=2*len(pairs))
    result = review_with_feedback(gray, prepared, SimpleNamespace(review_candidates=classify),
        RecognitionFeedbackPolicy(endpoint_search_fraction=.08, endpoint_search_mode='both_ends', maximum_candidates=64))
    assert any(np.allclose(pair, target) for pair in result['intervals'])


def test_weak_extent_does_not_end_a_precision_search_early():
    gray, prepared = prepared_frame()
    result = review_with_feedback(gray, prepared, SimpleNamespace(scores=lambda image, pairs:[.6]*len(pairs)),
                                  RecognitionFeedbackPolicy(early_stop_extent_score=.9))
    assert len(result['feedback_trace']) == 3


def test_context_mlp_head_uses_actual_encodings_and_matches_exported_network(tmp_path):
    from backend.vision.model_review import dino_candidate_features
    hidden = np.arange(24, dtype=float).reshape(4,6)/50
    coef = np.array([[1.,-.5,.2,.1],[-.2,.3,.1,.8]])
    intercept = np.array([.1,-.1])
    path = tmp_path/'head.npz'
    metadata = dict(backbone_sha256='backbone', production_authorized=False,
                    feature_layout='candidate_context_v2', review_task='phase_and_extent',
                    head_architecture='context_mlp_v1')
    np.savez(path,coef=coef,intercept=intercept,hidden_coef=hidden,hidden_intercept=np.zeros(4),
             classes=[0,1],metadata=json.dumps(metadata))
    calls=[]
    def encode(image):
        calls.append(image.shape)
        return np.array([1.,2.,3.])
    model = DinoCandidateClassifier(path,encode,'backbone')
    result = model.review_candidates(np.arange(6000,dtype=np.float32).reshape(30,200),[[40.,100.]])
    features = dino_candidate_features(np.tile([1.,2.,3.],(2,1)),1,'candidate_context_v2')
    expected = 1/(1+np.exp(-(np.tanh(features @ hidden.T) @ coef.T+intercept)))
    assert len(calls)==2 and result['encoder_crops']==2
    assert result['reviews'][0]['phase_score'] == pytest.approx(expected[0,0])
    assert result['reviews'][0]['extent_score'] == pytest.approx(expected[0,1])


def test_local_endcap_evidence_checks_both_sides_and_preserves_strong_extent():
    gray, prepared = prepared_frame()
    prepared['endpoint_probability'] = np.zeros((gray.shape[1], 2))
    classifier = SimpleNamespace(review_candidates=lambda image, pairs, feature_cache: dict(
        reviews=[dict(phase_score=.99, extent_score=.7) for _ in pairs], encoder_crops=2*len(pairs)))
    policy = RecognitionFeedbackPolicy(minimum_endpoint_score=.5, strong_extent_score=.75,
                                        weak_extent_recovery=False)
    result = review_with_feedback(gray, prepared, classifier, policy)
    assert not result['intervals']
    prepared['endpoint_probability'][:] = .6
    assert review_with_feedback(gray, prepared, classifier, policy)['intervals']
    prepared['endpoint_probability'][:, 1] = .1
    assert not review_with_feedback(gray, prepared, classifier, policy)['intervals']
    classifier.review_candidates = lambda image, pairs, feature_cache: dict(
        reviews=[dict(phase_score=.99, extent_score=.8) for _ in pairs], encoder_crops=2*len(pairs))
    assert review_with_feedback(gray, prepared, classifier, policy)['intervals']
    del prepared['endpoint_probability']
    with pytest.raises(ValueError, match='endpoint probability'):
        review_with_feedback(gray, prepared, classifier, policy)


def test_feedback_refuses_a_different_frame_and_invalid_dino_output():
    gray, prepared = prepared_frame()
    with pytest.raises(ValueError, match="exact"):
        review_with_feedback(gray + 1, prepared, None, RecognitionFeedbackPolicy())
    with pytest.raises(ValueError, match="DINO"):
        review_with_feedback(
            gray,
            prepared,
            SimpleNamespace(scores=lambda image, pairs: [float("nan")] * len(pairs)),
            RecognitionFeedbackPolicy(),
        )


def test_feedback_budget_is_bounded_and_explicit():
    gray, prepared = prepared_frame()
    result = review_with_feedback(
        gray,
        prepared,
        SimpleNamespace(scores=lambda image, pairs: [0.9] * len(pairs)),
        RecognitionFeedbackPolicy(maximum_candidates=1),
    )
    assert result["feedback_budget_exhausted"] and result["model_calls"]["dino_crops"] == 1


def test_feedback_keeps_occlusion_and_unclosed_structure_visible():
    gray, prepared = prepared_frame()
    prepared["ignored_ranges"] = [[36.0, 60.0]]
    prepared["unclosed_structure_ranges"] = [[155.0, 240.0]]
    result = review_with_feedback(
        gray, prepared, SimpleNamespace(scores=lambda image, pairs: [0.9] * len(pairs)), RecognitionFeedbackPolicy()
    )
    assert not result["intervals"]
    assert any(r["status"] == "unclosed_axial_structure" for r in result["candidate_reviews"])


def test_complete_body_with_visible_endcaps_survives_internal_artifact():
    gray, prepared = prepared_frame()
    prepared["ignored_ranges"] = [[65.0, 75.0]]
    result = review_with_feedback(
        gray, prepared, SimpleNamespace(scores=lambda image, pairs: [0.9] * len(pairs)), RecognitionFeedbackPolicy()
    )
    assert result["intervals"]
    assert any(
        r["body_occluded"] and r["endpoints_clear"] and r["status"] == "accepted_optical_candidate"
        for r in result["candidate_reviews"]
    )


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(cnn_thresholds=[]),
        dict(cnn_thresholds=[float("nan")]),
        dict(minimum_phase_score=True),
        dict(maximum_candidates=65),
    ],
)
def test_invalid_feedback_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        RecognitionFeedbackPolicy(**kwargs)


def test_phase_only_head_cannot_silently_enable_feedback():
    with pytest.raises(ValueError, match="complete-extent"):
        ReviewedEndpointModel(
            SimpleNamespace(metadata={}),
            SimpleNamespace(probability=lambda image: []),
            SimpleNamespace(review_task="phase"),
            feedback={},
        )


def test_dino_extent_head_encodes_both_candidate_and_context_in_order(tmp_path):
    path = tmp_path / "head.npz"
    np.savez(
        path,
        coef=np.ones((1, 4)),
        intercept=np.zeros(1),
        classes=[0, 1],
        metadata=json.dumps(
            dict(
                backbone_sha256="bound",
                production_authorized=False,
                feature_layout="candidate_context_v1",
                review_task="complete_extent",
            )
        ),
    )
    calls = []

    def encode_many(images):
        calls.extend(image.shape for image in images)
        return np.tile([1.0, 2.0], (len(images), 1))

    classifier = DinoCandidateClassifier(path, SimpleNamespace(encode_many=encode_many), "bound")
    image = np.tile(np.arange(300, dtype=float), (32, 1))
    assert classifier.scores(image, [[40.0, 100.0], [160.0, 220.0]]) == pytest.approx(
        [0.87, 0.87], abs=0.01
    )
    assert len(calls) == 4 and calls[1][1] > calls[0][1] and calls[3][1] > calls[2][1]


def test_dino_separates_phase_from_extent_and_reuses_identical_encodings(tmp_path):
    path = tmp_path / "head.npz"
    np.savez(
        path,
        coef=np.array([[1.0, 1.0, 1.0, 1.0], [-1.0, -1.0, -1.0, -1.0]]),
        intercept=np.zeros(2),
        classes=[0, 1],
        metadata=json.dumps(
            dict(
                backbone_sha256="bound",
                production_authorized=False,
                feature_layout="candidate_context_v2",
                review_task="phase_and_extent",
            )
        ),
    )
    calls = []

    def encode_many(images):
        calls.append(len(images))
        return np.tile([1.0, 2.0], (len(images), 1))

    classifier = DinoCandidateClassifier(path, SimpleNamespace(encode_many=encode_many), "bound")
    image = np.tile(np.arange(200, dtype=np.uint8), (32, 1))
    cache = {}
    first = classifier.review_candidates(image, [[40.0, 100.0]], feature_cache=cache)
    second = classifier.review_candidates(image, [[40.0, 100.0]], feature_cache=cache)
    assert first["reviews"][0]["phase_score"] > 0.5 > first["reviews"][0]["extent_score"]
    assert first["reviews"] == second["reviews"] and len(calls) == 1
    assert first["encoder_crops"] == 2 and second["encoder_crops"] == 0


def test_multiband_evidence_retains_visible_center_when_shoulder_traces_cancel():
    from backend.vision.model_review import axial_phase_evidence, multiband_phase_evidence

    image = np.full((32, 200), 40.0, dtype=np.float32)
    image[11:21, 40:100] = 90.0
    assert not axial_phase_evidence(image)["sufficient"]
    assert multiband_phase_evidence(image)["sufficient"]
    noise = np.random.default_rng(4).normal(50, 3, (32, 200))
    assert not multiband_phase_evidence(noise)["sufficient"]


def test_private_length_range_handles_long_complete_body_and_keeps_cutoff_bodies_incomplete():
    from backend.vision.reference_endpoints import phase_probability_intervals

    probability = np.zeros(500)
    probability[40:370] = 0.9
    assert not phase_probability_intervals(probability, 30, 0.5)
    assert len(phase_probability_intervals(probability, 30, 0.5, maximum_length_channels=14.0)) == 1
    probability[:40] = 0.9
    assert not phase_probability_intervals(probability, 30, 0.5, maximum_length_channels=14.0)


def test_training_preserves_explicit_flow_direction(tmp_path):
    import cv2

    pytest.importorskip("sklearn")
    from backend.vision.reference_endpoints import ReferenceEndpointModel
    from tools.train_reviewed_endpoint import train

    source = tmp_path / "source.png"
    cv2.imwrite(str(source), np.random.default_rng(4).integers(20, 160, (60, 200), dtype=np.uint8))
    bundle = tmp_path / "parent.json"
    bundle.write_text(json.dumps(dict(flow_direction="right_to_left", components={})), encoding="utf-8")
    walls = [dict(x1=0.05, x2=0.95, y1=y, y2=y) for y in (0.2, 0.8)]
    manifest = tmp_path / "references.json"
    manifest.write_text(
        json.dumps(
            [
                dict(
                    source=str(source),
                    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    walls=walls,
                    references=[[40.0, 100.0]],
                    flow_direction="left_to_right",
                )
            ]
        ),
        encoding="utf-8",
    )
    output = tmp_path / "trained"
    train(manifest, bundle, output)
    assert ReferenceEndpointModel(output / "endpoint_model.npz").metadata["flow_direction"] == "left_to_right"
    assert json.loads((output / "bundle.json").read_text())["flow_direction"] == "left_to_right"


def test_native_cnn_exactly_preserves_context_classifier_at_original_pixel_width(tmp_path):
    torch = pytest.importorskip("torch")
    from backend.vision.learned_phase import context_mlp_to_cnn, native_context_features
    from backend.vision.model_review import CurrentChipCnn

    torch.manual_seed(8)
    classifier = torch.nn.Sequential(
        torch.nn.Linear(84, 48), torch.nn.Tanh(), torch.nn.Linear(48, 24), torch.nn.Tanh(), torch.nn.Linear(24, 1)
    ).eval()
    path = tmp_path / "cnn.pt"
    torch.save(
        dict(
            schema="rough-phase-cnn-v1",
            architecture="native_context_cnn_v1",
            training_method="current_chip_review_adaptation",
            production_authorized=False,
            photometric_gain=1.0,
            threshold=0.5,
            state_dict=context_mlp_to_cnn(classifier.state_dict()),
        ),
        path,
    )
    cnn = CurrentChipCnn(path)
    for width in (200, 523, 540):
        image = np.random.default_rng(width).integers(20, 100, (32, width), dtype=np.uint8)
        with torch.inference_mode():
            expected = classifier(torch.from_numpy(native_context_features(image))).sigmoid().numpy().ravel()
        actual = cnn.probability(image)
        assert actual.shape == (width,)
        np.testing.assert_allclose(actual, expected, atol=2e-7)


def test_loaded_feedback_model_runs_both_reviewers_and_redecodes_same_cnn_map():
    image, prepared = prepared_frame()
    image[24:30, 40:100] = 100
    image[24:30, 160:220] = 100
    calls = []

    def endpoint_predict(gray, pairs, *, ignored_ranges):
        calls.append("endpoint")
        return dict(intervals=[[50.0, 88.0]], excluded=[]), dict(intervals=[[50.0, 88.0]], excluded=[])

    def probability(gray):
        calls.append("cnn")
        return prepared["cnn_probability"].copy()

    def classify(gray, pairs):
        calls.extend("dino" for pair in pairs)
        return [0.9 if b - a > 55 else 0.1 for a, b in pairs]

    model = ReviewedEndpointModel(
        SimpleNamespace(metadata={}, predict_and_refine=endpoint_predict),
        SimpleNamespace(probability=probability, threshold=0.55, maximum_length_channels=6.0),
        SimpleNamespace(review_task="complete_extent", scores=classify),
        feedback={},
    )
    result = model.predict(image)
    assert len(result["intervals"]) == 2 and result["feedback_changed"]
    assert calls.count("cnn") == calls.count("endpoint") == 1
    assert calls.count("dino") == result["model_calls"]["dino_crops"]
    assert json.loads(json.dumps(result))['intervals']==result['intervals']


def test_feedback_state_is_local_and_rejects_old_context_and_out_of_order_results():
    from backend.vision.recognition_feedback import FeedbackParameterState

    state = FeedbackParameterState(0.55, 6.0)
    other = FeedbackParameterState(0.55, 6.0)
    first = state.snapshot()
    second = state.snapshot()
    result = dict(
        candidate_reviews=[
            dict(
                status="accepted_optical_candidate",
                dino_score=0.95,
                dino_extent_score=0.95,
                cnn_endpoints_supported=True,
                cnn_threshold=0.3,
                source="cnn_feedback",
                interval=[30.0, 350.0],
            )
        ]
    )
    assert state.commit(second, result, 30, 32.0)["changed"]
    assert state.snapshot()["cnn_threshold"] < 0.55
    assert state.snapshot()["maximum_length_channels"] > 10
    assert other.snapshot()["cnn_threshold"] == 0.55
    assert not state.commit(first, result, 30, 32.0)["committed"]
    before = state.snapshot()
    state.reset(keep_parameters=True)
    assert not state.commit(before, result, 30, 32.0)["committed"]
    assert state.snapshot()["cnn_threshold"] < 0.55
    state.reset(keep_parameters=False)
    assert state.snapshot()["cnn_threshold"] == 0.55 and state.snapshot()["maximum_length_channels"] == 6.0


def test_long_complete_cnn_run_can_be_recovered_by_reviewed_length_feedback():
    gray, prepared = prepared_frame()
    gray = np.zeros((30, 500), np.uint8)
    prepared.update(
        frame_sha256=hashlib.sha256(gray.tobytes()).hexdigest(),
        frame_shape=list(gray.shape),
        cnn_probability=np.r_[np.zeros(40), np.full(330, 0.9), np.zeros(130)],
        cnn_proposals=[],
        cnn_refined=[],
        candidates=[],
    )
    result = review_with_feedback(
        gray, prepared, SimpleNamespace(scores=lambda image, pairs: [0.9] * len(pairs)), RecognitionFeedbackPolicy()
    )
    assert len(result["intervals"]) == 1 and result["intervals"][0][1] - result["intervals"][0][0] > 300
    assert result["selected_parameters"][0]["maximum_length_channels"] > 6
    assert any(row["outside_training_length"] for row in result["candidate_reviews"])


def test_source_channel_ratio_is_invariant_to_unequal_rectification_pixel_rounding():
    import cv2
    from backend.vision.review_coordinates import source_channel_length_ratios

    source = np.array([[10.0, 20.0], [410.0, 20.0], [410.0, 50.0], [10.0, 50.0]], np.float32)
    ratios = []
    for height, width in ((30, 400), (24, 523), (32, 541)):
        destination = np.array(
            [[0.0, 0.0], [width - 1.0, 0.0], [width - 1.0, height - 1.0], [0.0, height - 1.0]], np.float32
        )
        transform = cv2.getPerspectiveTransform(source, destination)
        endpoints = cv2.perspectiveTransform(np.array([[[110.0, 35.0]], [[170.0, 35.0]]]), transform)
        pair = endpoints[:, 0, 0].tolist()
        ratios.extend(source_channel_length_ratios([pair], transform, (height, width)))
    np.testing.assert_allclose(ratios, [2.0, 2.0, 2.0], atol=1e-12)
