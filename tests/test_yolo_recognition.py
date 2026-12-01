from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from backend.vision.yolo_recognition import YoloReviewedRecognition


class Tensor:
    def __init__(self, data):
        self.data = np.asarray(data)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.data


class Yolo:
    def __init__(self):
        self.calls = 0

    def predict(self, *args, **kwargs):
        self.calls += 1
        return [
            SimpleNamespace(
                boxes=SimpleNamespace(
                    xyxy=Tensor([[20.0, 0.0, 60.0, 100.0], [80.0, 0.0, 120.0, 100.0]]), conf=Tensor([0.9, 0.8])
                )
            )
        ]


class Cnn:
    def __init__(self):
        self.calls = 0

    def probability(self, image):
        self.calls += 1
        return np.full(image.shape[1], 0.1)


class Classifier:
    def __init__(self):
        self.calls = 0

    def review_candidates(self, image, pairs):
        self.calls += 1
        return dict(reviews=[dict(phase_score=0.9, extent_score=0.9) for _ in pairs], encoder_crops=2 * len(pairs))

    def review_frames(self, frames, *, encoder_batch_size=16):
        return [self.review_candidates(image, pairs) for image, pairs in frames]


def model():
    return YoloReviewedRecognition(
        Yolo(),
        Cnn(),
        Classifier(),
        parameters=dict(profile="soft_fusion", variant="raw", confidence=0.75),
        flow_direction="right_to_left",
    )


def test_staged_review_uses_exact_frame_and_preserves_high_confidence_yolo_objects():
    observer = model()
    image = np.zeros((32, 220), np.uint8)
    prepared = observer.prepare(image)
    assert observer.yolo.calls == observer.cnn.calls == 1 and observer.classifier.calls == 0
    result = observer.review(image, prepared)
    assert result["intervals"] == [[20.0, 60.0], [80.0, 120.0]]
    assert result["model_calls"]["yolo"] == result["model_calls"]["cnn"] == 1
    assert result["model_calls"]["dino_encoder_crops"] == 4
    assert result["control_authorized"] is False
    with pytest.raises(ValueError, match="exact source"):
        observer.review(image + 1, prepared)
    observer.reset_feedback()
    with pytest.raises(ValueError, match="current session"):
        observer.review(image, prepared)


def test_masked_candidate_is_retained_in_review_but_not_feedback():
    observer = model()
    image = np.zeros((32, 220), np.uint8)
    result = observer.predict(image, ignored_ranges=[[35.0, 40.0]])
    assert result["intervals"] == [[80.0, 120.0]]
    assert len(result["candidate_reviews"]) == 2
    assert len(result["excluded"]) == 1
    session = observer.new_session()
    assert session._session != observer._session
    assert session._lock is observer._lock
    assert session._review_lock is observer._review_lock


def test_temporal_review_uses_original_dino_and_never_promotes_size():
    from backend.vision.temporal_support import TemporalReviewSettings

    observer = model()
    image = np.zeros((32, 220), np.uint8)
    prepared = observer.prepare(image)
    raw = next(c for c in prepared['candidates'] if c['interval'] == [20., 60.])
    raw['yolo_confidence'] = .5
    result = observer.review(image, prepared)
    options = dict(timestamps=[1., 1.1, 1.2], settings=TemporalReviewSettings(55., .15, 'synthetic motion bound'))
    reviewed = observer.review_temporal_frame(image, prepared, result, {'intervals': [[24., 64.]]},
        {'intervals': [[16., 56.]]}, **options)
    assert reviewed['intervals'] == result['intervals'] == [[80., 120.]]
    assert reviewed['detected_intervals'] == [[20., 60.], [80., 120.]]
    assert reviewed['size_pending_intervals'] == [[20., 60.]]
    assert reviewed['model_calls']['temporal_dino_candidates'] == 1
    assert reviewed['temporal_review']['size_feedback_eligible'] is False


def test_temporal_review_rejects_repeated_stationary_or_aliased_objects():
    from backend.vision.temporal_support import TemporalReviewSettings, bracketed_candidates

    settings = TemporalReviewSettings(60., .15, 'synthetic motion bound')
    options = dict(timestamps=[1., 1.1, 1.2], width=100, direction='left_to_right', settings=settings)
    assert not bracketed_candidates([(14., 24.)], [(14., 24.)], [(14., 24.)], **options)
    assert not bracketed_candidates([(10., 18.), (19., 27.)], [(13., 21.)], [(16., 24.)], **options)
    assert not bracketed_candidates([(10., 18.)], [(13., 21.)], [(16., 24.)],
        **dict(options,timestamps=[1.,1.1,1.4]))


def test_three_head_staged_and_batched_paths_preserve_detection_without_size_feedback():
    class ThreeHead(Classifier):
        review_task = 'phase_object_and_extent'

        def review_candidates(self, image, pairs):
            self.calls += 1
            return dict(reviews=[dict(phase_score=.99, object_score=.99 if i == 0 else .1,
                                     extent_score=.1 if i == 0 else .99) for i, _ in enumerate(pairs)],
                        encoder_crops=2 * len(pairs))

    observer = YoloReviewedRecognition(Yolo(), Cnn(), ThreeHead(), parameters=dict(
        profile='soft_fusion', variant='raw', confidence=.75, review_confidence=.1,
        object_phase_min=.5, object_complete_min=.9, size_extent_min=.9), flow_direction='right_to_left')
    image = np.zeros((32, 220), np.uint8)
    prepared = observer.prepare(image)
    result = observer.review(image, prepared)
    assert result['intervals'] == []
    assert result['detected_intervals'] == result['size_pending_intervals'] == [[20., 60.]]
    assert result['physical_measurement_accepted'] is result['control_authorized'] is False
    assert result['model_calls']['dino_candidates'] == 2
    assert observer.review_many([image], [prepared])[0] == result


def test_batch_dino_review_does_not_hold_candidate_predictor_lock():
    import threading

    observer = model()
    image = np.zeros((32, 220), np.uint8)
    prepared = observer.prepare(image)
    entered, release = threading.Event(), threading.Event()
    original = observer.classifier.review_frames
    failures = []

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(3.)
        return original(*args, **kwargs)

    def review():
        try:
            observer.review_many([image], [prepared])
        except BaseException as exc:
            failures.append(exc)

    observer.classifier.review_frames = blocked
    worker = threading.Thread(target=review)
    worker.start()
    try:
        assert entered.wait(3.)
        assert observer._lock.acquire(timeout=.5)
        try:
            next_frame = observer.prepare(image)
            assert next_frame['candidates'] and observer.yolo.calls == 2
        finally:
            observer._lock.release()
    finally:
        release.set()
        worker.join(timeout=3.)
    assert not worker.is_alive() and failures == []


def test_private_calibration_runs_after_actual_staged_review():
    from backend.vision.endpoint_calibration import EndpointCalibration
    from backend.vision.calibrated_recognition import CalibratedRecognition

    calibration = EndpointCalibration(
        np.zeros((157, 2)),
        np.array([-0.03, 0.03]),
        dict(
            schema="private-endpoint-calibration-v1",
            context_id="chip",
            control_authorized=False,
            training_source_sha256=["a" * 64],
        ),
    )
    base = model()
    wrapped = CalibratedRecognition(base, calibration, context_id="chip")
    image = np.zeros((32, 220), np.uint8)
    prepared = wrapped.prepare(image)
    result = wrapped.review(image, prepared)
    assert result["intervals"][0][0] < 20.0 and result["intervals"][0][1] > 60.0
    assert result["model_calls"]["yolo"] == 1 and result["model_calls"]["private_endpoint_calibration"] == 1
    wrapped.reset_feedback()
    assert not wrapped.feedback_context_current(prepared)


def test_cycle_review_preserves_single_frame_decisions_and_rejects_old_contexts():
    observer = model()
    frames = [np.full((32, 220), value, np.uint8) for value in (10, 20, 30)]
    prepared = [observer.prepare(image) for image in frames]
    expected = [observer.review(image, source) for image, source in zip(frames, prepared)]
    actual = observer.review_many(frames, prepared, encoder_batch_size=16)
    assert actual == expected
    with pytest.raises(ValueError, match='matching batches'):
        observer.review_many(frames, prepared[:1])
    with pytest.raises(ValueError, match='exact source'):
        observer.review_many(frames[::-1], prepared)
    observer.reset_feedback()
    with pytest.raises(ValueError, match='current session'):
        observer.review_many(frames, prepared)


def test_cycle_review_rejects_a_session_change_during_actual_inference():
    observer = model()
    image = np.zeros((32, 220), np.uint8)
    prepared = observer.prepare(image)
    original = observer.classifier.review_frames

    def reset_during_review(*args, **kwargs):
        result = original(*args, **kwargs)
        observer.reset_feedback()
        return result

    observer.classifier.review_frames = reset_during_review
    with pytest.raises(ValueError, match='changed during batch'):
        observer.review_many([image], [prepared])


def test_unused_variants_keep_geometric_support_without_dino_inference():
    observer = model()
    observer.parameters.update(allow_cnn_additions=True, cnn_threshold=.5, addition_threshold=.9)
    image = np.zeros((32, 220), np.uint8)
    prepared = observer.prepare(image)

    def candidate(pair, origin, variant, confidence=0., thresholds=()):
        return dict(interval=pair, origins=[[origin, variant]], yolo_confidence=confidence,
                    cnn_thresholds=list(thresholds), cnn_body_probability=.95, cnn_agreement=.95)

    prepared['candidates'] = [
        candidate([20., 60.], 'yolo', 'raw', .9),
        candidate([21., 61.], 'yolo', 'local_mlp', .9),
        candidate([90., 130.], 'cnn', 'raw', thresholds=[.5]),
        # This unselected variant still supplies the existing YOLO support
        # required to accept the CNN addition. It must not be discarded.
        candidate([91., 131.], 'yolo', 'local_mlp', .2),
        candidate([150., 190.], 'cnn', 'raw', thresholds=[.3]),
    ]
    result = observer.review(image, prepared)
    assert result['intervals'] == [[20., 60.], [90., 130.]]
    assert result['model_calls']['dino_candidates'] == 2
    assert result['model_calls']['dino_skipped_candidates'] == 3
    assert len(result['candidate_reviews']) == 5
    assert [r['dino_review_status'] for r in result['candidate_reviews']] == [
        'executed', 'not_required_by_selection', 'executed',
        'not_required_by_selection', 'not_required_by_selection']
    assert result['candidate_reviews'][3]['phase_score'] is None
    assert observer.review_many([image], [prepared])[0] == result


def test_cnn_short_body_cannot_supply_diameter_with_only_partial_yolo_overlap():
    observer = model()
    observer.parameters.update(allow_cnn_additions=True, cnn_threshold=.5, addition_threshold=.9)
    image = np.zeros((32, 520), np.uint8)
    prepared = observer.prepare(image)
    prepared['candidates'] = [
        dict(interval=[236.56, 301.04], origins=[['yolo', 'raw']], yolo_confidence=.53,
             cnn_thresholds=[], cnn_body_probability=.95, cnn_agreement=.5),
        dict(interval=[257.52, 297.91], origins=[['cnn', 'raw']], yolo_confidence=0.,
             cnn_thresholds=[.5], cnn_body_probability=.95, cnn_agreement=1.),
    ]
    result = observer.review(image, prepared)
    assert result['intervals'] == []
    assert result['candidate_reviews'][1]['selection_status'] == 'cnn_extent_not_corroborated'
    assert observer.review_many([image], [prepared])[0] == result


def test_no_decision_candidates_preserve_unresolved_state_and_actual_model_calls():
    observer = model()
    observer.parameters['confidence'] = .95
    image = np.zeros((32, 220), np.uint8)
    result = observer.predict(image)
    assert result['intervals'] == [] and len(result['candidate_reviews']) == 2
    assert result['frame_status'] == 'model_review_unresolved'
    assert result['model_calls']['dino_candidates'] == result['model_calls']['dino_encoder_crops'] == 0
    assert 'dinov2_phase_extent_head' not in result['models_executed']


def test_single_frame_review_rejects_a_session_change_during_inference():
    observer = model()
    image = np.zeros((32, 220), np.uint8)
    prepared = observer.prepare(image)
    original = observer.classifier.review_candidates

    def reset_during_review(*args, **kwargs):
        result = original(*args, **kwargs)
        observer.reset_feedback()
        return result

    observer.classifier.review_candidates = reset_during_review
    with pytest.raises(ValueError, match='changed during review'):
        observer.review(image, prepared)


def test_low_confidence_yolo_reaches_existing_dino_before_rescue_decision():
    observer = YoloReviewedRecognition(
        Yolo(), Cnn(), Classifier(),
        parameters=dict(profile='soft_fusion', variant='raw', confidence=.95,
                        review_confidence=.2, rescue_phase_min=.85, rescue_extent_min=.85),
        flow_direction='right_to_left',
    )
    image = np.zeros((32, 220), np.uint8)
    prepared = observer.prepare(image)
    result = observer.review(image, prepared)
    assert result['intervals'] == [[20., 60.], [80., 120.]]
    assert result['model_calls']['dino_candidates'] == 2
    assert all(r['selection_status'] == 'selected_yolo_rescue' for r in result['candidate_reviews'])
    assert observer.review_many([image], [prepared])[0] == result
    assert result['control_authorized'] is False


@pytest.mark.parametrize('phase,extent', [(.99,.01), (.01,.99), (float('nan'),.99), (.99,None)])
def test_rescue_requires_both_phase_and_complete_extent(phase, extent):
    observer = model()
    observer.parameters.update(confidence=.95, review_confidence=.2, rescue_phase_min=.85, rescue_extent_min=.85)
    observer.classifier.review_candidates = lambda image,pairs: dict(
        reviews=[dict(phase_score=phase,extent_score=extent) for _ in pairs], encoder_crops=2*len(pairs))
    result = observer.predict(np.zeros((32,220),np.uint8))
    assert result['intervals'] == []
    assert all(r['selection_status'] == 'rejected_rescue_deep_review' for r in result['candidate_reviews'])


def test_explicit_primary_review_can_reject_high_confidence_filament_tip():
    observer = model()
    observer.parameters.update(primary_phase_min=.7, primary_extent_min=.8)
    observer.classifier.review_candidates = lambda image,pairs: dict(
        reviews=[dict(phase_score=.99,extent_score=.1),dict(phase_score=.99,extent_score=.95)],encoder_crops=4)
    result=observer.predict(np.zeros((32,220),np.uint8))
    assert result['intervals'] == [[80.,120.]]
    assert result['candidate_reviews'][0]['selection_status'] == 'rejected_primary_deep_review'
    assert result['candidate_reviews'][1]['selection_status'] == 'selected_yolo_primary'


def test_rescued_object_still_obeys_existing_mask_and_source_identity():
    observer = model()
    observer.parameters.update(confidence=.95,review_confidence=.2,rescue_phase_min=.85,rescue_extent_min=.85)
    image=np.zeros((32,220),np.uint8)
    prepared=observer.prepare(image,ignored_ranges=[[30.,40.]])
    result=observer.review(image,prepared)
    assert result['intervals'] == [[80.,120.]]
    assert result['excluded'][0]['interval'] == [20.,60.]
    assert result['candidate_reviews'][0]['selection_status'] != 'selected_yolo_rescue'
    with pytest.raises(ValueError,match='exact source'):
        observer.review(image+1,prepared)


@pytest.mark.parametrize('extra', [
    dict(review_confidence=.1), dict(review_confidence=.9),
    dict(primary_phase_min=float('nan')), dict(primary_extent_min=1.1),
    dict(rescue_phase_min=True), dict(review_confidence=.01),
])
def test_invalid_or_unqualified_review_policy_is_rejected(extra):
    with pytest.raises(ValueError):
        YoloReviewedRecognition(Yolo(),Cnn(),Classifier(),
            parameters=dict(profile='soft_fusion',variant='raw',confidence=.75,**extra),
            flow_direction='right_to_left')


def test_cnn_addition_cannot_reaccept_the_same_rejected_primary():
    observer=model()
    observer.parameters.update(primary_extent_min=.95,allow_cnn_additions=True,
                               cnn_threshold=.5,addition_threshold=.9)
    image=np.zeros((32,220),np.uint8);prepared=observer.prepare(image)
    prepared['candidates'][0].update(origins=[['yolo','raw'],['cnn','raw']],
        cnn_thresholds=[.5],cnn_body_probability=.99)
    observer.classifier.review_candidates=lambda image,pairs:dict(
        reviews=[dict(phase_score=.99,extent_score=.92),dict(phase_score=.99,extent_score=.99)],encoder_crops=4)
    result=observer.review(image,prepared)
    assert result['intervals']==[[80.,120.]]
    assert result['candidate_reviews'][0]['selection_status']=='rejected_primary_deep_review'


def test_cnn_review_does_not_bypass_yolo_rescue_confidence_floor():
    observer=model()
    observer.parameters.update(review_confidence=.6,rescue_phase_min=.8,rescue_extent_min=.8,
                               allow_cnn_additions=True,cnn_threshold=.5,addition_threshold=.95)
    image=np.zeros((32,220),np.uint8);prepared=observer.prepare(image)
    prepared['candidates'][0].update(origins=[['yolo','raw'],['cnn','raw']],yolo_confidence=.2,
        cnn_thresholds=[.5],cnn_body_probability=.1)
    result=observer.review(image,prepared)
    assert result['intervals']==[[80.,120.]]
    assert result['candidate_reviews'][0]['selection_status']!='selected_yolo_rescue'
