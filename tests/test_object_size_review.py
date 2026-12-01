from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from backend.vision.model_review import DinoCandidateClassifier
from backend.vision.object_size_review import finish_object_review, validate_object_policy
from backend.vision.recognition_observation import observation_summary


def policy():
    return dict(profile='soft_fusion', variant='raw', confidence=.75, review_confidence=.1,
                object_phase_min=.5, object_complete_min=.9, size_extent_min=.9)


def candidate(pair, phase=.99, obj=.99, extent=.99):
    return dict(interval=pair, phase_score=phase, object_score=obj, extent_score=extent,
                yolo_confidence=.8, selection_status='reviewed_not_selected')


def finish(candidates, masks=()):
    return finish_object_review(np.zeros((32, 300), np.uint8),
        dict(ignored_ranges=masks, model_calls=dict(yolo=1, cnn=1)), candidates,
        list(range(len(candidates))), dict(encoder_crops=2*len(candidates)), policy(), [])


def test_complete_object_with_uncertain_endpoints_is_visible_without_a_size():
    result = finish([candidate([20., 60.], extent=.1), candidate([90., 130.])])
    assert result['detected_intervals'] == [[20., 60.], [90., 130.]]
    assert result['intervals'] == [[90., 130.]]
    assert result['size_pending_intervals'] == [[20., 60.]]
    observation = observation_summary(result)
    assert [o['size_status'] for o in observation['objects']] == ['unavailable', 'optical_geometry_only']
    assert all(o['feedback_eligible'] is False for o in observation['objects'])
    assert observation['feedback_eligible'] is result['control_authorized'] is False


def test_connected_water_head_is_not_a_complete_drop_even_with_good_extent_score():
    result = finish([candidate([20., 60.], obj=.05), candidate([90., 130.], phase=.05)])
    assert result['intervals'] == result['detected_intervals'] == []
    assert result['frame_status'] == 'model_review_unresolved'
    assert result['candidate_reviews'][0]['selection_status'] == 'complete_object_not_confirmed'


def test_masked_complete_object_remains_excluded_and_is_not_called_occlusion():
    result = finish([candidate([20., 60.])], [[35., 40.]])
    assert result['detected_intervals'] == [] and len(result['excluded']) == 1
    assert observation_summary(result)['objects'][0]['extent_status'] != 'occluded'


def test_usable_endpoint_candidate_wins_over_overlapping_size_pending_proposal():
    result = finish([candidate([20., 65.], obj=1., extent=.1), candidate([21., 61.], obj=.95)])
    assert result['intervals'] == result['detected_intervals'] == [[21., 61.]]
    assert result['size_pending_intervals'] == []


@pytest.mark.parametrize('field', ['phase_score', 'object_score', 'extent_score'])
@pytest.mark.parametrize('bad', [None, True, float('nan'), 1.1])
def test_three_head_opinions_are_complete_finite_probabilities(field, bad):
    row = candidate([20., 60.]);row[field] = bad
    with pytest.raises(ValueError, match='phase/object/extent'):
        finish([row])


def test_new_task_requires_explicit_safe_policy_and_legacy_task_cannot_opt_in():
    new = SimpleNamespace(review_task='phase_object_and_extent')
    assert validate_object_policy(new, policy())
    for config in [{}, dict(policy(), object_complete_min=.1), dict(policy(), size_extent_min=True)]:
        with pytest.raises(ValueError):validate_object_policy(new, config)
    with pytest.raises(ValueError):validate_object_policy(SimpleNamespace(review_task='phase_and_extent'), policy())


def test_phase_only_legacy_consumer_cannot_silently_discard_object_completeness():
    from backend.vision.model_review import ReviewedEndpointModel
    classifier=SimpleNamespace(review_task='phase_object_and_extent')
    with pytest.raises(ValueError,match='explicit YOLO object/size'):
        ReviewedEndpointModel(SimpleNamespace(metadata={}),SimpleNamespace(),classifier)


def test_actual_three_head_inference_keeps_outputs_separate_in_serial_and_batch(tmp_path):
    path=tmp_path/'head.npz'
    metadata=dict(backbone_sha256='bound', production_authorized=False,
                  feature_layout='candidate_context_v1', review_task='phase_object_and_extent')
    np.savez(path,coef=np.zeros((3,4)),intercept=[3.,2.,-3.],classes=[0,1],metadata=json.dumps(metadata))
    encoder=SimpleNamespace(encode_many=lambda crops, **kwargs: np.ones((len(crops),2)))
    classifier=DinoCandidateClassifier(path,encoder,'bound')
    gray=np.zeros((32,200),np.uint8)
    one=classifier.review_candidates(gray,[[20.,60.]])
    opinion=one['reviews'][0]
    assert opinion['phase_score'] > opinion['object_score'] > .8 > opinion['extent_score']
    assert classifier.review_frames([(gray,[[20.,60.]])])[0] == one
    np.savez(path,coef=np.zeros((2,4)),intercept=[0.,0.],classes=[0,1],metadata=json.dumps(metadata))
    with pytest.raises(ValueError,match='binding differ'):DinoCandidateClassifier(path,encoder,'bound')


def test_private_calibration_preserves_pending_objects_and_their_neighbor_boundaries():
    from backend.vision.calibrated_recognition import CalibratedRecognition
    metadata=dict(context_id='chip',training_source_sha256=[])
    def predict(gray, pairs, **kwargs):
        return dict(intervals=[[p[0]+8,p[1]+8] for p in pairs],
                    reviews=[dict(interval=[p[0]+8,p[1]+8]) for p in pairs])
    base=SimpleNamespace(metadata={})
    wrapped=CalibratedRecognition(base,SimpleNamespace(metadata=metadata,predict=predict),context_id='chip')
    raw=finish([candidate([20.,60.]),candidate([62.,102.],extent=.1)])
    result=wrapped._apply(np.zeros((32,300),np.uint8),raw,[])
    assert result['intervals'][0][1] < result['detected_intervals'][1][0]
    assert result['size_pending_intervals'] == [[62.,102.]]
    assert result['detected_intervals'][0] == result['intervals'][0]
    assert len(observation_summary(result)['objects']) == 2
