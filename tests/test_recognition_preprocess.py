from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np
import pytest

from backend.vision.recognition_preprocess import PreprocessedRecognition, model_view, training_case


class Base:
    metadata = {'flow_direction': 'right_to_left'}
    measurement_coordinates = 'source_channel_metric'

    def __init__(self):
        self.generation = 0
        self.committed = None

    def prepare(self, image, *, ignored_ranges):
        width = image.shape[1]-1
        return dict(candidates=[dict(interval=[.2*width, .6*width])], ignored_ranges=ignored_ranges,
                    generation=self.generation, sha=hashlib.sha256(image.tobytes()).hexdigest())

    def review(self, image, prepared):
        assert hashlib.sha256(image.tobytes()).hexdigest() == prepared['sha']
        pair = prepared['candidates'][0]['interval']
        return dict(intervals=[pair], candidate_reviews=[dict(interval=pair)],
                    feedback_trace=[dict(selected_intervals=[pair])], selected_parameters=[dict(interval=pair)],
                    raw_phase_evidence=prepared['raw_phase_evidence'])

    def commit_feedback(self, prepared, result):
        self.committed = result
        return dict(committed=prepared['generation'] == self.generation)

    def feedback_context_current(self, prepared):
        return prepared['generation'] == self.generation

    def reset_feedback(self, *, keep_parameters):
        self.generation += 1

    def new_session(self):
        return Base()


def test_normalized_review_returns_native_endpoints_and_commits_model_coordinates():
    base = Base()
    model = PreprocessedRecognition(base, dict(channel_span_px=31, row_center=True))
    gray = np.random.default_rng(3).integers(10, 150, (21,100), dtype=np.uint8)
    prepared = model.prepare(gray, ignored_ranges=[[70.,80.]])
    sx = prepared['matrix'][0,0]
    assert prepared['model_image'].shape[0] == 32
    np.testing.assert_allclose(prepared['base_prepared']['ignored_ranges'], [[70*sx,80*sx]])
    result = model.review(gray, prepared)
    np.testing.assert_allclose(result['intervals'], [[19.8,59.4]])
    np.testing.assert_allclose(result['candidate_reviews'][0]['interval'], [19.8,59.4])
    assert model.commit_feedback(prepared, result)['committed']
    np.testing.assert_allclose(base.committed['intervals'], [[19.8*sx,59.4*sx]])
    json.dumps(result)
    with pytest.raises(ValueError, match='exact native'):
        model.review(gray+1, prepared)
    model.reset_feedback(keep_parameters=True)
    assert not model.feedback_context_current(prepared)


def test_normalization_sessions_are_isolated_and_settings_immutable():
    parent = PreprocessedRecognition(Base(), dict(channel_span_px=31))
    first, second = parent.new_session(), parent.new_session()
    first.reset_feedback(keep_parameters=False)
    assert first.base.generation == 1 and second.base.generation == 0
    with pytest.raises(TypeError):
        first.settings['channel_span_px'] = 25


def test_transverse_optical_orientation_preserves_axial_coordinates_and_source_guards():
    gray=np.arange(32*100,dtype=np.float32).reshape(32,100)
    flipped,matrix=model_view(gray,dict(flip_transverse=True))
    np.testing.assert_array_equal(flipped,gray[::-1])
    np.testing.assert_allclose(matrix,[[1.,0.,0.],[0.,-1.,31.],[0.,0.,1.]])
    inner=PreprocessedRecognition(Base(),dict(channel_span_px=31,row_center=True))
    outer=PreprocessedRecognition(inner,dict(flip_transverse=True))
    result=outer.predict(gray)
    np.testing.assert_allclose(result['intervals'],[[19.8,59.4]])
    assert len(result['input_preprocessing_chain'])==2
    assert result['feedback_parameter_update']['committed']


def test_training_reference_transform_is_not_applied_twice(tmp_path):
    source = tmp_path/'frame.png'
    cv2.imwrite(str(source), np.random.default_rng(4).integers(0, 200, (50,200), dtype=np.uint8))
    row = dict(source=str(source), walls=[dict(x1=.05,x2=.95,y1=y,y2=y) for y in (.2,.6)],
               references=[[30.,80.]], ignored_ranges=[[100.,120.]],
               input_preprocessing=dict(channel_span_px=31, row_center=True), endpoint_uncertainty_px=6.)
    first = training_case(row)
    effective = {k:v for k,v in first.items() if k != 'view'}
    second = training_case(effective)
    np.testing.assert_array_equal(first['view'], second['view'])
    np.testing.assert_allclose(first['references'],second['references'])
    assert first['native_ranges']['references'] == row['references']
    assert first['references'][0][1] != 80.
    assert first['endpoint_uncertainty_px'] == pytest.approx(6.*first['native_to_model'][0][0])
    assert second['endpoint_uncertainty_px'] == first['endpoint_uncertainty_px']
    assert second['native_endpoint_uncertainty_px'] == 6.


@pytest.mark.parametrize('settings',[{'channel_span_px':True},{'channel_span_px':500},{'row_center':1},{'unknown':1}])
def test_model_input_budgets_are_bounded(settings):
    with pytest.raises(ValueError):
        model_view(np.zeros((30,200),np.uint8), settings)
