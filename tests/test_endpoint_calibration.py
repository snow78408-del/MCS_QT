from __future__ import annotations

import numpy as np
import pytest

from backend.vision.endpoint_calibration import EndpointCalibration, fit_endpoint_calibration


def cases():
    rows = []
    for i in range(3):
        gray = np.zeros((32, 180), np.uint8)
        gray[5:27, 30:81] = 180
        gray[5:27, 100:151] = 180
        rows.append(dict(gray=gray, source_sha256=f'{i:064x}',
                         predictions=[[32., 79.], [102., 149.]], references=[[30., 81.], [100., 151.]]))
    return rows


def test_private_correction_uses_source_folds_and_restores_full_extent(tmp_path):
    rows = cases()
    model = fit_endpoint_calibration(rows, context_id='chip-optics-1')
    assert model.metadata['validation_scope'] == 'leave-one-original-out'
    assert len(model.metadata['training_source_sha256']) == 3
    assert model.metadata['validation_applies_runtime_bounds']
    assert model.metadata['validation_log_length_error_rms'] < 1e-5
    result = model.predict(rows[0]['gray'], rows[0]['predictions'], context_id='chip-optics-1')
    np.testing.assert_allclose(result['intervals'], rows[0]['references'], atol=1e-5)
    assert result['control_authorized'] is False
    path = tmp_path/'model.npz'
    model.save(path)
    loaded = EndpointCalibration.load(path)
    assert loaded.metadata == model.metadata
    np.testing.assert_allclose(loaded.coef, model.coef)
    with pytest.raises(ValueError, match='different imaging context'):
        loaded.predict(rows[0]['gray'], rows[0]['predictions'], context_id='chip-optics-2')


def test_invalid_or_crossing_correction_preserves_candidate_count_and_originals():
    model = fit_endpoint_calibration(cases()[:1], context_id='chip')
    assert model.metadata['validation_length_error_p90'] is None
    assert model.metadata['selected']['kind'] == 'identity'
    # Deliberately force large outward proposals. They must not be clipped
    # into artificial complete objects or merged with adjacent candidates.
    model = EndpointCalibration(np.zeros((157, 2)), np.array([-.3, .3]), model.metadata)
    image = cases()[0]['gray']
    pairs = [[1., 40.], [42., 80.], [120., 178.]]
    result = model.predict(image, pairs, context_id='chip')
    assert result['intervals'] == pairs
    assert all(r['bounded_fallback'] for r in result['reviews'])
    assert model.predict(image, [], context_id='chip')['intervals'] == []


def test_invalid_training_sources_pairs_and_payload_are_rejected():
    rows = cases()
    with pytest.raises(ValueError, match='only once'):
        fit_endpoint_calibration([rows[0], rows[0]], context_id='chip')
    with pytest.raises(ValueError, match='one-to-one'):
        fit_endpoint_calibration([dict(rows[0], references=[])], context_id='chip')
    with pytest.raises(ValueError, match='complete visible'):
        fit_endpoint_calibration([dict(rows[0], references=[[0., 81.], [100., 151.]])], context_id='chip')
    with pytest.raises(ValueError, match='source/context'):
        fit_endpoint_calibration([dict(rows[0], source_sha256='invalid')], context_id='chip')
    model = fit_endpoint_calibration(rows[:1], context_id='chip')
    with pytest.raises(ValueError, match='source/context'):
        EndpointCalibration(np.full((157, 2), np.nan), model.intercept, model.metadata)


def test_calibration_model_is_bound_to_local_geometry_scale():
    row = cases()[0]
    model = fit_endpoint_calibration(cases(), context_id='chip')
    from cv2 import resize, INTER_NEAREST
    large = resize(row['gray'], (359, 63), interpolation=INTER_NEAREST)
    pairs = (np.asarray(row['predictions'])*2).tolist()
    result = model.predict(large, pairs, context_id='chip')
    np.testing.assert_allclose(result['intervals'], np.asarray(row['references'])*2, atol=1e-5)


def test_recognition_adapter_preserves_model_reviews_and_masked_boundaries():
    from types import SimpleNamespace
    from backend.vision.calibrated_recognition import CalibratedRecognition
    row=cases()[0]
    calibration=fit_endpoint_calibration(cases(),context_id='chip')
    original=dict(intervals=row['predictions'],model_calls=dict(yolo=1,dino_crops=4),
                  candidate_reviews=[dict(interval=[32.,79.],extent_score=.9)],models_executed=['yolo','dino'])
    base=SimpleNamespace(metadata=dict(flow_direction='right_to_left'),predict=lambda *_a,**_k:original)
    observer=CalibratedRecognition(base,calibration,context_id='chip')
    result=observer.new_session().predict(row['gray'],ignored_ranges=[[80.,85.]])
    assert result['intervals'][0]==row['predictions'][0]
    np.testing.assert_allclose(result['intervals'][1],row['references'][1],atol=1e-5)
    assert result['endpoint_calibration_reviews'][0]['fallback_reason']=='calibration_intersects_ignored_range'
    assert result['model_calls']==dict(yolo=1,dino_crops=4,private_endpoint_calibration=1)
    assert original['intervals']==row['predictions']
    assert result['candidate_reviews']==original['candidate_reviews']
    assert not result['control_authorized']
    with pytest.raises(ValueError,match='context differs'):
        CalibratedRecognition(base,calibration,context_id='other')


def test_mask_fallback_propagates_to_neighbor_without_merging_candidates():
    from types import SimpleNamespace
    from backend.vision.calibrated_recognition import CalibratedRecognition
    prior=fit_endpoint_calibration(cases(),context_id='chip')
    calibration=EndpointCalibration(np.zeros((157,2)),np.array([-.2,-.2]),prior.metadata)
    pairs=[[30.,60.],[65.,100.]]
    base=SimpleNamespace(metadata={},predict=lambda *_a,**_k:dict(intervals=pairs))
    observer=CalibratedRecognition(base,calibration,context_id='chip')
    result=observer.predict(cases()[0]['gray'],ignored_ranges=[[23.,26.]])
    assert result['intervals']==pairs
    assert result['endpoint_calibration_reviews'][1]['fallback_reason']=='neighbor_fallback'


def test_bias_fit_gives_each_original_equal_weight():
    from backend.vision.endpoint_calibration import _fit
    groups=np.array(['crowded']*20+['b','c'])
    y=np.array([[.2,-.2]]*20+[[.03,-.03],[.01,-.01]])
    _,intercept=_fit(np.zeros((22,157)),y,groups,'bias',0.)
    np.testing.assert_allclose(intercept,[.03,-.03])


def test_validation_residuals_reproduce_bounded_runtime_results():
    rows=cases()
    # This would improve length if endpoints were allowed to cross the border.
    for row in rows:
        row.update(predictions=[[1.,45.],[55.,99.]], references=[[.1,48.],[52.,101.]])
    model=fit_endpoint_calibration(rows,context_id='chip')
    from backend.vision.endpoint_calibration import _fit,_features
    for config in model.metadata['validations']:
        if config['kind']=='identity':
            coef,intercept=np.zeros((157,2)),np.zeros(2)
        else:
            training=rows[1:]
            x=np.concatenate([_features(r['gray'],r['predictions']) for r in training])
            y=np.concatenate([(np.array(r['references'])-r['predictions'])/31. for r in training])
            groups=np.repeat([r['source_sha256'] for r in training],2)
            coef,intercept=_fit(x,y,groups,config['kind'],config['ridge'])
        actual=EndpointCalibration(coef,intercept,model.metadata).predict(
            rows[0]['gray'],rows[0]['predictions'],context_id='chip')
        residual=np.log(np.diff(actual['intervals'],axis=1).ravel()/np.diff(rows[0]['references'],axis=1).ravel())
        np.testing.assert_allclose(config['folds'][0]['log_length_residuals'],residual)
