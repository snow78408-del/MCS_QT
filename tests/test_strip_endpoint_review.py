from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from tools.analyze_q2_v2 import read_json, write_json, sha256
from tools.strip_endpoint_review import build, validate, score, SCHEMA


def public() -> dict:
    return dict(schema=SCHEMA, package_id='test', coordinate_system='registered_axial_strip_px',
                reviewer=None, human_review_complete=False,
                images=[dict(id='D001', width=100, height=30, objects=[],
                             frame_status='pending', review_complete=False, note='')])


def test_pending_and_uncertain_need_no_wall_fields():
    p = public()
    assert validate(p, p)['status'] == 'human_review_pending'
    a = deepcopy(p)
    a['reviewer'] = 'test'
    a['images'][0].update(frame_status='uncertain', review_complete=True)
    r = validate(a, p)
    assert r['status'] == 'ready_to_score' and not r['measurement_accepted']


@pytest.mark.parametrize('interval', [[-1, 20], [10, 100], [20, 10], [10, 10], [True, 20], [10, float('nan')]])
def test_invalid_coordinates_cannot_enter_score(interval):
    p = public()
    a = deepcopy(p)
    a['images'][0]['objects'] = [dict(kind='complete', interval=interval)]
    with pytest.raises(ValueError):
        validate(a, p)


def test_wall_schema_and_inconsistent_completion_are_rejected():
    p = public()
    a = deepcopy(p)
    a['schema'] = 'blind-boundary-review-v1'
    with pytest.raises(ValueError, match='schema'):
        validate(a, p)
    a = deepcopy(p)
    a['images'][0].update(frame_status='annotated', review_complete=True)
    with pytest.raises(ValueError, match='no objects'):
        validate(a, p)


def test_package_preserves_walls_and_anonymous_strips_and_scores(tmp_path):
    cases = []
    for block in range(4):
        for stage, second in ((1, 275), (2, 175), (2, 245)):
            image = tmp_path/f'original_{len(cases)}.npy'
            pixels = np.full((540, 720), 80+len(cases), np.uint8)
            np.save(image, pixels)
            cases.append(dict(id=f'SECRET_{len(cases)}', domain='today', block=str(block),
                              stage=stage, time_s=second, image=str(image), image_sha256=sha256(image),
                              geometry_usable=True, intensity_scale=2.,
                              walls=[dict(x1=100/720, x2=600/720, y1=y/540, y2=y/540) for y in (200, 240)]))
    suite = tmp_path/'suite.json'
    write_json(suite, dict(cases=cases))
    old = tmp_path/'wall_answers.json'
    old.write_text('{"original":true}', encoding='utf-8')
    output = tmp_path/'package'
    build(suite, output, old)
    assert (output/'prior_wall_annotations_original.json').read_bytes() == old.read_bytes()
    page = (output/'review.html').read_text(encoding='utf-8')
    assert 'SECRET_' not in page and 'algorithm_intervals' not in page
    assert '__PUBLIC_JSON__' not in page and '__IMAGE_JSON__' not in page
    p = read_json(output/'blank_answers.json')
    assert len(p['images']) == 24
    assert all(not r['review_complete'] and not r['objects'] for r in p['images'])
    assert not read_json(output/'provenance.json')['human_wall_answers_used_for_geometry']
    answers = deepcopy(p)
    answers['reviewer'] = 'test'
    for r in answers['images']:
        r.update(review_complete=True, frame_status='annotated', objects=[dict(kind='complete', interval=[40., 80.])])
    answer_path = tmp_path/'answer.json'
    write_json(answer_path, answers)
    result = score(answer_path, output, tmp_path/'result.json')
    assert result['repeatability']['endpoint']['absolute_p90_px'] == 0
    assert result['algorithm_minus_human']['endpoint']['count'] == 0
    assert not result['measurement_accepted']
    with pytest.raises(ValueError, match='overwrite'):
        build(suite, output)
    key = read_json(output/'key_keep_closed.json')
    key[0]['source']['algorithm_intervals'] = [[40, 80]]
    write_json(output/'key_keep_closed.json', key)
    with pytest.raises(ValueError, match='key changed'):
        score(answer_path, output, tmp_path/'tampered.json')


def test_pending_score_does_not_open_key(tmp_path):
    p = public()
    write_json(tmp_path/'blank_answers.json', p)
    write_json(tmp_path/'answer.json', p)
    assert score(tmp_path/'answer.json', tmp_path, tmp_path/'result.json')['status'] == 'human_review_pending'
