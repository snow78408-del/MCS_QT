from __future__ import annotations

import json

import numpy as np
import pytest

from tools.endpoint_evidence_audit import project_objects, sampled_effects, score_answers, distribution


def walls() -> list[dict]:
    return [dict(x1=100/720, y1=y/540, x2=600/720, y2=y/540) for y in (200, 240)]


def test_sensor_projection_uses_registered_span_not_sensor_euclidean_distance():
    objects = [dict(kind='complete_droplet', points=[[200, 210], [300, 230]])]
    result, outside = project_objects(objects, walls())
    assert outside == 0
    # A 500-pixel source span is mapped to a 499-index target span.
    assert result[0]['interval'] == pytest.approx([99.8, 199.6], abs=1e-4)
    assert result[0]['interval'][1]-result[0]['interval'][0] != pytest.approx(np.hypot(100, 20))


def test_outside_registered_strip_is_explicit_not_forced_into_match():
    result, outside = project_objects([dict(kind='truncated', points=[[10, 220], [120, 220]])], walls())
    assert not result and outside == 1


def test_sensitive_sign_and_missing_candidates_are_not_hidden():
    cases = [dict(id='pre', domain='today', block='A', stage=1, time_s=275),
             dict(id='post', domain='today', block='A', stage=2, time_s=175)]
    values = {'pre': {'variants': {k: [[10, 30]] for k in ('0.02', '0.03', '0.04')}},
              'post': {'variants': {'0.02': [[10, 31]], '0.03': [[10, 29]], '0.04': [[10, 28]]}}}
    r = sampled_effects(cases, values)[0]
    assert r['same_nonzero_sign'] is False
    assert r['sensitivity_px'] == 2
    values['post']['variants']['0.04'] = []
    r = sampled_effects(cases, values)[0]
    assert r['same_nonzero_sign'] is None
    assert r['effects_px']['0.04'] is None
    assert r['missing_case_ids']['0.04'] == ['post']


def test_pending_review_does_not_require_or_open_key(tmp_path):
    package = tmp_path/'package'
    package.mkdir()
    public = dict(schema='blind-boundary-review-v1', package_id='a', coordinate_system='original_sensor_px',
                  reviewer=None, human_review_complete=False,
                  images=[dict(id='B001', review_complete=False, objects=[])])
    for path in (package/'blank_answers.json', tmp_path/'answers.json'):
        path.write_text(json.dumps(public), encoding='utf-8')
    r = score_answers(tmp_path/'answers.json', package, tmp_path/'result.json')
    assert r['status'] == 'human_review_pending'
    assert not r['measurement_accepted']
    assert distribution([])['absolute_p90_px'] is None


def test_completed_review_scores_axial_algorithm_and_repeat_errors(tmp_path):
    from tools.build_blind_boundary_review import build
    from tools.analyze_q2_v2 import sha256, write_json, read_json
    sources = []
    for i in range(12):
        image = tmp_path/f'{i}.png'
        image.write_bytes(bytes([i]))
        sources.append(dict(image=str(image), sha256=sha256(image), walls=walls(),
                            algorithm_intervals=[[100.8, 201.6]]))
    package = tmp_path/'blind_review'
    build(sources, package)
    write_json(tmp_path/'provenance.json', dict(key_sha256=sha256(package/'key_keep_closed.json')))
    answers = read_json(package/'blank_answers.json')
    answers['reviewer'] = 'test'
    for row in answers['images']:
        row.update(review_complete=True, upper_wall_visibility='uncertain', lower_wall_visibility='uncertain',
                   objects=[dict(kind='complete_droplet', points=[[200, 220], [300, 220]])])
    answer_path = tmp_path/'answers.json'
    write_json(answer_path, answers)
    result = score_answers(answer_path, package, tmp_path/'scored.json')
    assert result['repeat_endpoint']['absolute_p90_px'] == 0
    assert result['algorithm_minus_human_length']['signed_mean_px'] == pytest.approx(1., abs=1e-4)
    assert result['algorithm_minus_human_endpoint']['absolute_p90_px'] == pytest.approx(2., abs=1e-4)
    assert not result['measurement_accepted']
    key = read_json(package/'key_keep_closed.json')
    key[0]['source']['walls'][0]['y1'] += .01
    write_json(package/'key_keep_closed.json', key)
    with pytest.raises(ValueError, match='key changed'):
        score_answers(answer_path, package, tmp_path/'tampered.json')
