from __future__ import annotations

import copy

import pytest

from tools.apply_survey_wall_answers import validated_walls


def reference():
    row = dict(id='W001', width=720, height=540, image_sha256='hash',
        upper_wall_points=[[50., 240.], [650., 290.]], lower_wall_points=[[50., 275.], [650., 325.]],
        upper_wall_visibility='visible', lower_wall_visibility='visible',
        review_complete=True, objects=[], note='')
    answer = dict(schema='blind-boundary-review-v1', package_id='pkg', tool='dual-wall-review-v1',
        coordinate_system='original_sensor_px', reviewer='test', human_review_complete=True, images=[row])
    public = copy.deepcopy(answer)
    key = [dict(id='W001', source=dict(session='session', image_sha256='hash',
        walls=[dict(x1=100/720, x2=620/720), dict(x1=100/720, x2=620/720)]))]
    return answer, public, key


def test_wall_only_answers_accept_empty_objects_and_clip_to_original_straight_segment():
    answer, public, key = reference()
    original = copy.deepcopy(answer)
    result = validated_walls(answer, public, key)['session']
    assert result['walls'][0]['x1'] == pytest.approx(100/720)
    assert result['walls'][0]['x2'] == pytest.approx(620/720)
    assert result['wall_source'] == 'operator_annotation'
    assert answer == original


@pytest.mark.parametrize('change', ['source', 'package', 'crossing', 'boolean', 'incomplete', 'invisible'])
def test_inconsistent_or_unusable_wall_answers_are_rejected(change):
    answer, public, key = reference()
    row = answer['images'][0]
    if change == 'source':
        row['image_sha256'] = 'other'
    elif change == 'package':
        answer['package_id'] = 'other'
    elif change == 'crossing':
        row['lower_wall_points'] = [[50., 230.], [650., 280.]]
    elif change == 'boolean':
        row['upper_wall_points'][0][0] = True
    elif change == 'incomplete':
        row['review_complete'] = False
    else:
        row['lower_wall_visibility'] = 'invisible'
    with pytest.raises(ValueError):
        validated_walls(answer, public, key)
