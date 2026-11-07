from __future__ import annotations

from argparse import Namespace
import json

import pytest

from tools.endpoint_precision_review import endpoint_errors, score, sha, write


def test_endpoint_error_does_not_hide_equal_length_translation():
    assert endpoint_errors([(12, 32)], [(10, 30)]) == [2., 2.]
    assert endpoint_errors([], [(10, 30)]) == []


def test_scoring_frozen_answers_never_trains_and_rejects_mutation(tmp_path):
    package = tmp_path / 'package'
    package.mkdir()
    raw = tmp_path / 'raw.png'
    raw.write_bytes(b'original evidence')
    source = dict(image=str(raw), image_sha256=sha(raw), baseline=[[10, 30]], shadow=[[11, 31]])
    public = dict(schema='strip-endpoint-review-v1', package_id='test', coordinate_system='registered_axial_strip_px',
        images=[dict(id='N001', width=100, height=30, objects=[], frame_status='pending', review_complete=False, note='')])
    write(package / 'blank_answers.json', public)
    write(package / 'key_keep_closed.json', [dict(id='N001', source=source)])
    write(package / 'freeze.json', dict(frozen_sha256={str(package/'key_keep_closed.json'):sha(package/'key_keep_closed.json')}))
    answer = dict(public, reviewer='test reviewer', human_review_complete=True,
        images=[dict(id='N001',width=100,height=30,objects=[dict(kind='complete',interval=[10,30])],
                     frame_status='annotated',review_complete=True,note='')])
    write(tmp_path/'answers.json',answer)
    args = Namespace(package=package, answers=tmp_path/'answers.json', output=tmp_path/'scored')
    score(args)
    result=json.loads((args.output/'results.json').read_text(encoding='utf-8'))
    assert result['summary'][0]['length_mae_px']==0
    assert result['summary'][1]['endpoint_mae_px']==1
    assert not result['control_authorized']
    (package/'key_keep_closed.json').write_text('[]',encoding='utf-8')
    args.output=tmp_path/'should_not_exist'
    with pytest.raises(ValueError,match='Frozen'):score(args)
    assert not args.output.exists()
