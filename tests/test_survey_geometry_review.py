from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.vision.capsule_2d import extended_channel_view
from tools.review_survey_geometry import build, digest, read, write
from tools.strip_endpoint_review import SCHEMA


def package(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path/'review'
    (root/'strips').mkdir(parents=True)
    raw_path = tmp_path/'source.png'
    cv2.imwrite(str(raw_path), np.full((100, 200), 80, np.uint8))
    walls = [dict(x1=.1, y1=.3, x2=.9, y2=.3), dict(x1=.1, y1=.7, x2=.9, y2=.7)]
    strip, _, transform = extended_channel_view(cv2.imread(str(raw_path), 0), walls)
    rows, key = [], []
    for name in ['D001', 'D002']:
        strip_path = root/'strips'/f'{name}.png'
        cv2.imwrite(str(strip_path), strip)
        rows.append(dict(id=name, width=strip.shape[1], height=strip.shape[0],
                         objects=[], review_complete=False, frame_status='pending'))
        key.append(dict(id=name, source=dict(image=str(raw_path), image_sha256=digest(raw_path),
            session=str(tmp_path/'session'), phase='Q1_30', q1=30., q2=20., time_s=175.,
            walls=walls, source_to_strip_transform=transform.tolist(), strip_sha256=digest(strip_path))))
    write(root/'key_keep_closed.json', key)
    key_hash = digest(root/'key_keep_closed.json')
    public = dict(schema=SCHEMA, package_id=hashlib.sha256((SCHEMA+key_hash).encode()).hexdigest(),
                  coordinate_system='registered_axial_strip_px', reviewer=None,
                  human_review_complete=False, images=rows)
    write(root/'blank_answers.json', public)
    write(root/'provenance.json', dict(key_sha256=key_hash))
    answer = json.loads(json.dumps(public))
    answer.update(reviewer='test', human_review_complete=True)
    for row in answer['images']:
        row.update(review_complete=True, frame_status='annotated',
                   objects=[dict(kind='complete', interval=[30., 80.])])
    answers = tmp_path/'answers.json'
    write(answers, answer)
    return root, answers


def test_export_preserves_human_answers_and_unique_source_count(tmp_path):
    root, answers = package(tmp_path)
    before = digest(answers)
    out = tmp_path/'out'
    result = build(root, answers, out, flow_sign=-1, inset_px=3.)
    assert result['original_images'] == 1
    assert result['annotated_presentations'] == 2
    assert not result['training_eligible']
    assert result['physical_walls_status'] == 'operator_disputed'
    assert digest(out/'human_answers_original.json') == before == digest(answers)
    records = read(out/'reprojected_annotations.json')
    assert records[0]['original_annotation'] == read(answers)['images'][0]
    assert records[0]['objects'][0]['transported']['leading_endpoint_at_midline_px'] < records[0]['objects'][0]['transported']['trailing_endpoint_at_midline_px']
    assert (out/'human_endpoints_interior_175s.png').is_file()


def test_source_tampering_rejects_export_before_output_created(tmp_path):
    root, answers = package(tmp_path)
    cv2.imwrite(str(tmp_path/'source.png'), np.zeros((100, 200), np.uint8))
    out = tmp_path/'out'
    with pytest.raises(ValueError, match='source identity'):
        build(root, answers, out, flow_sign=-1, inset_px=3.)
    assert not out.exists()
