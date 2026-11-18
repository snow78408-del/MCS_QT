from __future__ import annotations

import hashlib
import json

import cv2
import numpy as np
import pytest

from tools.audit_reviewed_recognition import compare
from tools.report_optical_envelope import audit_envelopes, conditional_um
from tools.fit_endpoint_residual import samples


def test_report_preserves_a_matched_size_overshoot_into_uncertain_scope(tmp_path):
    image = tmp_path/'source.png'
    cv2.imwrite(str(image), np.random.default_rng(4).integers(0, 200, (80, 300), dtype=np.uint8))
    record = dict(source=str(image), source_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                  walls=[dict(x1=0., x2=.99, y1=y, y2=y) for y in (.25, .75)],
                  references=[[20., 80.]], scoring_excluded_ranges=[[85., 200.]], q1=50., target_s=11.)
    manifest, results = tmp_path/'references.json', tmp_path/'results.json'
    manifest.write_text(json.dumps([record]), encoding='utf-8')
    metrics = compare([[20., 90.]], record['references'], 297, record['scoring_excluded_ranges'])
    results.write_text(json.dumps(dict(records=[dict(metrics, source=str(image),
                       prediction=dict(intervals=[[20., 90.]]))])), encoding='utf-8')
    with pytest.raises(ValueError, match='Q2'):
        audit_envelopes(manifest, results, chip_group='chip')
    report = audit_envelopes(manifest, results, chip_group='chip', fixed_q2=20.)
    assert report['prediction']['drops'] == report['reference']['drops'] == 1
    assert report['prediction']['observed_extrema_ratio'][0] > report['reference']['observed_extrema_ratio'][0]
    assert conditional_um(report['reference'], 50.)['physical_scale_validated'] is False


def test_local_endpoint_targets_are_sensor_offsets_not_fitted_constant_size():
    image = np.random.default_rng(5).integers(0, 200, (30, 200), dtype=np.uint8)
    features, target = samples(image, [[40., 110.]], 0)
    assert features.shape == (13, 204)
    assert target[0] == pytest.approx(2/3)
    assert target[-1] == pytest.approx(-2/3)
    assert target[6] == pytest.approx(0.)
    with pytest.raises(ValueError, match='complete'):
        samples(image, [[0., 110.]], 0)
