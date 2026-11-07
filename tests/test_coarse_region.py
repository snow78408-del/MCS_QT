from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np

from tools.research_common import sha256, write_json
from tools.research_coarse_region import run


def test_coarse_search_preserves_pixels_and_cannot_authorize_training(tmp_path, monkeypatch):
    image = np.arange(10000, dtype=np.uint8).reshape(100, 100)
    source = tmp_path/'source.png'
    mask = tmp_path/'region.png'
    cv2.imwrite(str(source), image)
    region = np.zeros_like(image)
    cv2.fillPoly(region, [np.array([[40,40],[60,40],[50,60]])], 255)
    cv2.imwrite(str(mask), region)
    annotation = tmp_path/'annotations.json'
    write_json(annotation, dict(schema='reviewed-annotations-v2', objects=[dict(
        id='one', annotation_use='search_region_only', region_mask=mask.name,
        region_mask_sha256=sha256(mask), source=dict(image=str(source),sha256=sha256(source)))]))
    observed = []
    def detector(frames, config):
        observed.append(frames[0].copy())
        return SimpleNamespace(status='fallback', confidence=0., reason='test', wall_lines=[], line_overlay=None)
    monkeypatch.setattr('tools.research_coarse_region.detect_channel_region', detector)
    report = run(annotation, tmp_path/'output')
    np.testing.assert_array_equal(observed[0], image)
    np.testing.assert_array_equal(observed[1], image[24:77,24:77])
    assert not report['pixel_supervision_allowed']
    assert not report['control_authorized']
    assert report['single_frame_only']
