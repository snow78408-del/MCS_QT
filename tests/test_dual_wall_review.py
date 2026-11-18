from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from tools.build_dual_wall_review import build
from tools.review_survey_geometry import digest, write


def test_two_walls_are_preserved_across_automatic_switch_and_json_roundtrip():
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node runtime required for the annotation state machine')
    module = Path(__file__).resolve().parents[1]/'tools/assets/dual_wall_state.js'
    script = r'''
const assert=require('node:assert/strict'),wall=require(process.argv[1]);
const blank={id:'W001',upper_wall_points:null,lower_wall_points:null,upper_wall_visibility:null,lower_wall_visibility:null,review_complete:false,objects:[]};
const s=wall.start(blank);
wall.point(s,[60,180],720,540);wall.point(s,[660,210],720,540);
assert.equal(s.side,'lower');
const upper=JSON.stringify(s.row.upper_wall_points);
wall.point(s,[60,290],720,540);wall.point(s,[660,320],720,540);
assert.equal(JSON.stringify(s.row.upper_wall_points),upper);
assert.deepEqual(s.row.lower_wall_points,[[60,290],[660,320]]);
assert.equal(wall.validateRow(s.row,720,540,true),true);
const saved=JSON.parse(JSON.stringify(s.row));
const restored=wall.start(saved);
assert.deepEqual(restored.row.upper_wall_points,s.row.upper_wall_points);
assert.deepEqual(restored.row.lower_wall_points,s.row.lower_wall_points);
wall.select(restored,'lower');wall.point(restored,[70,295],720,540);wall.point(restored,[650,315],720,540);
assert.equal(JSON.stringify(restored.row.upper_wall_points),upper);
wall.visibility(restored,'lower','uncertain');
assert.equal(JSON.stringify(restored.row.upper_wall_points),upper);
assert.equal(wall.validateRow(restored.row,720,540,true),true);
assert.deepEqual(blank.upper_wall_points,null);
const bad=JSON.parse(JSON.stringify(saved));bad.lower_wall_points=[[60,170],[660,200]];
assert.throws(()=>wall.validateRow(bad,720,540,true),/相交|颠倒/);
const pending=wall.start(blank);wall.point(pending,[50,100],720,540);
assert.throws(()=>wall.point(pending,[60,105],720,540),/30/);
assert.deepEqual(pending.row.upper_wall_points,null);
console.log('two-wall state, persistence, independent editing, and invalid geometry passed');
'''
    result = subprocess.run([node, '-e', script, str(module)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_builder_checks_source_and_binds_old_package_without_prefilling(tmp_path):
    import cv2
    import numpy as np
    prior = tmp_path/'prior'
    prior.mkdir()
    raw = tmp_path/'raw.png'
    cv2.imwrite(str(raw), np.full((540, 720), 80, np.uint8))
    write(prior/'key_keep_closed.json', [dict(id='W001', source=dict(image=str(raw), image_sha256=digest(raw),
        walls=[dict(y1=.3, y2=.35), dict(y1=.4, y2=.45)]))])
    write(prior/'blank_answers.json', dict(package_id='old-package', images=[dict(id='W001')]))
    path = build(prior, tmp_path/'out')
    html = path.read_text(encoding='utf-8')
    assert 'old-package' in html and '双内壁标注' in html
    assert '__SPEC__' not in html and '__STATE_JS__' not in html
    assert '"upper_wall_points": null' in html and '"lower_wall_points": null' in html
    raw.write_bytes(b'changed')
    with pytest.raises(ValueError, match='Source image changed'):
        build(prior, tmp_path/'out2')
    assert not (tmp_path/'out2').exists()
