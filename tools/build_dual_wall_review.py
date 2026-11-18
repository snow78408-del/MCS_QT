"""Build a standalone two-wall annotation page from a disputed review package."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.review_survey_geometry import digest, display_gray, read, write


def encoded(raw: np.ndarray) -> str:
    ok, png = cv2.imencode('.png', raw)
    if not ok:
        raise ValueError('PNG encoding failed')
    return 'data:image/png;base64,'+base64.b64encode(png).decode('ascii')


def build(prior: Path, output: Path) -> Path:
    if output.exists():
        raise ValueError('Refusing overwrite')
    key, old = read(prior/'key_keep_closed.json'), read(prior/'blank_answers.json')
    if [entry['id'] for entry in key] != [row['id'] for row in old['images']]:
        raise ValueError('Image correspondence changed')
    pictures, rows = {}, []
    for entry in key:
        source, name = entry['source'], entry['id']
        path = Path(source['image'])
        if digest(path) != source['image_sha256']:
            raise ValueError('Source image changed')
        raw = cv2.imread(str(path), 0)
        if raw is None:
            raise ValueError('Unreadable source image')
        h, w = raw.shape
        ys = [wall[k]*h for wall in source['walls'] for k in ('y1', 'y2')]
        y0, y1 = max(0, int(min(ys))-45), min(h, int(max(ys))+45)
        rows.append(dict(id=name, width=w, height=h, image_sha256=source['image_sha256'],
            crop=[0, y0, w, y1-y0], upper_wall_points=None, lower_wall_points=None,
            upper_wall_visibility=None, lower_wall_visibility=None, objects=[],
            review_complete=False, note=''))
        pictures[name] = dict(raw=encoded(raw), soft=encoded(display_gray(raw)))
    package_id = hashlib.sha256(('dual-wall-v1:'+digest(prior/'key_keep_closed.json')).encode()).hexdigest()
    spec = dict(schema='blind-boundary-review-v1', tool='dual-wall-review-v1',
        package_id=package_id, legacy_package_ids=[old['package_id']], coordinate_system='original_sensor_px',
        reviewer=None, human_review_complete=False, images=rows, flow_direction='right_to_left')
    practice = np.full((540, 720), 160, np.uint8)
    cv2.line(practice, (60, 180), (660, 210), 50, 4)
    cv2.line(practice, (60, 290), (660, 320), 50, 4)
    output.mkdir(parents=True)
    shutil.copyfile(prior/'key_keep_closed.json', output/'key_keep_closed.json')
    write(output/'blank_answers.json', spec)
    assets = Path(__file__).with_name('assets')
    html = (assets/'dual_wall_review.html').read_text(encoding='utf-8')
    html = html.replace('__STATE_JS__', (assets/'dual_wall_state.js').read_text(encoding='utf-8'))
    html = html.replace('__SPEC__', json.dumps(spec, ensure_ascii=False)).replace('__PICTURES__', json.dumps(pictures)).replace('__PRACTICE__', json.dumps(encoded(practice)))
    path = output/'review.html'
    path.write_text(html, encoding='utf-8')
    write(output/'provenance.json', dict(source_package_id=old['package_id'], source_key_sha256=digest(prior/'key_keep_closed.json'),
        generator_sha256=digest(Path(__file__)), template_sha256=digest(assets/'dual_wall_review.html'),
        state_machine_sha256=digest(assets/'dual_wall_state.js'), source_images_changed=False,
        annotations_prefilled=False, practice_is_excluded_from_answers=True, physical_size_qualified=False))
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(build(args.prior, args.output))
