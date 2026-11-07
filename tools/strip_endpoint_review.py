"""Endpoint-only review of fixed rectified strips; no wall tools or hardware."""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.rectified_roi import rectify_channel_frame
from tools.analyze_q2_v2 import read_json, write_json, sha256
from tools.build_blind_boundary_review import repeated_order
from tools.endpoint_evidence_audit import distribution
from tools.fixed_measurement_review import load_case, endpoint_changes
from tools.review_fixed_wall_endpoints import inspect_strip

SCHEMA = 'strip-endpoint-review-v1'
KINDS = {'complete', 'uncertain', 'truncated'}


def validate(answer: dict, public: dict) -> dict:
    for name in ('schema', 'package_id', 'coordinate_system'):
        if answer.get(name) != public[name]:
            raise ValueError(f'Mismatched {name}')
    rows = answer.get('images')
    if not isinstance(rows, list) or [r.get('id') for r in rows] != [r['id'] for r in public['images']]:
        raise ValueError('Missing or reordered images')
    pending = []
    for row, spec in zip(rows, public['images']):
        if type(row.get('review_complete')) is not bool or not isinstance(row.get('objects'), list):
            raise ValueError('Invalid review status')
        if row.get('frame_status') not in ('pending', 'annotated', 'uncertain', 'no_complete'):
            raise ValueError('Invalid frame status')
        for obj in row['objects']:
            if obj.get('kind') not in KINDS:
                raise ValueError('Invalid object kind')
            interval = obj.get('interval')
            if (not isinstance(interval, list) or len(interval) != 2
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in interval)
                    or not np.isfinite(interval).all() or not 0 <= interval[0] < interval[1] <= spec['width']-1):
                raise ValueError('Invalid strip endpoints')
        if row['review_complete']:
            if row['frame_status'] == 'pending':
                raise ValueError('Completed frame is pending')
            if row['frame_status'] == 'annotated' and not row['objects']:
                raise ValueError('Annotated frame has no objects')
            if row['frame_status'] in ('uncertain', 'no_complete') and row['objects']:
                raise ValueError('Whole-frame status conflicts with objects')
        else:
            pending.append(row['id'])
    ready = not pending and bool(str(answer.get('reviewer') or '').strip())
    if answer.get('human_review_complete') is True and not ready:
        raise ValueError('Completion claim inconsistent with answers')
    return dict(status='ready_to_score' if ready else 'human_review_pending',
                completed_images=len(rows)-len(pending), total_images=len(rows), pending_ids=pending,
                measurement_accepted=False, control_authorized=False)


def build(suite_path: Path, output: Path, wall_answers: Path | None = None) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    suite = read_json(suite_path)
    selected = [c for c in suite['cases'] if c['domain'] == 'today' and
                ((c['stage'] == 1 and int(c['time_s']) == 275) or
                 (c['stage'] == 2 and int(c['time_s']) in (175, 245)))]
    blocks = {c['block'] for c in suite['cases'] if c['domain'] == 'today'}
    if not blocks or len(selected) != 3*len(blocks):
        raise ValueError('Incomplete fixed selection')
    if len({c['image_sha256'] for c in selected}) != len(selected):
        raise ValueError('Duplicate originals')
    order = repeated_order(len(selected), seed=20261028)
    encoded, sources = [], []
    for c in selected:
        if not c['geometry_usable']:
            raise ValueError('Unusable fixed geometry')
        strip = rectify_channel_frame(load_case(c), c['walls'])
        if strip is None:
            raise ValueError('Invalid strip')
        ok, png = cv2.imencode('.png', strip)
        if not ok:
            raise ValueError('PNG encoding failed')
        encoded.append(png.tobytes())
        sources.append(dict(case_id=c['id'], image=c['image'], image_sha256=c['image_sha256'],
                            walls=c['walls'], width=strip.shape[1], height=strip.shape[0],
                            strip_sha256=hashlib.sha256(png.tobytes()).hexdigest(),
                            algorithm_intervals=inspect_strip(strip, c['intensity_scale'])['intervals']))
    output.mkdir(parents=True)
    (output/'strips').mkdir()
    rows, key, images = [], [], {}
    for ordinal, index in enumerate(order, 1):
        name = f'D{ordinal:03d}'
        s = sources[index]
        (output/'strips'/f'{name}.png').write_bytes(encoded[index])
        rows.append(dict(id=name, width=s['width'], height=s['height'], objects=[],
                         frame_status='pending', review_complete=False, note=''))
        key.append(dict(id=name, source=s))
        images[name] = 'data:image/png;base64,'+base64.b64encode(encoded[index]).decode('ascii')
    write_json(output/'key_keep_closed.json', key)
    key_hash = sha256(output/'key_keep_closed.json')
    package_id = hashlib.sha256((SCHEMA+key_hash).encode()).hexdigest()
    public = dict(schema=SCHEMA, package_id=package_id, coordinate_system='registered_axial_strip_px',
                  reviewer=None, human_review_complete=False, images=rows)
    write_json(output/'blank_answers.json', public)
    provenance = dict(schema=SCHEMA, suite_sha256=sha256(suite_path), key_sha256=key_hash,
                      generator_sha256=sha256(Path(__file__)), registered_walls_changed=False,
                      template_sha256=sha256(Path(__file__).with_name('strip_endpoint_review.html')),
                      human_wall_answers_used_for_geometry=False, measurement_accepted=False)
    if wall_answers is not None:
        shutil.copyfile(wall_answers, output/'prior_wall_annotations_original.json')
        provenance['prior_wall_annotations_sha256'] = sha256(wall_answers)
        provenance['prior_wall_annotations_meaning'] = 'User confirmed these marks denote walls; original labels retained verbatim'
    write_json(output/'provenance.json', provenance)
    template = Path(__file__).with_name('strip_endpoint_review.html').read_text(encoding='utf-8')
    html = template.replace('__PUBLIC_JSON__', json.dumps(public, ensure_ascii=False)).replace('__IMAGE_JSON__', json.dumps(images))
    (output/'review.html').write_text(html, encoding='utf-8')
    write_json(output/'review_status.json', validate(public, public))
    print(f'{len(selected)} originals, {len(rows)} presentations; endpoint-only review ready')


def score(answer_path: Path, package: Path, output: Path) -> dict:
    if output.exists():
        raise ValueError('Refusing overwrite')
    answer, public = read_json(answer_path), read_json(package/'blank_answers.json')
    result = validate(answer, public)
    if result['status'] != 'ready_to_score':
        write_json(output, result)
        return result
    provenance = read_json(package/'provenance.json')
    if sha256(package/'key_keep_closed.json') != provenance['key_sha256']:
        raise ValueError('Correspondence key changed')
    if hashlib.sha256((SCHEMA+provenance['key_sha256']).encode()).hexdigest() != public['package_id']:
        raise ValueError('Key not bound to package')
    key = read_json(package/'key_keep_closed.json')
    if [r['id'] for r in key] != [r['id'] for r in public['images']]:
        raise ValueError('Key identity mismatch')
    grouped = defaultdict(list)
    comparisons = []
    for row, entry in zip(answer['images'], key):
        intervals = [o['interval'] for o in row['objects'] if o['kind'] == 'complete']
        grouped[entry['source']['image_sha256']].append(row)
        comparisons.append(dict(id=row['id'], frame_status=row['frame_status'],
            uncertain_objects=sum(o['kind'] != 'complete' for o in row['objects']),
            **endpoint_changes(intervals, entry['source']['algorithm_intervals'])))
    repeats = []
    for group in grouped.values():
        if len(group) != 2:
            raise ValueError('Expected two presentations per original')
        a, b = group
        repeats.append(dict(ids=[a['id'], b['id']], frame_status_agrees=a['frame_status']==b['frame_status'],
            **endpoint_changes([o['interval'] for o in a['objects'] if o['kind']=='complete'],
                               [o['interval'] for o in b['objects'] if o['kind']=='complete'])))
    def summary(rows: list) -> dict:
        matches = [m for row in rows for m in row['matched']]
        return dict(endpoint=distribution([v for m in matches for v in (m['left_shift'],m['right_shift'])]),
                    length=distribution([m['length_shift'] for m in matches]),
                    unmatched_reference=sum(len(r['unmatched_reference']) for r in rows),
                    unmatched_candidate=sum(len(r['unmatched_candidate']) for r in rows))
    result.update(status='descriptive_endpoint_evidence', repeatability=summary(repeats),
                  algorithm_minus_human=summary(comparisons), repeats=repeats, comparisons=comparisons,
                  answer_sha256=sha256(answer_path), comparison_target='direct_phase_candidates',
                  note='Matched complete objects only; unmatched are not automatic false positives. Repeats are correlated. No physical truth or control qualification inferred.')
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('build')
    p.add_argument('--suite', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--wall-answers', type=Path)
    p = commands.add_parser('score')
    p.add_argument('--answers', type=Path, required=True)
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'build':
        build(args.suite, args.output, args.wall_answers)
    else:
        print(score(args.answers, args.package, args.output)['status'])
