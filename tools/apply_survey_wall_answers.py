"""Apply independent human wall corrections to offline endpoint references."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.rectified_measurement import verify_reused_walls
from backend.vision.review_coordinates import bounded_channel_view, transport_axial_interval
from tools.fixed_measurement_review import endpoint_changes
from tools.review_survey_geometry import digest, display_gray, read, write
from tools.strip_endpoint_review import SCHEMA, validate as validate_endpoints


def validated_walls(answer: dict, public: dict, key: list[dict]) -> dict[str, dict]:
    """Validate a wall-only review; an empty object list has no phase meaning."""
    for name in ('schema', 'package_id', 'coordinate_system', 'tool'):
        if answer.get(name) != public.get(name):
            raise ValueError(f'Mismatched {name}')
    if (answer.get('human_review_complete') is not True
            or not str(answer.get('reviewer') or '').strip()):
        raise ValueError('Completed named review required')
    if [r.get('id') for r in answer['images']] != [r['id'] for r in public['images']] or [r['id'] for r in key] != [r['id'] for r in public['images']]:
        raise ValueError('Image identities changed')
    result = {}
    for row, spec, entry in zip(answer['images'], public['images'], key):
        source = entry['source']
        if row.get('review_complete') is not True or row.get('objects') != []:
            raise ValueError('Completed wall-only review required')
        if any(row.get(k) != spec[k] for k in ('width', 'height', 'image_sha256')) or spec['image_sha256'] != source['image_sha256']:
            raise ValueError('Source metadata changed')
        points = []
        for side in ('upper', 'lower'):
            if row.get(side+'_wall_visibility') != 'visible':
                raise ValueError('Both visible walls required for geometry transport')
            value = row.get(side+'_wall_points')
            if (not isinstance(value, list) or len(value) != 2 or any(not isinstance(p, list) or len(p) != 2 for p in value)
                    or any(isinstance(v, bool) or not isinstance(v, (int, float)) for p in value for v in p)):
                raise ValueError('Finite original-image wall points required')
            p = np.asarray(value, float)
            if (not np.isfinite(p).all() or np.any(p < 0) or np.any(p[:, 0] > spec['width']-1)
                    or np.any(p[:, 1] > spec['height']-1) or p[1, 0]-p[0, 0] < 30):
                raise ValueError('Invalid original-image wall points')
            points.append(p)
        # Reuse only the straight segment already used for endpoint review,
        # within both human line spans. Do not extrapolate into the junctions.
        lo = max(*(p[0, 0] for p in points), *(w['x1']*spec['width'] for w in source['walls']))
        hi = min(*(p[1, 0] for p in points), *(w['x2']*spec['width'] for w in source['walls']))
        if hi-lo < 30:
            raise ValueError('Insufficient common straight segment')
        ys = [np.interp([lo, hi], p[:, 0], p[:, 1]) for p in points]
        if np.any(ys[0] >= ys[1]):
            raise ValueError('Crossing or reversed walls')
        walls = [dict(x1=lo/spec['width'], x2=hi/spec['width'], y1=y[0]/spec['height'], y2=y[1]/spec['height']) for y in ys]
        session = source['session']
        if session in result:
            raise ValueError('Duplicate session wall reference')
        result[session] = dict(walls=walls, original_annotation=row, source=source,
            wall_source='operator_annotation', geometry_scope='reference frame and pending per-frame reuse checks')
    return result


def apply(wall_package: Path, wall_answers: Path, endpoint_package: Path, endpoint_answers: Path, output: Path, artifact_root: Path | None = None) -> dict:
    if output.exists():
        raise ValueError('Refusing overwrite')
    public, answer, key = read(wall_package/'blank_answers.json'), read(wall_answers), read(wall_package/'key_keep_closed.json')
    if digest(wall_package/'key_keep_closed.json') != read(wall_package/'provenance.json')['source_key_sha256']:
        raise ValueError('Wall correspondence key changed')
    if hashlib.sha256(('dual-wall-v1:'+digest(wall_package/'key_keep_closed.json')).encode()).hexdigest() != public['package_id']:
        raise ValueError('Wall key not bound to package')
    geometries = validated_walls(answer, public, key)
    ep, ep_public = read(endpoint_answers), read(endpoint_package/'blank_answers.json')
    if validate_endpoints(ep, ep_public)['status'] != 'ready_to_score':
        raise ValueError('Completed endpoints required')
    if digest(endpoint_package/'key_keep_closed.json') != read(endpoint_package/'provenance.json')['key_sha256']:
        raise ValueError('Endpoint correspondence key changed')
    if hashlib.sha256((SCHEMA+digest(endpoint_package/'key_keep_closed.json')).encode()).hexdigest() != ep_public['package_id']:
        raise ValueError('Endpoint key not bound to package')
    ep_key = read(endpoint_package/'key_keep_closed.json')
    if [e['id'] for e in ep_key] != [r['id'] for r in ep['images']]:
        raise ValueError('Endpoint correspondence changed')
    # Verify all original sources before producing derived output.
    for source in [g['source'] for g in geometries.values()]+[e['source'] for e in ep_key]:
        if digest(Path(source['image'])) != source['image_sha256']:
            raise ValueError('Original source hash changed')
    output.mkdir(parents=True)
    shutil.copyfile(wall_answers, output/'human_wall_answers_original.json')
    shutil.copyfile(endpoint_answers, output/'human_endpoint_answers_original.json')
    write(output/'manual_wall_references.json', geometries)
    grouped = defaultdict(list)
    for entry, row in zip(ep_key, ep['images']):
        grouped[entry['source']['image_sha256']].append((entry['source'], row))
    records, groups, panels, scopes = [], defaultdict(list), {125: [], 175: []}, []
    for pairs in grouped.values():
        if len(pairs) != 2:
            raise ValueError('Exactly two endpoint presentations per original required')
        source, row = pairs[0]
        reference = geometries[source['session']]
        raw = cv2.imread(source['image'], 0)
        view, transform, quad = bounded_channel_view(raw, reference['walls'])
        reuse = verify_reused_walls(raw, reference['walls'])
        reuse['verified_source_image_sha256'] = source['image_sha256']
        a = [o['interval'] for o in row['objects'] if o['kind'] == 'complete']
        b = [o['interval'] for o in pairs[1][1]['objects'] if o['kind'] == 'complete']
        repeat = endpoint_changes(a, b)
        objects = []
        mask = None
        if artifact_root is not None:
            mask = cv2.imread(str(artifact_root/f"{Path(source['session']).name}_fixed_black_mask.png"), 0)
            if mask is None or mask.shape != raw.shape:
                raise ValueError('Fixed artifact mask missing or incompatible')
            mask = cv2.warpPerspective(mask, transform, (view.shape[1], view.shape[0]), flags=cv2.INTER_NEAREST)
        show = cv2.cvtColor(display_gray(view), cv2.COLOR_GRAY2BGR)
        for match in repeat['matched']:
            original = np.mean([a[match['reference_index']], b[match['candidate_index']]], axis=0).tolist()
            mapped = transport_axial_interval(original, source['source_to_strip_transform'], transform, view.shape, flow_sign=-1)
            left, right = mapped['interval_at_midline_px']
            occluded = bool(mask is not None and np.any(mask[:, max(0, int(left)):min(view.shape[1], int(np.ceil(right))+1)]))
            objects.append(dict(original_repeated_intervals=[a[match['reference_index']], b[match['candidate_index']]],
                repeat_endpoint_shift_px=[match['left_shift'], match['right_shift']],
                transported=mapped, intersects_fixed_artifact=occluded))
            if mapped['fully_inside_view']:
                for x in (left, right):
                    cv2.line(show, (round(x), 0), (round(x), view.shape[0]-1), (0, 100, 255) if occluded else (0, 230, 255), 1)
            if mapped['fully_inside_view'] and not occluded:
                groups[source['q1']].append(right-left)
        record = dict(source=source, wall_reference=reference['source']['image_sha256'], corrected_walls=reference['walls'],
            source_to_corrected_view=transform.tolist(), shape=list(view.shape), geometry_reuse_check=reuse,
            objects=objects, repeat_matching=repeat, physical_size_qualified=False,
            training_eligible=False, flow_direction='right_to_left')
        records.append(record)
        panel = np.full((112, 1040, 3), 255, np.uint8)
        cv2.putText(panel, f"Q1/Q2={source['q1']:g}/{source['q2']:g}  t={source['time_s']:.1f}s  FLOW <---  human walls + endpoints; orange = occluded", (4, 23), cv2.FONT_HERSHEY_SIMPLEX, .53, (20, 20, 20), 1, cv2.LINE_AA)
        panel[36:] = cv2.resize(show, (1040, 76))
        panels[min(panels, key=lambda t: abs(t-source['time_s']))].append((source['q1'], panel))
    for session, reference in geometries.items():
        raw = cv2.imread(reference['source']['image'], 0)
        _, _, quad = bounded_channel_view(raw, reference['walls'])
        show = cv2.cvtColor(display_gray(raw), cv2.COLOR_GRAY2BGR)
        for side, color in zip(('upper', 'lower'), ((50, 230, 50), (255, 180, 40))):
            p = np.rint(reference['original_annotation'][side+'_wall_points']).astype(int)
            cv2.line(show, tuple(p[0]), tuple(p[1]), color, 1)
        crop = show[max(0, int(quad[:, 1].min())-35):min(raw.shape[0], int(quad[:, 1].max())+35)]
        head = np.full((30, raw.shape[1], 3), 255, np.uint8)
        cv2.putText(head, Path(session).name+'  operator wall annotations', (4, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (20, 20, 20), 1, cv2.LINE_AA)
        scopes.append(np.vstack([head, crop]))
    cv2.imwrite(str(output/'manual_wall_overlay.png'), np.vstack(scopes))
    for time_s, items in panels.items():
        if items:
            cv2.imwrite(str(output/f'manual_endpoints_corrected_{time_s}s.png'), np.vstack([p for _, p in sorted(items, key=lambda v: v[0])]))
    summary = dict(schema='manual-wall-endpoint-intake-v1', wall_answers_sha256=digest(wall_answers), endpoint_answers_sha256=digest(endpoint_answers),
        wall_reference_count=len(geometries), original_endpoint_frames=len(records), flow_direction='right_to_left',
        geometry_reuse_status_counts=dict(Counter(r['geometry_reuse_check']['status'] for r in records)),
        matched_unique_reference_objects=sum(len(r['objects']) for r in records),
        fixed_artifact_occluded_objects=sum(o['intersects_fixed_artifact'] for r in records for o in r['objects']),
        unmatched_repeat_objects=sum(len(r['repeat_matching']['unmatched_reference'])+len(r['repeat_matching']['unmatched_candidate']) for r in records),
        descriptive_reference_pixel_lengths=[dict(q1=q1, q2=20., count=len(values), median_px=float(np.median(values))) for q1, values in sorted(groups.items())],
        scope='Human reference frames only; repeated presentations merged. No 180-second steady-state or automatic accuracy claim.',
        automatic_detection_accepted=False, physical_size_qualified=False, training_eligible=False)
    write(output/'reprojected_references.json', records)
    write(output/'intake_summary.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('wall-package', 'wall-answers', 'endpoint-package', 'endpoint-answers', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--artifact-root', type=Path)
    args = parser.parse_args()
    print(json.dumps(apply(args.wall_package, args.wall_answers, args.endpoint_package,
        args.endpoint_answers, args.output, args.artifact_root), ensure_ascii=False))
