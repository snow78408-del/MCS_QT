"""Fixed raw-image regression suite and geometry review; never opens hardware."""
from __future__ import annotations

import argparse
from copy import deepcopy
import html
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.capsule_profile import calibrated_phase_intervals
from backend.vision.rectified_roi import rectify_channel_frame
from tools.analyze_q2_v2 import SOURCE_FILES, make_pipeline, measure_image, read_json, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
POST_SECONDS = (15, 75, 105, 135, 165, 175, 185, 245, 285, 295)
PRE_SECONDS = (245, 275, 295)


def geometry_variants(walls: list[dict], height: int) -> dict[str, list[dict]]:
    """Seven explicit +/-1 sensor-pixel perturbations; not a precision bound."""
    result = {'main': deepcopy(walls)}
    for kind in ('translation', 'width', 'tilt'):
        for sign in (-1, 1):
            moved = deepcopy(walls)
            for i, wall in enumerate(moved):
                for j, key in enumerate(('y1', 'y2')):
                    delta = sign if kind == 'translation' else sign * ((-1 if i == 0 else 1) if kind == 'width' else (-1 if j == 0 else 1))
                    wall[key] += delta / height
            result[f'{kind}_{sign:+d}'] = moved
    return result


def endpoint_changes(reference: list, candidate: list) -> dict:
    """Mutually unique overlap only: never conceal split/merge by nearest matching."""
    matched, unmatched = [], []
    used: set[int] = set()
    for i, (a, b) in enumerate(reference):
        options = [j for j, (c, d) in enumerate(candidate) if min(b, d) > max(a, c)]
        if len(options) != 1:
            unmatched.append(i)
            continue
        j = options[0]
        c, d = candidate[j]
        if sum(min(d, y) > max(c, x) for x, y in reference) != 1:
            unmatched.append(i)
            continue
        used.add(j)
        matched.append(dict(reference_index=i, candidate_index=j,
                            left_shift=float(c-a), right_shift=float(d-b),
                            length_shift=float((d-c)-(b-a))))
    return dict(matched=matched, unmatched_reference=unmatched,
                unmatched_candidate=[j for j in range(len(candidate)) if j not in used])


def prepare(reuse: Path, history: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing to overwrite fixed suite')
    stats = read_json(reuse/'today_block_statistics.json')
    sessions = {r['block']:r['session'] for r in stats}
    cases = []
    for line in (reuse/'replay_5hz.ndjson').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        seconds = PRE_SECONDS if row['stage'] == 1 else POST_SECONDS
        if row['slot'] not in {s*5 for s in seconds}:
            continue
        source = Path(row['source_image'])
        if sha256(source) != row['image_sha256']:
            raise ValueError('Selected original changed')
        geo = reuse.parent/'captures'/sessions[row['block']]/'registered_geometry.json'
        cases.append(dict(id=f"today_{row['block']}_{row['stage']}_{row['slot']}",
                          domain='today', block=row['block'], original_role=row['role'],
                          stage=row['stage'], time_s=row['elapsed_s'], image=str(source),
                          image_sha256=row['image_sha256'], walls=read_json(geo)['walls'],
                          geometry_source_sha256=sha256(geo), geometry_usable=True,
                          geometry_accepted=False, intensity_scale=2.,
                          saved_lengths=row['candidate_lengths_strip_px'], physical_label='unreviewed'))
    if len(cases) != len(stats)*(len(PRE_SECONDS)+len(POST_SECONDS)):
        raise ValueError('Incomplete fixed current-session grid')
    for stage in read_json(history)['stages']:
        if stage['date'] != '20261023' or not stage['uid'].endswith('_2'):
            continue
        for second in (75, 165, 245):
            record = next((f for f in stage['frames'] if second <= f['t'] < second+1), None)
            if record is None:
                raise ValueError(f'Missing historical cell: {stage["uid"]} {second}')
            source = Path(record['image'])
            usable = bool(record.get('geometry_ok', True)) and stage['block'] not in ('R1', 'R2')
            cases.append(dict(id=f"history_{stage['uid']}_{second}", domain='history',
                              block=stage['block'], original_role='historical_development', stage=2,
                              time_s=record['t'], image=str(source), image_sha256=sha256(source),
                              walls=stage['walls'], geometry_usable=usable, geometry_accepted=False,
                              geometry_note='R1/R2 missing-wall history; other historical walls exploratory',
                              intensity_scale=1., saved_lengths=None, physical_label='unreviewed'))
    if len({c['id'] for c in cases}) != len(cases):
        raise ValueError('Duplicate cases')
    output.mkdir(parents=True)
    write_json(output/'suite.json', dict(schema='fixed-measurement-review-v1', cases=cases,
               reuse_source_sha256=sha256(reuse/'replay_5hz.ndjson'), history_source_sha256=sha256(history),
               selection=dict(pre_seconds=PRE_SECONDS, post_seconds=POST_SECONDS, history_seconds=[75,165,245]),
               use='development regression, not new independent holdout', measurement_accepted=False))


def load_case(case: dict) -> np.ndarray:
    path = Path(case['image'])
    if sha256(path) != case['image_sha256']:
        raise ValueError(f'Raw source hash mismatch: {case["id"]}')
    image = np.load(path, allow_pickle=False) if path.suffix.lower() == '.npy' else cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError('Expected original Mono8 image')
    return image


def evaluate_case(case: dict, image: np.ndarray) -> dict:
    if not case['geometry_usable']:
        return dict(id=case['id'], status='geometry_unconfirmed', intervals=[], variants={},
                    elapsed_ms=None, saved_lengths_equal=None, accepted_for_control=False)
    started = time.perf_counter()
    variants = {}
    for name, walls in geometry_variants(case['walls'], image.shape[0]).items():
        if any(not 0 <= w[k] <= 1 for w in walls for k in ('x1','y1','x2','y2')):
            variants[name] = dict(status='geometry_outside_image', intervals=[])
            continue
        strip = rectify_channel_frame(image, walls)
        if strip is None:
            variants[name] = dict(status='geometry_unusable', intervals=[])
            continue
        diag: dict = {}
        intervals = calibrated_phase_intervals(strip, strip.shape[0]-1,
                                               intensity_scale=case['intensity_scale'], diagnostics=diag)
        variants[name] = dict(status=diag.get('status'), intervals=intervals,
                              raw_snr=diag.get('raw_contrast_snr'))
    main = variants['main']['intervals']
    changes = {k:endpoint_changes(main,v['intervals']) for k,v in variants.items() if k != 'main'}
    # The direct profile is a review diagnostic. Check against the public offline
    # pipeline instead of assuming its lengths are identical to production.
    pipeline_lengths = measure_image(make_pipeline(intensity_scale=case['intensity_scale']), image, case['walls'], 1.)
    profile_lengths = [float(b-a) for a,b in main]
    saved = case['saved_lengths']
    return dict(id=case['id'], status='candidate_measurements', intervals=main, variants=variants,
                geometry_changes=changes, pipeline_lengths=pipeline_lengths,
                profile_matches_pipeline=sorted(profile_lengths)==sorted(pipeline_lengths),
                saved_lengths_equal=sorted(saved)==sorted(pipeline_lengths) if saved is not None else None,
                elapsed_ms=(time.perf_counter()-started)*1000, accepted_for_control=False)


def display_strip(image: np.ndarray, walls: list[dict], intervals: list) -> np.ndarray | None:
    strip = rectify_channel_frame(image, walls)
    if strip is None:
        return None
    low, high = np.percentile(strip, [2,98])
    plain = np.clip((strip.astype(float)-low)*255/max(high-low,1),0,255).astype(np.uint8)
    plain = cv2.cvtColor(cv2.resize(plain,None,fx=2,fy=3,interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
    annotated = plain.copy()
    for index,(a,b) in enumerate(intervals):
        for x in (a,b): cv2.line(annotated,(int(x*2),0),(int(x*2),annotated.shape[0]-1),(0,220,255),1)
        cv2.putText(annotated,str(index),(int(a*2)+2,15),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,220,255),1)
    return np.vstack([plain,annotated])


def run(suite_path: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing to overwrite run')
    suite = read_json(suite_path)
    ids = [c['id'] for c in suite['cases']]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Empty or duplicate suite')
    output.mkdir(parents=True)
    (output/'strips').mkdir()
    cv2.setNumThreads(1)
    results, sections = [], []
    for case in suite['cases']:
        image = load_case(case)
        result = evaluate_case(case,image)
        results.append(result)
        panel = display_strip(image,case['walls'],result['intervals'])
        if panel is not None:
            # IDs are not used as paths; ordinal names avoid manifest path traversal.
            name=f'{len(results):03d}.png'
            cv2.imwrite(str(output/'strips'/name),panel)
            sections.append(f'<article><h2>{html.escape(case["id"])}</h2><p>{html.escape(result["status"])}</p><img src="strips/{name}" style="max-width:100%"></article>')
    eligible = [r for r in results if r['status']=='candidate_measurements']
    summary = dict(cases=len(results), skipped_geometry=sum(r['status']=='geometry_unconfirmed' for r in results),
                   saved_measurement_mismatches=sum(r['saved_lengths_equal'] is False for r in results),
                   direct_profile_pipeline_mismatches=sum(not r['profile_matches_pipeline'] for r in eligible),
                   geometry_sensitive_cases=sum(any(v['unmatched_reference'] or v['unmatched_candidate'] or
                       any(max(abs(m['left_shift']),abs(m['right_shift']))>2 for m in v['matched'])
                       for v in r['geometry_changes'].values()) for r in eligible),
                   latency_ms_median=float(np.median([r['elapsed_ms'] for r in eligible])) if eligible else None)
    write_json(output/'results.json',dict(schema='fixed-measurement-review-run-v1',suite_sha256=sha256(suite_path),
               pipeline_mode='fresh pipeline per still image; original saved values used full stage history',
               source_hashes={name:sha256(ROOT/name) for name in SOURCE_FILES},
               runner_sha256=sha256(Path(__file__)),summary=summary,cases=results,
               measurement_accepted=False, hardware_connected=False))
    write_json(output/'review_template.json',dict(suite_sha256=sha256(suite_path), reviewer=None,
               annotation_space='rectified strip pixels, BEFORE display resizing', independent_repeat=False,
               cases=[dict(id=c['id'],review_complete=False,physical_label='uncertain',
                           complete_endpoints=None,notes='') for c in suite['cases']]))
    (output/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>Fixed measurement review</title><h1>Fixed raw-image review</h1><p>Top: unmarked rectified strip. Bottom: candidate endpoints. Display-only 2–98% contrast stretch, x2/y3 enlargement. Raw images unchanged. Missing-wall cases are NOT valid measurements.</p>'+''.join(sections),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


def compare(reference: dict, candidate: dict) -> dict:
    if reference['suite_sha256'] != candidate['suite_sha256']:
        raise ValueError('Cannot compare different fixed suites')
    def index(run):
        rows=run['cases'];result={r['id']:r for r in rows}
        if len(rows)!=len(result): raise ValueError('Duplicate case result')
        return result
    old,new=index(reference),index(candidate)
    if set(old)!=set(new): raise ValueError('Missing/extra cases in run')
    changes=[]
    for key,a in old.items():
        b=new[key]
        diff=endpoint_changes(a['intervals'],b['intervals'])
        changes.append(dict(id=key,status_changed=a['status']!=b['status'],
                            exact_endpoints_equal=a['intervals']==b['intervals'],**diff))
    return dict(suite_sha256=reference['suite_sha256'],cases=changes,
                changed_cases=sum(not r['exact_endpoints_equal'] or r['status_changed'] for r in changes),
                interpretation='Behavior changes, not accuracy improvement without independent labels',
                measurement_accepted=False)


def replay_history(reuse: Path, suite_path: Path, output: Path) -> None:
    """Replay every original grid cell, resetting only at original stage boundaries."""
    if output.exists():
        raise ValueError('Refusing overwrite')
    suite = read_json(suite_path)
    replay = reuse/'replay_5hz.ndjson'
    if sha256(replay) != suite['reuse_source_sha256']:
        raise ValueError('Replay differs from fixed suite source')
    selected = {(c['block'],c['stage'],int(round(c['time_s']*5))):c for c in suite['cases'] if c['domain']=='today'}
    walls = {c['block']:c['walls'] for c in suite['cases'] if c['domain']=='today'}
    output.mkdir(parents=True)
    cv2.setNumThreads(1)
    previous = None
    completed: set[tuple] = set()
    pipeline = None
    count = 0
    stage_count = 0
    last_slot = -1
    mismatches, chosen = [], []
    start = time.perf_counter()
    with replay.open(encoding='utf-8') as source, (output/'rows.ndjson').open('x',encoding='utf-8') as sink:
        for line in source:
            row = json.loads(line)
            key = (row['block'],row['stage'])
            if key != previous:
                if previous is not None:
                    if stage_count != 1500:
                        raise ValueError('Incomplete prior stage')
                    completed.add(previous)
                    print(f'{previous}: {stage_count} cells replayed',flush=True)
                if key in completed:
                    raise ValueError('Noncontiguous stage')
                pipeline = make_pipeline(intensity_scale=2.)
                previous, stage_count, last_slot = key, 0, -1
            if row['slot'] != last_slot+1:
                raise ValueError('Missing or duplicate time cell')
            last_slot = row['slot']
            image = load_case(dict(id=str((key,row['slot'])),image=row['source_image'],image_sha256=row['image_sha256']))
            lengths = measure_image(pipeline,image,walls[row['block']],row['host_monotonic_s'])
            equal = sorted(lengths)==sorted(row['candidate_lengths_strip_px'])
            item = dict(block=row['block'],stage=row['stage'],slot=row['slot'],lengths=lengths,saved_lengths_equal=equal)
            sink.write(json.dumps(item,allow_nan=False)+'\n')
            if not equal:
                mismatches.append(dict(item,saved_lengths=row['candidate_lengths_strip_px']))
            case = selected.get((*key,row['slot']))
            if case:
                chosen.append(dict(id=case['id'],lengths=lengths,saved_lengths_equal=equal))
            count += 1
            stage_count += 1
    if stage_count != 1500 or len(chosen)!=len(selected):
        raise ValueError('Incomplete final stage or selection')
    write_json(output/'results.json',dict(suite_sha256=sha256(suite_path),rows=count,
               elapsed_s=time.perf_counter()-start,selected_cases=chosen,mismatches=mismatches,
               pipeline_reset='at each original stage boundary, no sparse-history approximation',
               source_hashes={name:sha256(ROOT/name) for name in SOURCE_FILES},
               rows_sha256=sha256(output/'rows.ndjson'),measurement_accepted=False,hardware_connected=False))
    print(json.dumps(dict(rows=count,selected=len(chosen),mismatches=len(mismatches))),flush=True)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare');p.add_argument('--reuse',type=Path,required=True);p.add_argument('--history',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('run');p.add_argument('--suite',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('compare');p.add_argument('--reference',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('replay-history');p.add_argument('--reuse',type=Path,required=True);p.add_argument('--suite',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if a.command=='prepare': prepare(a.reuse,a.history,a.output)
    elif a.command=='run': run(a.suite,a.output)
    elif a.command=='replay-history': replay_history(a.reuse,a.suite,a.output)
    else:
        if a.output.exists(): raise ValueError('Refusing overwrite')
        write_json(a.output,compare(read_json(a.reference),read_json(a.candidate)))


if __name__=='__main__':
    main()
