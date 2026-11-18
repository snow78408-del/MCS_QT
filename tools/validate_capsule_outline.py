"""Compare shadow capsule candidates against archived outputs and visible centres."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.capsule_outline import CapsuleOutlineObserver
from backend.vision.rectified_roi import rectify_channel_frame


def check_replay_sources(session: Path, replay: Path) -> dict[str, str]:
    summary = json.loads((replay/'summary.json').read_text(encoding='utf-8'))
    fingerprints = summary['source_hashes']
    for name, expected in fingerprints.items():
        source = (session/name).resolve()
        if session.resolve() not in source.parents:
            raise ValueError('source fingerprint path escapes session')
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise ValueError('replay does not match source session')
    if not fingerprints:
        raise ValueError('source fingerprints required')
    return fingerprints


def score(pairs: list, case: dict) -> dict:
    pairs = [p for p in pairs if case.get('ignore_centres_below', -1) < sum(p)/2 < case.get('ignore_centres_above', 1e9)]
    unmatched = list(range(len(pairs)))
    matched = 0
    for centre in case['centres_px']:
        candidates = [i for i in unmatched if pairs[i][0] <= centre <= pairs[i][1]]
        if candidates:
            unmatched.remove(min(candidates, key=lambda i: abs(sum(pairs[i])/2-centre)))
            matched += 1
    return dict(matched=matched, missed=len(case['centres_px'])-matched, extra=len(unmatched))


def panel(raw: np.ndarray, old: list, new: list, label: str) -> np.ndarray:
    display = cv2.cvtColor(np.clip((raw.astype(float)-25)*3, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    display = cv2.resize(display, None, fx=2, fy=3, interpolation=cv2.INTER_NEAREST)
    top = np.full((28, display.shape[1], 3), 245, np.uint8)
    cv2.putText(top, label, (5, 20), cv2.FONT_HERSHEY_SIMPLEX, .47, (0, 0, 0), 1)
    for a, b in old:
        cv2.line(display, (int(a*2), 0), (int(b*2), 0), (0, 0, 255), 3)
    for a, b in new:
        cv2.rectangle(display, (int(a*2), 5), (int(b*2), display.shape[0]-2), (0, 255, 0), 1)
    return np.vstack([top, display])


def run(session: Path, replay: Path, labels: Path, output: Path) -> dict:
    fingerprints = check_replay_sources(session, replay)
    load = lambda p: json.loads(p.read_text(encoding='utf-8'))
    facts = sorted([json.loads(l) for l in (session/'frame_manifest.ndjson').read_text(encoding='utf-8').splitlines()], key=lambda r:r['host_monotonic_s'])
    old = {r['hardware_frame_id']:r for r in (json.loads(l) for l in (replay/'replay.ndjson').read_text(encoding='utf-8').splitlines())}
    cases = {c['hardware_frame_id']:c for c in load(labels)['cases']}
    walls = load(session/'registered_geometry.json')['walls']
    model = CapsuleOutlineObserver()
    origin = load(session/'analysis_summary.json')['periods'][0]['window_start']
    results = []
    previews: dict[int, np.ndarray] = {}
    failure_pages = []
    # Exact 72 frames shown in the user's six pages.
    segments = [(55,68,9),(55,68,10),(89.0139739,98.8880131,10),(110.0459714,119.9270009,10),(105.8880131,106.8880131,0),(176.9270009,177.9270009,0)]
    for lo, hi, page in segments:
        group = [f for f in facts if lo <= f['host_monotonic_s']-origin < hi]
        failure_pages.append([f['hardware_frame_id'] for f in group[page*12:(page+1)*12]])
    wanted = set(cases) | {hid for page in failure_pages for hid in page}
    output.mkdir(parents=True, exist_ok=False)
    with (output/'shadow.ndjson').open('x',encoding='utf-8') as stream:
        for i, f in enumerate(facts):
            raw = cv2.imread(str(session/f['image']),0)
            if raw is None:
                raise ValueError('missing source frame')
            strip = rectify_channel_frame(raw,walls)
            pairs, info = model.observe(strip,strip.shape[0]-1,f['host_monotonic_s'])
            record = dict(hardware_frame_id=f['hardware_frame_id'], elapsed_s=f['host_monotonic_s']-origin,
                          intervals=pairs, diagnostics=info)
            stream.write(json.dumps(record)+'\n')
            if f['hardware_frame_id'] in wanted:
                before = [(a,b) for a,b,_ in old[f['hardware_frame_id']]['selected_intervals']]
                previews[f['hardware_frame_id']] = panel(strip,before,pairs,
                    f"hw={f['hardware_frame_id']} t={record['elapsed_s']:.3f}s old(red)={len(before)} shadow(green)={len(pairs)}")
                if f['hardware_frame_id'] in cases:
                    results.append(dict(hardware_frame_id=f['hardware_frame_id'], old=score(before,cases[f['hardware_frame_id']]),new=score(pairs,cases[f['hardware_frame_id']]),intervals=pairs))
            if i%1500==0:print(f'Replayed shadow {i}/{len(facts)}',flush=True)
    for i,page in enumerate(failure_pages,1):
        cv2.imwrite(str(output/f'failure_page{i}.png'),np.vstack([previews[hid] for hid in page]))
    cv2.imwrite(str(output/'validation.png'),np.vstack([previews[hid] for hid in cases]))
    sums = {name:{key:sum(r[name][key] for r in results) for key in ['matched','missed','extra']} for name in ['old','new']}
    result = dict(offline_only=True,live_control_changed=False,annotation='approximate assistant-reviewed centres, not certified endpoints',
                  frames=len(facts),validation=results,totals=sums,
                  source_hashes=fingerprints,
                  sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [labels,Path(__file__),Path(__file__).resolve().parents[1]/'backend/vision/capsule_outline.py']})
    (output/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True);p.add_argument('--replay',type=Path,required=True)
    p.add_argument('--labels',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.resolve()==a.session.resolve() or a.session.resolve() in a.output.resolve().parents:
        p.error('output must be outside source session')
    print(json.dumps(run(a.session,a.replay,a.labels,a.output)['totals']))
