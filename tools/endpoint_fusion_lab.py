"""Offline rule/CNN fusion with repeated-review envelopes and block isolation."""
from __future__ import annotations

import argparse
import base64
import html
from collections import defaultdict
from pathlib import Path
import hashlib
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.capsule_profile import calibrated_phase_intervals
from backend.vision.learned_phase import LearnedPhaseProposer, refine_existing_intervals
from tools.analyze_q2_v2 import read_json, write_json, sha256
from tools.fixed_measurement_review import endpoint_changes
from tools.strip_endpoint_review import validate, SCHEMA


def reference_envelopes(first: list, second: list) -> dict:
    """Observed repeat ranges, not confidence intervals or physical truth."""
    comparison = endpoint_changes(first, second)
    envelopes = []
    for match in comparison['matched']:
        a = first[match['reference_index']]
        b = second[match['candidate_index']]
        envelopes.append(dict(mean=[(x+y)/2 for x, y in zip(a, b)],
                              low=[min(x,y) for x,y in zip(a,b)],
                              high=[max(x,y) for x,y in zip(a,b)]))
    disputed = ([first[i] for i in comparison['unmatched_reference']]
                + [second[i] for i in comparison['unmatched_candidate']])
    return dict(envelopes=envelopes, disputed=disputed)


def evaluate(reference: dict, candidate: list, penalty: float = 20.) -> dict:
    """Fixed descriptive loss; missing detections cannot improve endpoint MAE."""
    envelopes = reference['envelopes']
    matches = endpoint_changes([r['mean'] for r in envelopes], candidate)
    excess, absolute = [], []
    for m in matches['matched']:
        ref = envelopes[m['reference_index']]
        pair = candidate[m['candidate_index']]
        excess.extend(max(lo-x, x-hi, 0.) for x,lo,hi in zip(pair,ref['low'],ref['high']))
        absolute.extend(abs(x-y) for x,y in zip(pair, ref['mean']))
    # Objects marked on only one presentation are unresolved, not negatives.
    ignored, extra = [], []
    for i in matches['unmatched_candidate']:
        a,b = candidate[i]
        if any(min(b,d)>max(a,c) for c,d in reference['disputed']):
            ignored.append(i)
        else:
            extra.append(i)
    missing = len(matches['unmatched_reference'])
    denominator = max(len(envelopes), len(candidate)-len(ignored), 1)
    loss = (sum(min(v,penalty) for v in excess)/2 + penalty*(missing+len(extra)))/denominator
    return dict(loss=loss, matches=len(matches['matched']), missing=missing,
                extra=len(extra), disputed_candidates=len(ignored),
                excess=excess, absolute=absolute)


def supported_addition(gray: np.ndarray, pair: list, scale: float = 2.) -> bool:
    """Require observed carrier flanks; CNN confidence alone is insufficient."""
    h,w=gray.shape
    channel=h-1
    left,right=map(lambda x:int(round(x)),pair)
    margin=max(3,int(np.ceil(channel*.2)))
    if not margin<=left<right<w-margin or not channel<right-left<4*channel:
        return False
    upper=np.mean(gray[max(1,int(h*.08)):int(h*.25)],axis=0)*scale
    lower=np.mean(gray[int(h*.76):int(h*.94)],axis=0)*scale
    center=np.mean(gray[int(h*.35):int(h*.65)],axis=0)*scale
    signal=cv2.GaussianBlur((lower-upper).astype(np.float32).reshape(1,-1),(0,0),2.).ravel()
    lo,hi=np.percentile(signal,[10,90])
    if hi-lo<15:
        return False
    signal-=min(0.,float((lo+hi)/2))
    flanks=[slice(max(0,left-10),left),slice(right,min(w,right+10))]
    floors=[float(np.median(signal[s])) for s in flanks]
    curvature=center-(upper+lower)/2
    peak=float(np.max(signal[left:right]))
    return (max(floors)<=-5 and peak>8 and min(peak-v for v in floors)>=15
            and max(abs(float(np.median(curvature[s]))) for s in flanks)<=12)


def fuse(gray: np.ndarray, rules: list, learned: list) -> dict:
    """Keep unsupported/ambiguous CNN additions explicitly provisional."""
    bounded = refine_existing_intervals(gray, rules, learned, gray.shape[0]-1)
    averaged = [[(a+c)/2, (b+d)/2] for (a,b),(c,d) in zip(rules,bounded)]
    correspondence = endpoint_changes(rules, learned)
    additions = [list(learned[i]) for i in correspondence['unmatched_candidate']
                 if not any(min(learned[i][1],b)>max(learned[i][0],a) for a,b in rules)]
    return dict(bounded=bounded, average=averaged,
                union_proposals=sorted(averaged+additions),
                guarded_union=sorted([list(v) for v in rules]+[v for v in additions if supported_addition(gray,v)]),
                provisional_additions=additions,
                disputed_rule_indices=correspondence['unmatched_reference'])


def summarize(rows: list) -> dict:
    excess = [v for r in rows for v in r['excess']]
    absolute = [v for r in rows for v in r['absolute']]
    return dict(frames=len(rows), loss=float(np.mean([r['loss'] for r in rows])),
                matches=sum(r['matches'] for r in rows), missing=sum(r['missing'] for r in rows),
                extra=sum(r['extra'] for r in rows),
                disputed_candidates=sum(r['disputed_candidates'] for r in rows),
                endpoint_mae=float(np.mean(absolute)) if absolute else None,
                outside_repeat_range_mae=float(np.mean(excess)) if excess else None)


def blocked_selection(rows: list, names: list) -> dict:
    blocks = sorted({r['block'] for r in rows})
    if len(blocks)<2:
        raise ValueError('Need independent blocks')
    folds, heldout = [], []
    for block in blocks:
        train = [r for r in rows if r['block']!=block]
        test = [r for r in rows if r['block']==block]
        chosen = min(names, key=lambda n: np.mean([r['scores'][n]['loss'] for r in train]))
        folds.append(dict(heldout_block=block, training_blocks=sorted({r['block'] for r in train}),
                          chosen=chosen, ids=[r['id'] for r in test]))
        heldout.extend(r['scores'][chosen] for r in test)
    return dict(folds=folds, summary=summarize(heldout))


def write_comparison_page(package: Path, rows: list, output: Path) -> None:
    """Read-only overlays keep the submitted review immutable."""
    parts=['<!doctype html><meta charset="utf-8"><title>液滴组合识别对照</title>',
           '<style>body{background:#deded9;color:#252525;font:17px sans-serif;max-width:1100px;margin:32px auto}section{background:#cececa;padding:20px;margin:20px 0}svg{width:100%;background:#bababa}p{line-height:1.6}</style>',
           '<h1>液滴组合识别对照</h1><p>蓝色：两次人工标注的平均区间；端点粗线：两次点击范围。橙色：原规则。绿色：规则与载液证据约束后的 CNN 补充。紫色：尚待核实的 CNN 补充候选。人工范围不是物理真值；本页仅展示，不修改答案。</p>']
    for row in rows:
        path=package/'strips'/f"{row['review_ids'][0]}.png"
        gray=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        h,w=gray.shape
        # Fixed soft display mapping only; inference above uses raw arrays.
        lo,hi=np.percentile(gray,[2,98]); mid=float(np.median(gray))
        soft=np.clip(128+72*np.tanh((gray.astype(float)-mid)*1.4/max(12.,hi-lo)),0,255).astype(np.uint8)
        ok,png=cv2.imencode('.png',soft)
        if not ok:
            raise ValueError('Display encoding failed')
        uri='data:image/png;base64,'+base64.b64encode(png.tobytes()).decode()
        parts.append('<section><h2>'+html.escape(' / '.join(row['review_ids']))+'</h2>')
        parts.append(f'<svg viewBox="0 0 {w} {h+80}"><image href="{uri}" x="0" y="35" width="{w}" height="{h}"/>')
        def line(pair: list, y: float, color: str, thickness: int=2) -> str:
            a,b=pair
            return f'<path d="M {a} {y} H {b} M {a} {y-3} V {y+3} M {b} {y-3} V {y+3}" stroke="{color}" stroke-width="{thickness}" fill="none"/>'
        for ref in row['reference']['envelopes']:
            parts.append(line(ref['mean'],12,'#285c91'))
            for i in (0,1):
                parts.append(line([ref['low'][i],ref['high'][i]],12,'#285c91',4))
        for pair in row['variants']['rule']:
            parts.append(line(pair,27,'#93551a'))
        rules=row['variants']['rule']
        for pair in row['variants']['guarded_union']:
            if list(pair) not in rules:
                parts.append(line(pair,h+48,'#276d48'))
        for pair in row['variants']['union_proposals']:
            if not any(min(pair[1],b)>max(pair[0],a) for a,b in rules):
                parts.append(line(pair,h+65,'#754b86'))
        parts.append('</svg><p>'+html.escape(row['id'])+'</p></section>')
    output.write_text('\n'.join(parts),encoding='utf-8')


def run(package: Path, answers: Path, model: Path, manifest: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    public, answer = read_json(package/'blank_answers.json'), read_json(answers)
    if validate(answer,public)['status']!='ready_to_score':
        raise ValueError('Review incomplete')
    provenance = read_json(package/'provenance.json')
    key_hash = sha256(package/'key_keep_closed.json')
    if key_hash!=provenance['key_sha256'] or hashlib.sha256((SCHEMA+key_hash).encode()).hexdigest()!=public['package_id']:
        raise ValueError('Package binding mismatch')
    key = read_json(package/'key_keep_closed.json')
    if [r['id'] for r in key]!=[r['id'] for r in answer['images']]:
        raise ValueError('Key identity mismatch')
    old_hashes = {r['image_sha256'] for r in read_json(manifest)['records']}
    if old_hashes & {r['source']['image_sha256'] for r in key}:
        raise ValueError('Historical dataset overlaps review images')
    groups = defaultdict(list)
    for entry,row in zip(key,answer['images']):
        groups[entry['source']['image_sha256']].append((entry,row))
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    network = LearnedPhaseProposer(model)
    rows, queue = [], []
    names = ['rule','cnn_raw','cnn_calibrated','bounded','average','union_proposals','guarded_union']
    for group in groups.values():
        if len(group)!=2:
            raise ValueError('Expected paired presentations')
        (entry,a),(_,b) = group
        source = entry['source']
        if a['frame_status']!='annotated' or b['frame_status']!='annotated':
            raise ValueError('This paired-object experiment requires two annotated presentations per original')
        path = package/'strips'/f"{a['id']}.png"
        if sha256(path)!=source['strip_sha256']:
            raise ValueError('Strip changed')
        gray = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        ref = reference_envelopes(*[[o['interval'] for o in r['objects'] if o['kind']=='complete'] for r in (a,b)])
        # Preserve other review categories as unresolved regions.
        ref['disputed'].extend(o['interval'] for r in (a,b) for o in r['objects'] if o['kind']!='complete')
        diagnostics = {}
        rules = calibrated_phase_intervals(gray,gray.shape[0]-1,intensity_scale=2.,diagnostics=diagnostics)
        if [list(v) for v in rules]!=source['algorithm_intervals']:
            raise ValueError('Frozen rule baseline differs; study calibration must be explicit')
        raw = network.predict(gray)
        # Study-specific fixed radiometric calibration, only after the original
        # raw noise/contrast gate. Float multiplication avoids uint8 overflow.
        calibrated = (network.predict(gray.astype(np.float32)*2.)
                      if diagnostics.get('raw_contrast_snr',0)>=12 and diagnostics.get('raw_contrast_span_gray',0)>=6 else [])
        fusion = fuse(gray,rules,calibrated)
        variants = dict(rule=rules,cnn_raw=raw,cnn_calibrated=calibrated,
                        **{n:fusion[n] for n in names[3:]})
        case = source['case_id']
        block = case.removeprefix('today_').rsplit('_',2)[0]
        scores = {n:evaluate(ref,v) for n,v in variants.items()}
        rows.append(dict(id=case,block=block,review_ids=[a['id'],b['id']],
                         reference=ref,variants=variants,scores=scores,diagnostics=diagnostics))
        if fusion['provisional_additions'] or fusion['disputed_rule_indices'] or ref['disputed']:
            queue.append(dict(id=case,strip=str(path),review_ids=[a['id'],b['id']],
                              provisional_cnn_additions=fusion['provisional_additions'],
                              rule_disagreement=fusion['disputed_rule_indices'],
                              human_disagreement=ref['disputed'],
                              suggested_action='Inspect original and adjacent frames; SAM prompts are proposals, never independent truth'))
    output.mkdir(parents=True)
    sensitivity={}
    for penalty in (10.,20.,40.):
        rescored=[dict(r,scores={n:evaluate(r['reference'],v,penalty) for n,v in r['variants'].items()}) for r in rows]
        sensitivity[str(penalty)] = dict(
            summaries={n:summarize([r['scores'][n] for r in rescored]) for n in names},
            blocked_selection=blocked_selection(rescored,names))
    write_json(output/'results.json',dict(schema='endpoint-fusion-lab-v1',
        answer_sha256=sha256(answers),model_sha256=sha256(model),manifest_sha256=sha256(manifest),
        runner_sha256=sha256(Path(__file__)),historical_exact_image_overlap=0,
        model_code_sha256=sha256(Path(__file__).resolve().parents[1]/'backend/vision/learned_phase.py'),
        summaries={n:summarize([r['scores'][n] for r in rows]) for n in names},
        blocked_selection=blocked_selection(rows,names),penalty_sensitivity=sensitivity,cases=rows,
        measurement_accepted=False,production_parameters_changed=False,
        caveat='Development comparison on correlated frames; repeat ranges are not truth/confidence intervals. Fixed loss penalty 20px is a ranking convention. Model provenance manifest is caller-supplied. SAM/DINO are not executed here.'))
    write_json(output/'review_queue.json',queue)
    write_comparison_page(package,rows,output/'comparison.html')
    print({n:summarize([r['scores'][n] for r in rows]) for n in names})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('package','answers','model','manifest','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    run(args.package,args.answers,args.model,args.manifest,args.output)
