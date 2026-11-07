"""Offline static predictions sealed before either Q1 validation round."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.analyze_q2_v2 import ROOT, sha256
from tools.q2_prediction_gate import object_hash, json_bytes

KINDS = ('constant','linear','bilinear')


def features(q1: float, q2: float, kind: str) -> list:
    x,y=(q1-67.5)/7.5,(q2-22.5)/2.5
    return [1.] if kind=='constant' else [1.,x,y] if kind=='linear' else [1.,x,y,x*y]


def fit(rows: list, kind: str) -> list:
    return np.linalg.lstsq([features(r['q1'],r['q2'],kind) for r in rows],
                           [r['center'] for r in rows],rcond=None)[0].tolist()


def predict(coef: list, kind: str, q1: float, q2: float) -> float:
    return float(np.dot(features(q1,q2,kind),coef))


def freeze(analysis: Path, plan_path: Path, output: Path) -> None:
    if output.exists():raise ValueError('Refusing overwrite')
    seal=json.loads((analysis/'seal.json').read_text(encoding='utf-8'))
    if not all(sha256(analysis/k)==v for k,v in seal.items()):raise ValueError('Analysis changed')
    contract=json.loads((analysis/'data_contract.json').read_text(encoding='utf-8'))
    if not all(sha256(ROOT/k)==v for k,v in contract['measurement_source_hashes'].items()):raise ValueError('Measurement source changed')
    initial=json.loads((analysis/'initial_review.json').read_text(encoding='utf-8'))
    plan=json.loads(plan_path.read_text(encoding='utf-8'))
    frames=[json.loads(x) for x in (analysis/'replay_5hz.ndjson').read_text(encoding='utf-8').splitlines()]
    rows=[]
    for stage in initial['stages']:
        center=stage['windows']['tail']['center_px']
        if center is None:raise ValueError('Insufficient training tail coverage')
        subset=[r for r in frames if r['block']==stage['round'] and r['stage']==stage['stage'] and 180<=r['elapsed_s']<300]
        rows.append(dict(block=stage['round'],stage=stage['stage'],q1=subset[0]['q1_command_ul_min'],q2=subset[0]['q2_command_ul_min'],center=center))
    if len(rows)!=12 or len({r['block'] for r in rows})!=6:raise ValueError('Six complete training rounds required')
    scores={}
    for kind in KINDS:
        errors=[]
        for block in {r['block'] for r in rows}:
            coef=fit([r for r in rows if r['block']!=block],kind)
            errors.extend(predict(coef,kind,r['q1'],r['q2'])-r['center'] for r in rows if r['block']==block)
        scores[kind]=float(np.mean(np.abs(errors)))
    primary=min(KINDS,key=lambda k:scores[k])
    models={k:fit(rows,k) for k in KINDS}
    predictions={}
    for q in (65.,70.):
        by_model={}
        for kind in KINDS:
            residuals=[];weights=[]
            for row in rows:
                selected=[r for r in frames if r['block']==row['block'] and r['stage']==row['stage'] and 180<=r['elapsed_s']<300 and r['candidate_lengths_strip_px']]
                base=predict(models[kind],kind,row['q1'],row['q2'])
                for frame in selected:
                    values=frame['candidate_lengths_strip_px']
                    residuals.extend(v-base for v in values)
                    weights.extend([1/len(rows)/len(selected)/len(values)]*len(values))
            center=predict(models[kind],kind,q,22.5)
            values=np.array(residuals)+center;w=np.array(weights);w/=w.sum()
            order=np.argsort(values);values=values[order];w=w[order]
            band=initial['target_band_px']
            by_model[kind]=dict(center_px=center,support_px=values.tolist(),mass=w.tolist(),
                interval90_px=np.interp([.05,.95],np.cumsum(w),values).tolist(),
                target_probability=float(w[(values>=band[0])&(values<=band[1])].sum()) if band else None)
        predictions[str(q)]=by_model
    source_files=set(contract['measurement_source_hashes']) | {'tools/analyze_q2_v2.py','tools/q1_static_prediction.py','tools/q2_capture_gates.py','tools/run_q2_lab_capture.py','tools/run_a_first_three.py','tools/run_q1_response.py'}
    bundle=dict(schema='q1-static-validation-v1',chip_id=plan['apparatus']['chip_id'],
        camera={k:plan['capture_plan'][k] for k in ('requested_fps','requested_exposure_us','requested_gain')},
        camera_id=plan['apparatus']['camera_unique_id'],reference_sha256=sha256(Path(plan['geometry_reference_image'])),walls_sha256=object_hash(plan['reference_walls']),
        training=contract['captures'],training_tail_centers=rows,analysis_seal_sha256=sha256(analysis/'seal.json'),
        source_hashes={name:sha256(ROOT/name) for name in source_files},primary_model=primary,models=models,
        round_holdout_mae_px=scores,target_band_px=initial['target_band_px'],predictions=predictions,
        distribution_method='equal round/stage/detected-frame/candidate empirical additive residual distribution',
        cdf_scoring_grid_px=np.arange(30,150.25,.25).tolist(),
        independent_endpoint_review_complete=False,human_review_deferred_by_user=True,
        limitation='Geometry sensitive;Q2 effect confounded with refill round;additive residual transport assumed;no physical diameter or control qualification',
        data_read_policy='Only six training captures;no validation sizes or recent-size anchor',
        primary_selection='Whole-round leave-one-out center MAE;ties prefer constant then linear then bilinear',
        measurement_accepted=False)
    with output.open('xb') as stream:stream.write(json_bytes(bundle))
    print(json.dumps(dict(path=str(output),sha256=sha256(output),primary_model=primary,round_holdout_mae_px=scores)))


def load(plan: dict) -> tuple[bytes,dict]:
    config=plan['stage_gates']['prediction'];path=Path(config['bundle_path'])
    if sha256(path)!=config['bundle_sha256']:raise ValueError('Static bundle hash mismatch')
    blob=path.read_bytes();bundle=json.loads(blob)
    if bundle['schema']!='q1-static-validation-v1':raise ValueError('Unsupported static schema')
    if plan['apparatus']['chip_id']!=bundle['chip_id'] or plan['apparatus']['camera_unique_id']!=bundle['camera_id']:raise ValueError('Static chip/camera mismatch')
    if any(plan['capture_plan'][k]!=v for k,v in bundle['camera'].items()):raise ValueError('Static camera setting mismatch')
    if sha256(Path(plan['geometry_reference_image']))!=bundle['reference_sha256'] or object_hash(plan['reference_walls'])!=bundle['walls_sha256']:raise ValueError('Static geometry mismatch')
    if not all(sha256(ROOT/k)==v for k,v in bundle['source_hashes'].items()):raise ValueError('Static source changed')
    from tools.run_q2_lab_capture import BLOCKS
    stages=BLOCKS[plan['flow_plan']['campaign_profile']]
    if sorted((s['q1_ul_min'],s['q2_ul_min']) for s in stages)!=[(65.,22.5),(70.,22.5)]:raise ValueError('Static validation flows mismatch')
    for item in bundle['training']:
        if plan['session_id']==item['session_id']:raise ValueError('Training/validation identity overlap')
    return blob,bundle


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--analysis',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();freeze(a.analysis,a.plan,a.output)
