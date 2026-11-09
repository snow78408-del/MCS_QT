"""Rebuild admitted historical dynamics and validate a conditional unit adapter."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.pid_control.historical_adapter import HistoricalResponseAdapter, MeasurementAnchor
from backend.vision.rectified_roi import wall_line_quad
from tools.full_vision_replay import read,write,sha
from tools.evaluate_response_transfer import build_pairs
from tools.post_pump_unified_model import fit,plan,steady_rows


def support_points(model,pairs):
    used=set(model['training_ids'])
    return np.unique(np.array([q for p in pairs if p['uid'] in used for q in (p['q0'],p['q1'])]),axis=0)


def scale_for(walls):
    quad,width,_=wall_line_quad(720,540,walls)
    span=(np.linalg.norm(quad[3]-quad[0])+np.linalg.norm(quad[2]-quad[1]))/2
    ratio=(np.linalg.norm(quad[1]-quad[0])+np.linalg.norm(quad[2]-quad[3]))/2/(width-1)
    return float(50/span*ratio)


def run(args):
    if args.output.exists():raise ValueError('Refusing overwrite')
    audit_path=args.root/'mpc_historical_validation_20261107_v2/results.json'
    audit=read(audit_path)
    dataset=next(Path(p) for p in audit['source_sha256'] if p.endswith('dataset.json'))
    if sha(dataset)!=audit['source_sha256'][str(dataset)]:raise ValueError('Dataset changed')
    allowed={x['uid'] for x in audit['source_checks']}
    stages=[s for s in read(dataset)['stages'] if s['uid'] in allowed]
    pairs,excluded=build_pairs(stages,'main')
    forbidden={r['uid'] for r in audit['pair_exclusions']}
    pairs=[p for p in pairs if p['uid'] not in forbidden]
    old_path=args.root/'post_pump_selected_model_20261101_v2/package.json'
    old_package=read(old_path)
    old=old_package['dynamic']['curved_ratio_total']
    stale=sorted(set(old['training_ids'])&forbidden)
    stale_steady=sorted(set(old_package['steady'][old_package['selected_steady_model']]['training_ids'])&forbidden)
    model=fit(pairs,quadratic=True,dynamic=True)
    steady_pairs,_=steady_rows(stages,'main')
    steady_pairs=[p for p in steady_pairs if p['uid'] not in forbidden]
    steady_model=fit(steady_pairs,quadratic=True,dynamic=False)
    assert not set(model['training_ids'])&forbidden
    points=support_points(model,pairs)
    adapter=HistoricalResponseAdapter(model,points,'conditional_manual_anchor_transfer_v1')
    # Existing manual anchor is held as current-domain evidence, NOT promoted
    # to a validated measurement definition or a steady-state qualification.
    replay=args.root/'full_vision_replay_20261107_v3'
    key=next(k for k in read(replay/'review/key_keep_closed.json') if k['id']=='F057')['source']
    label=next(a for a in read(replay/'answers7_intake_v1/confirmed_answers.json')['images'] if a['id']=='F057')
    length=float(np.median([o['interval'][1]-o['interval'][0] for o in label['objects'] if o['kind']=='complete']))
    anchor=MeasurementAnchor(50.,20.,length,scale_for(key['walls']),50.,50.,adapter.domain,
        'F057 manual endpoints; 50x50um declared; historical-to-current gain transfer unvalidated')
    proposals=[adapter.suggest_target(anchor,t) for t in (72.5,75.5,77.5)]
    local=adapter.local_mapping(anchor)
    steady_points=support_points(steady_model,steady_pairs)
    steady_adapter=HistoricalResponseAdapter(steady_model,steady_points,adapter.domain)
    steady_proposals=[steady_adapter.suggest_target(anchor,t) for t in (72.5,75.5,77.5)]
    by_uid={s['uid']:s for s in stages}
    validation=[];rejected=[]
    for fold in audit['date_models']:
        historical=fold['model'];train_dates=fold['training_dates'];date=fold['evaluation_date']
        if not all(d<date for d in train_dates):raise ValueError('Noncausal validation fold')
        if set(historical['training_ids'])&forbidden:raise ValueError('Excluded pair in validation model')
        # Reuse the original earlier-date coefficients, not a full-data refit
        # scored on its own training curves.
        supported=support_points(historical,pairs)
        if len(supported)<2:continue
        fold_adapter=HistoricalResponseAdapter(historical,supported,'historical_candidate_v1')
        for p in [p for p in pairs if p['date']==date]:
            before,after=[by_uid[u] for u in p['uid'].split('->')]
            if before['walls']!=after['walls']:
                rejected.append(dict(uid=p['uid'],reason='cross-step_geometry_changed'));continue
            if not fold_adapter.supports(p['q0']) or not fold_adapter.supports(p['q1']):
                rejected.append(dict(uid=p['uid'],reason='outside_earlier_training_joint_support'));continue
            a=MeasurementAnchor(*p['q0'],float(p['base']),scale_for(after['walls']),50.,50.,
                fold_adapter.domain,p['uid'])
            expected=plan(historical,p)
            for i,t in enumerate(np.arange(5.,300.,10.)):
                predicted=fold_adapter.predict(a,p['q1'],float(t))
                if abs(expected[i]-predicted['predicted_length_px'])>1e-8:raise ValueError('Adapter changes historical prediction')
                if not np.isfinite(p['post'][i]):continue
                try:truth=a.diameter(float(p['post'][i]))
                except ValueError:
                    rejected.append(dict(uid=p['uid'],time_s=float(t),reason='insufficient_filled_volume'));continue
                validation.append(dict(uid=p['uid'],date=date,time_s=float(t),training_dates=train_dates,
                    predicted_px=predicted['predicted_length_px'],observed_px=float(p['post'][i]),
                    predicted_conditional_um=predicted['conditional_diameter_um'],observed_conditional_um=truth,
                    error_px=float(predicted['predicted_length_px']-p['post'][i]),
                    error_conditional_um=float(predicted['conditional_diameter_um']-truth)))
    args.output.mkdir(parents=True)
    write(args.output/'adapted_model.json',dict(schema='historical-unit-adapter-v1',model=model,
        support_points=points.tolist(),local_mapping=local,target_proposals=proposals,
        steady_model=steady_model,steady_support_points=steady_points.tolist(),
        steady_target_proposals=steady_proposals,steady_local_mapping=steady_adapter.local_mapping(anchor),
        anchor=dict(q1=50,q2=20,length_px=length,axial_um_per_px=anchor.axial_um_per_px,
            conditional_diameter_um=anchor.diameter(length),source_image_sha256=key['image_sha256'],
            steady_state_verified=False),
        removed_dynamic_training_ids=stale,legacy_steady_training_conflicts=stale_steady,
        original_model_sha256=sha(old_path),audit_sha256=sha(audit_path),
        measurement_definition_transfer_validated=False,physical_scale_verified=False,validated_for_mpc=False,
        control_authorized=False,requires=['current-domain gain validation','accepted scale/geometry','independent deployment validation'],
        note='Old model form retained and clean data reused; conditional dimensional interface and local MPC mapping, never a PlantCalibrationRecord.'))
    errors=np.array([r['error_conditional_um'] for r in validation])
    write(args.output/'validation.json',dict(records=validation,rejected=rejected,
        response_blocks=len({r['uid'] for r in validation}),points=len(validation),
        conditional_rmse_um=float(np.sqrt(np.mean(errors**2))) if len(errors) else None,
        conditional_mae_um=float(np.mean(abs(errors))) if len(errors) else None,
        pixel_prediction_parity_tolerance=1e-8,physical_accuracy_verified=False,
        note='Earlier-date heldout original candidate labels; 50x50um assumed per-source geometry. Open-loop predictions; not manual truth or real closed-loop accuracy.'))
    print('Rebuilt',len(pairs),'pairs; dynamic excluded IDs:',stale,'legacy steady conflicts:',stale_steady,flush=True)
    print('Anchor conditional D',anchor.diameter(length),'proposals',proposals,flush=True)
    print('Historical held-date adapter parity',len(validation),'samples',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
