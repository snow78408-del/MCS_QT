"""Predeclared offline visual ablations and forecast input stress tests."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.rectified_roi import rectify_channel_frame
from tools.research_common import read_json,write_json,sha256,new_output,load_image
from tools.research_visual import DinoFeatures
from tools.research_followup import group_nearest
from tools.research_forecast import ChronosForecast,predict_models,validate_dataset
from tools.evaluate_response_transfer import build_pairs,serial


def local_tiles(strip: np.ndarray) -> list[np.ndarray]:
    """Fixed six axial tiles preserve local shape better than a square full strip."""
    if strip.ndim != 2 or strip.shape[1] < 12:
        raise ValueError('Invalid channel strip')
    return list(np.array_split(strip,6,axis=1))


def classification_summary(labels: list[str], predicted: list[str | None]) -> dict:
    counts=Counter(zip(labels,predicted))
    recalls={label:sum(a==b==label for a,b in zip(labels,predicted))/labels.count(label) for label in set(labels)}
    return dict(correct=sum(a==b for a,b in zip(labels,predicted)),n=len(labels),
                macro_recall=float(np.mean(list(recalls.values()))),recalls=recalls,
                confusion=[dict(actual=a,predicted=b,n=n) for (a,b),n in counts.items()])


def visual(root: Path, model: Path, output: Path) -> dict:
    base=root/'final_v2';review_path=root/'user_reviews_20261025/visual_review_completed.json'
    review=read_json(review_path)
    if review['source_sha256']!=sha256(base/'visual/results.json'):
        raise ValueError('Review package mismatch')
    manifest=read_json(base/'inputs/visual_manifest.json')['records']
    if read_json(base/'visual/results.json')['source_manifest_sha256']!=sha256(base/'inputs/visual_manifest.json'):
        raise ValueError('Feature manifest mismatch')
    full=np.load(base/'visual/features.npz')['global_features']
    indices={r['id']:i for i,r in enumerate(manifest)}
    new_output(output)
    extractor=DinoFeatures(model)
    values={k:[] for k in ('full_global','channel_global','channel_patch_mean','tile_mean_max','intensity_profile')}
    labels=[];records=[];excluded=[];timings=[]
    for label in review['rows']:
        idx=indices[label['id']];r=manifest[idx]
        if not label['review_complete']:continue
        strip=rectify_channel_frame(load_image(r),r['walls'])
        if strip is None:
            excluded.append(dict(id=r['id'],reason='No registered strip'));continue
        start=time.perf_counter()
        global_,patch=extractor(strip)
        tiles=np.stack([extractor(t)[0] for t in local_tiles(strip)])
        # A transparent texture baseline; normalization is per image, no heldout fitting.
        resized=cv2.resize(strip.astype(np.float32),(120,24))
        profile=np.percentile(resized,[10,50,90],axis=0).ravel()
        profile=(profile-profile.mean())/max(float(profile.std()),5.)
        values['full_global'].append(full[idx]);values['channel_global'].append(global_)
        values['channel_patch_mean'].append(patch.mean(axis=0))
        values['tile_mean_max'].append(np.r_[tiles.mean(axis=0),tiles.max(axis=0)])
        values['intensity_profile'].append(profile)
        timings.append(time.perf_counter()-start)
        records.append(r);labels.append(label['label'])
    if len({r['sha256'] for r in records})!=len(records):
        raise ValueError('Duplicate reviewed image hashes')
    predictions={};results={}
    for split in ('group','date'):
        groups=[r['group'] if split=='group' else r['group'].split('/')[0] for r in records]
        results[split]={};predictions[split]={}
        for name,x in values.items():
            pred=group_nearest(x,groups,labels)
            results[split][name]=classification_summary(labels,pred);predictions[split][name]=pred
        majority=[]
        for i in range(len(labels)):
            others=[labels[j] for j in range(len(labels)) if groups[j]!=groups[i]]
            majority.append(Counter(others).most_common(1)[0][0] if others else None)
        results[split]['fold_majority']=classification_summary(labels,majority)
    report=dict(results=results,predictions=predictions,ids=[r['id'] for r in records],labels=labels,
                geometry_exclusions=[dict(id=r['id'],reason=r.get('source_exclusion')) for r in records if r.get('source_exclusion')],
                excluded=excluded,feature_seconds=timings,model=extractor.identity,review_sha256=sha256(review_path),
                limitation='24 selected historical labels; exploratory paired ablation, not independent population accuracy.',
                production_authorized=False)
    clean=[i for i,r in enumerate(records) if not r.get('source_exclusion')]
    report['without_source_exclusions']={}
    for split in ('group','date'):
        groups=[records[i]['group'] if split=='group' else records[i]['group'].split('/')[0] for i in clean]
        clean_labels=[labels[i] for i in clean]
        report['without_source_exclusions'][split]={name:classification_summary(clean_labels,
            group_nearest(np.asarray(features)[clean],groups,clean_labels)) for name,features in values.items()}
    np.savez_compressed(output/'features.npz',**{k:np.asarray(v) for k,v in values.items()})
    write_json(output/'results.json',report)
    return report


def perturbations(pre: np.ndarray) -> dict[str,np.ndarray]:
    variants={'nominal':pre.copy()}
    for sigma in (.5,2.):
        for seed in (11,29,47):
            noise=np.random.default_rng(seed).normal(0,sigma,len(pre))
            variants[f'noise_{sigma}px_seed{seed}']=np.maximum(.01,pre+noise)
    for name,indices in [('missing_middle',[10,11]),('missing_last',[-1]),('missing_last_two',[-2,-1])]:
        changed=pre.copy();changed[indices]=np.nan;variants[name]=changed
    variants['history_bias_plus_1px']=pre+1.
    return variants


def forecast_stress(training_path: Path, evaluation_path: Path, model: Path, output: Path) -> dict:
    data=read_json(training_path);evaluation=read_json(evaluation_path)
    validate_dataset(data);validate_dataset(evaluation)
    pairs,_=build_pairs(data['stages'],'main');held_pairs,excluded=build_pairs(evaluation['stages'],'main')
    pairs=[p for p in pairs if np.isclose(p['q0'][0],p['q1'][0]) and not np.isclose(p['q0'][1],p['q1'][1])]
    new_output(output)
    start=time.perf_counter();chronos=ChronosForecast(model);load_seconds=time.perf_counter()-start
    rows=[]
    for held in held_pairs:
        if not np.isclose(held['q0'][0],held['q1'][0]) or np.isclose(held['q0'][1],held['q1'][1]):continue
        training=[p for p in pairs if p['date']<held['date']]
        if not training:continue
        nominal={}
        for name,pre in perturbations(held['pre']).items():
            start=time.perf_counter()
            try:
                pred,meta,failures=predict_models(pre,held['q0'],held['q1'],training,chronos)
            except ValueError as error:
                rows.append(dict(group=held['group'],variant=name,pipeline_failure=str(error)));continue
            elapsed=time.perf_counter()-start
            if name=='nominal':nominal=pred
            frozen=dict(group=held['group'],variant=name,pre=serial(pre),predictions={k:serial(v) for k,v in pred.items()},
                        failures=failures,seconds_including_refit=elapsed,chronos_seconds=meta.get('chronos_seconds'),
                        training_ids=[p['uid'] for p in training])
            path=output/f'prediction_{len(rows):03d}.json';write_json(path,frozen)
            valid=np.isfinite(held['post'])
            for value in pred.values():valid &= np.isfinite(value)
            metrics={}
            for key,p in pred.items():
                delta=p[valid]-held['post'][valid]
                sensitivity=p-nominal[key]
                metrics[key]=dict(n=int(valid.sum()),rmse=float(np.sqrt(np.mean(delta**2))) if len(delta) else None,
                                  sensitivity_rmse=float(np.sqrt(np.mean(sensitivity**2))),
                                  max_prediction_change=float(np.max(np.abs(sensitivity))))
            rows.append(dict(frozen,metrics=metrics,prediction_sha256=sha256(path)))
    result=dict(rows=rows,excluded=excluded,training_sha256=sha256(training_path),evaluation_sha256=sha256(evaluation_path),
                model=chronos.identity,model_load_seconds=load_seconds,production_authorized=False,
                limitation='Synthetic history-measurement stress on two historical blocks; unchanged future labels. Not new physical experiments or causal robustness proof.')
    write_json(output/'results.json',result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('visual');a.add_argument('--root',type=Path,required=True)
    b=sub.add_parser('forecast');b.add_argument('--training',type=Path,required=True);b.add_argument('--evaluation',type=Path,required=True)
    for parser in (a,b):
        parser.add_argument('--model',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.action=='visual':visual(args.root,args.model,args.output)
    else:forecast_stress(args.training,args.evaluation,args.model,args.output)
