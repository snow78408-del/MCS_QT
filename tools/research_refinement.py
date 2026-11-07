"""Fixed class-balanced visual baselines and causal forecast preprocessing trials."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import html
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.rectified_roi import rectify_channel_frame
from tools.research_common import load_image,new_output,read_json,write_json,sha256
from tools.research_visual import DinoFeatures,unit_rows
from tools.research_adaptation import classification_summary,perturbations
from tools.research_forecast import ChronosForecast,predict_models,validate_dataset
from tools.evaluate_response_transfer import build_pairs,baseline,serial,TIMES,forecast as basic_forecast
from tools.research_review_drafts import draft_script


def class_scores(train: np.ndarray, labels: list[str], query: np.ndarray, method: str) -> tuple[list[str],np.ndarray]:
    x=unit_rows(train);q=unit_rows(query)
    classes=sorted(set(labels))
    scores=[]
    for label in classes:
        subset=x[np.array(labels)==label]
        if method=='nearest':scores.append((q@subset.T).max(axis=1))
        elif method=='prototype':scores.append((q@unit_rows(subset.mean(axis=0,keepdims=True)).T)[:,0])
        else:raise ValueError('Unknown classifier')
    return classes,np.stack(scores,axis=1)


def trailing_median(pre: np.ndarray) -> np.ndarray:
    """Past-only three-bin median; never fill a missing observation."""
    result=np.asarray(pre,float).copy()
    if result.shape!=(30,):raise ValueError('Expected 30 time bins')
    for i in range(len(pre)):
        if not np.isfinite(pre[i]):continue
        window=pre[max(0,i-2):i+1]
        window=window[np.isfinite(window)]
        if len(window)>=2:result[i]=np.median(window)
    return result


def robust_damped_trend(pre: np.ndarray) -> np.ndarray:
    base=baseline(pre)
    y=np.log(pre[-6:]/base);t=TIMES[-6:]-300
    good=np.isfinite(y)
    slopes=[(y[j]-y[i])/(t[j]-t[i]) for i in range(6) for j in range(i+1,6) if good[i] and good[j]]
    slope=float(np.median(slopes));intercept=float(np.median(y[good]-slope*t[good]))
    return base*np.exp(intercept+slope*60*(1-np.exp(-TIMES/60)))


def visual(root:Path,model:Path,output:Path):
    previous=root/'adaptation_v1/visual';result=read_json(previous/'results.json')
    features=np.load(previous/'features.npz')['channel_global']
    records=read_json(root/'final_v2/inputs/visual_manifest.json')['records'];lookup={r['id']:r for r in records}
    ids=result['ids'];labels=result['labels'];new_output(output)
    runs={}
    for split in ['group','date']:
        groups=[lookup[id]['group'] if split=='group' else lookup[id]['group'].split('/')[0] for id in ids]
        runs[split]={}
        for method,margin in [('nearest',0.),('prototype',0.),('prototype',.03)]:
            predicted=[];details=[]
            for i in range(len(ids)):
                train=[j for j in range(len(ids)) if groups[j]!=groups[i]]
                classes,scores=class_scores(features[train],[labels[j] for j in train],features[i:i+1],method)
                order=np.argsort(scores[0]);gap=float(scores[0,order[-1]]-scores[0,order[-2]]) if len(order)>1 else 0.
                answer=classes[order[-1]] if gap>=margin else None
                predicted.append(answer);details.append(dict(id=ids[i],predicted=answer,gap=gap))
            summary=classification_summary(labels,predicted);answered=sum(p is not None for p in predicted)
            summary.update(coverage=answered/len(ids),answered_accuracy=sum(a==b for a,b in zip(labels,predicted))/answered if answered else None,rows=details)
            runs[split][f'{method}_margin_{margin}']=summary
    # Minority-targeted discovery only, never conversion of suggestions into labels.
    reviewed_hashes={lookup[id]['sha256'] for id in ids};seen=set();candidates=[]
    extractor=DinoFeatures(model)
    if extractor.identity!=result['model']:raise ValueError('DINO model differs from cached reviewed features')
    for r in records:
        if r['role']!='candidate' or r['sha256'] in reviewed_hashes or r['sha256'] in seen or r.get('source_exclusion'):continue
        seen.add(r['sha256']);strip=rectify_channel_frame(load_image(r),r['walls'])
        if strip is None:continue
        f,_=extractor(strip)
        eligible=[i for i,id in enumerate(ids) if lookup[id]['group']!=r['group']]
        classes,scores=class_scores(features[eligible],[labels[i] for i in eligible],f[None],'prototype')
        if '液丝或间隙' not in classes:continue
        minority=float(scores[0,classes.index('液丝或间隙')]);major=max(float(s) for c,s in zip(classes,scores[0]) if c!='液丝或间隙')
        candidates.append(dict(id=r['id'],image=r['image'],sha256=r['sha256'],group=r['group'],priority=minority-major))
    queue=[];counts=Counter()
    for r in sorted(candidates,key=lambda r:r['priority'],reverse=True):
        if counts[r['group']]>=2:continue
        queue.append(r);counts[r['group']]+=1
        if len(queue)==12:break
    payload=dict(runs=runs,queue=queue,candidate_count=len(candidates),review_source_sha256=sha256(previous/'results.json'),
                 features_sha256=sha256(previous/'features.npz'),model=extractor.identity,production_authorized=False,
                 source_exclusions=[dict(id=id,reason=lookup[id]['source_exclusion']) for id in ids if lookup[id].get('source_exclusion')],
                 limitation='Exploratory reuse of 24 labels; minority-targeted queue is NOT a label or calibrated probability.')
    write_json(output/'results.json',payload)
    cards=[]
    for r in queue:
        encoded=base64.b64encode(Path(r['image']).read_bytes()).decode()
        cards.append(f'<article><h2>{html.escape(r["id"])}</h2><img width="720" src="data:image/png;base64,{encoded}"><br><select data-id="{html.escape(r["id"])}"><option value="">未复核</option><option>完整滴可见</option><option>仅管道，无液滴</option><option>液丝或间隙</option><option>不确定</option></select></article>')
    page='<!doctype html><meta charset="utf-8"><title>液丝与间隙重点复核</title><style>body{font:16px system-ui;margin:24px}article{margin:24px 0}img{max-width:100%}select,input,button{padding:8px}</style><h1>液丝与间隙重点复核</h1><p>按模型相似度选样，不代表已识别为液丝。请按原图判断；不确定可保留。</p><label>复核人<input id="reviewer"></label><button id="export">导出复核 JSON</button>'+''.join(cards)
    page+='<script>const source='+json.dumps(sha256(output/'results.json'))+''';document.getElementById('export').onclick=()=>{const reviewer=document.getElementById('reviewer').value.trim();if(!reviewer){alert('请填写复核人');return;}const rows=[...document.querySelectorAll('select[data-id]')].map(s=>({id:s.dataset.id,label:s.value||null,review_complete:!!s.value}));const u=URL.createObjectURL(new Blob([JSON.stringify({source_sha256:source,reviewer,rows},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='visual_review_next.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};</script>'''+draft_script('visual')
    (output/'review.html').write_text(page,encoding='utf-8')


def forecast(training_path:Path,evaluation_path:Path,model:Path,output:Path):
    data=read_json(training_path);evaluation=read_json(evaluation_path)
    validate_dataset(data);validate_dataset(evaluation)
    pairs,_=build_pairs(data['stages'],'main');held,excluded=build_pairs(evaluation['stages'],'main')
    pairs=[p for p in pairs if np.isclose(p['q0'][0],p['q1'][0]) and not np.isclose(p['q0'][1],p['q1'][1])]
    new_output(output);chronos=ChronosForecast(model);rows=[]
    for h in held:
        train=[p for p in pairs if p['date']<h['date']]
        if not train or not np.isclose(h['q0'][0],h['q1'][0]) or np.isclose(h['q0'][1],h['q1'][1]):continue
        for variant,pre in perturbations(h['pre']).items():
            predictions={};failures={}
            for treatment,context in [('raw',pre),('median3',trailing_median(pre))]:
                pred,_,failed=predict_models(context,h['q0'],h['q1'],train,chronos)
                predictions.update({treatment+'_'+k:v for k,v in pred.items()})
                failures.update({treatment+'_'+k:v for k,v in failed.items()})
            predictions['robust_damped']=robust_damped_trend(pre)
            predictions['ols_damped']=basic_forecast(pre,h['q0'],h['q1'])['damped_trend']
            frozen=dict(group=h['group'],variant=variant,training_ids=[p['uid'] for p in train],predictions={k:serial(v) for k,v in predictions.items()},failures=failures)
            path=output/f'prediction_{len(rows):03d}.json';write_json(path,frozen)
            valid=np.isfinite(h['post'])
            for p in predictions.values():valid &= np.isfinite(p)
            metrics={k:dict(n=int(valid.sum()),rmse=float(np.sqrt(np.mean((p[valid]-h['post'][valid])**2)))) for k,p in predictions.items()}
            rows.append(dict(group=h['group'],variant=variant,metrics=metrics,failures=failures,prediction_sha256=sha256(path)))
    write_json(output/'results.json',dict(rows=rows,excluded=excluded,training_sha256=sha256(training_path),evaluation_sha256=sha256(evaluation_path),production_authorized=False,
        protocol='Fixed causal trailing median3 preserving missing bins; same prior-date fits, no heldout tuning. Robust pairwise-median slope with fixed 60-second damping. Synthetic history stress, not independent experiments.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    v=sub.add_parser('visual');v.add_argument('--root',type=Path,required=True)
    f=sub.add_parser('forecast');f.add_argument('--training',type=Path,required=True);f.add_argument('--evaluation',type=Path,required=True)
    for parser in (v,f):
        parser.add_argument('--model',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.action=='visual':visual(a.root,a.model,a.output)
    else:forecast(a.training,a.evaluation,a.model,a.output)
