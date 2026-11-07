"""Offline follow-up of reviewed visual features and frozen forecast errors."""
from __future__ import annotations

import argparse
from collections import Counter
import html
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.research_common import read_json,write_json,sha256,new_output


def group_nearest(features, groups, labels):
    x=np.asarray(features,float)
    x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
    predictions=[]
    for i in range(len(x)):
        available=[j for j in range(len(x)) if groups[j]!=groups[i]]
        predictions.append(labels[max(available,key=lambda j:float(x[i]@x[j]))] if available else None)
    return predictions


def horizon_errors(actual,predictions):
    actual=np.asarray(actual,float)
    arrays={k:np.asarray(v,float) for k,v in predictions.items()}
    valid=np.isfinite(actual)
    for p in arrays.values():valid &= np.isfinite(p)
    result={}
    for name,p in arrays.items():
        result[name]={}
        for title,start,end in [('early',0,10),('middle',10,20),('late',20,30)]:
            selected=valid.copy();selected[:start]=False;selected[end:]=False
            delta=p[selected]-actual[selected]
            result[name][title]=dict(n=len(delta),rmse=float(np.sqrt(np.mean(delta**2))) if len(delta) else None,
                                    bias=float(np.mean(delta)) if len(delta) else None)
    return result


def run(root:Path,output:Path):
    new_output(output)
    base=root/'final_v2'
    review=read_json(root/'user_reviews_20261025/visual_review_completed.json')
    assert review['source_sha256']==sha256(base/'visual/results.json')
    manifest=read_json(base/'inputs/visual_manifest.json')['records']
    features=np.load(base/'visual/features.npz')['global_features']
    index={r['id']:i for i,r in enumerate(manifest)}
    labels=[r['label'] for r in review['rows']]
    ids=[index[r['id']] for r in review['rows']]
    groups=[manifest[i]['group'] for i in ids]
    pred=group_nearest(features[ids],groups,labels)
    confusion=Counter((a,b) for a,b in zip(labels,pred))
    visual=dict(n=len(labels),counts=dict(Counter(labels)),group_heldout_correct=sum(a==b for a,b in zip(labels,pred)),
                confusion=[dict(actual=a,predicted=b,n=n) for (a,b),n in confusion.items()],
                rows=[dict(id=r['id'],actual=a,predicted=b) for r,a,b in zip(review['rows'],labels,pred)],
                limitation='Selected review sample, group holdout with shared dates; no population accuracy claim.')
    x=features/np.maximum(np.linalg.norm(features,axis=1,keepdims=True),1e-12)
    used={manifest[i]['sha256'] for i in ids}; candidates=[]
    for i,r in enumerate(manifest):
        if r['role']!='candidate' or r['sha256'] in used:continue
        allowed=[j for j in ids if manifest[j]['group']!=r['group']]
        if not allowed:continue
        scores=sorted([(float(x[i]@x[j]),labels[ids.index(j)]) for j in allowed],reverse=True)
        other=next((s for s,label in scores if label!=scores[0][1]),-1.)
        candidates.append(dict(id=r['id'],image=r['image'],sha256=r['sha256'],group=r['group'],margin=scores[0][0]-other,
                               suggested_label=scores[0][1],source_exclusion=r.get('source_exclusion')))
    queue=[];seen=set();group_counts=Counter()
    for r in sorted(candidates,key=lambda r:r['margin']):
        if r['sha256'] in seen or group_counts[r['group']]>=2:continue
        queue.append(r);seen.add(r['sha256']);group_counts[r['group']]+=1
        if len(queue)==12:break
    write_json(output/'visual_analysis.json',visual);write_json(output/'next_review_queue.json',dict(rows=queue,human_labels=False))
    cards=['<!doctype html><meta charset="utf-8"><h1>下一批待复核样本</h1><p>按跨组类别相似度接近程度选取，以下建议不是人工标签。</p>']
    import base64
    for r in queue:
        encoded=base64.b64encode(Path(r['image']).read_bytes()).decode()
        cards.append(f"<h2>{html.escape(r['id'])}</h2><p>建议：{html.escape(r['suggested_label'])}</p><img width='720' src='data:image/png;base64,{encoded}'>")
    (output/'next_review.html').write_text(''.join(cards),encoding='utf-8')
    forecasts={}
    for name in ['forecast_1hz','forecast_primary5hz']:
        result=read_json(base/name/'results.json')
        forecasts[name]=dict(source_sha256=sha256(base/name/'results.json'),excluded=result['evaluation_exclusions'],records=[])
        for row in result['records']:
            forecasts[name]['records'].append(dict(group=row['group'],errors=horizon_errors(row['actual'],row['predictions']),
                timing={k:v for k,v in row['models'].items() if 'second' in k},failures=row['failures']))
    write_json(output/'forecast_diagnostics.json',forecasts)
    return visual,forecasts


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.root,a.output)
