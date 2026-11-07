"""Group-isolated local-texture ablation and disagreement review queue."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.rectified_roi import rectify_channel_frame
from tools.research_common import read_json,write_json,sha256,load_image,new_output
from tools.research_adaptation import classification_summary
from tools.research_refinement import class_scores
from tools.research_review_drafts import draft_script


def texture_features(strip:np.ndarray) -> np.ndarray:
    if strip.ndim!=2 or min(strip.shape)<2 or not np.isfinite(strip).all():
        raise ValueError('Finite grayscale strip required')
    x=cv2.resize(strip.astype(np.float32),(360,24))
    normalized=(x-x.mean())/max(float(x.std()),5.)
    features=[float(x.std())/255,float(np.percentile(x,95)-np.percentile(x,5))/255]
    for part in [normalized,*np.array_split(normalized,6,axis=1)]:
        upper=part[2:6].mean(axis=0);lower=part[18:22].mean(axis=0);middle=part[8:16].mean(axis=0)
        signals=[lower-upper,middle-(upper+lower)/2,np.abs(np.diff(part,axis=1)).ravel(),np.abs(np.diff(part,axis=0)).ravel()]
        for signal in signals:features.extend(np.percentile(signal,[10,25,50,75,90]).tolist())
    return np.asarray(features,np.float32)


def standardized(train:np.ndarray,query:np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    mean=train.mean(axis=0);scale=np.maximum(train.std(axis=0),.05)
    return (train-mean)/scale,(query-mean)/scale


def unit(x:np.ndarray) -> np.ndarray:
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-8)


def balanced_ridge(train:np.ndarray,labels:list[str],query:np.ndarray) -> tuple[list[str],np.ndarray]:
    """Fixed lambda=1, unit features, balanced total weight per class."""
    if len(train)!=len(labels) or not len(train) or not np.isfinite(train).all() or not np.isfinite(query).all():
        raise ValueError('Invalid training features')
    classes=sorted(set(labels));counts=Counter(labels)
    weights=np.array([len(labels)/(len(classes)*counts[label]) for label in labels])
    x=np.c_[unit(train),np.ones(len(train))];q=np.c_[unit(query),np.ones(len(query))]
    y=np.array([[float(label==c) for c in classes] for label in labels])
    sw=np.sqrt(weights)
    kernel=(x@x.T)*sw[:,None]*sw[None,:]
    coefficients=np.linalg.solve(kernel+np.eye(len(x)),y*sw[:,None])
    return classes,(q@x.T*sw[None,:])@coefficients


def predict(dino:np.ndarray,texture:np.ndarray,labels:list[str],qd:np.ndarray,qt:np.ndarray,method:str):
    if method=='dino_nearest':return class_scores(dino,labels,qd,'nearest')
    if method=='dino_ridge':return balanced_ridge(dino,labels,qd)
    tx,qx=standardized(texture,qt)
    if method=='texture_ridge':return balanced_ridge(tx,labels,qx)
    if method=='fusion_ridge':return balanced_ridge(np.c_[unit(dino),unit(tx)],labels,np.c_[unit(qd),unit(qx)])
    raise ValueError('Unknown method')


def run(root:Path,output:Path):
    source=root/'review_update_20261026';label_path=source/'merged_labels.json'
    data=read_json(label_path);ids=data['ids'];labels=data['labels']
    dino=np.load(source/'features.npz')['channel_global']
    records=read_json(root/'final_v2/inputs/visual_manifest.json')['records'];lookup={r['id']:r for r in records}
    if len(ids)!=len(dino) or len(ids)!=len(labels) or len({lookup[id]['sha256'] for id in ids})!=len(ids):
        raise ValueError('Feature alignment or duplicate source')
    descriptors={}
    for r in records:
        strip=rectify_channel_frame(load_image(r),r['walls'])
        if strip is not None:descriptors[r['id']]=texture_features(strip)
    if any(id not in descriptors for id in ids):raise ValueError('Missing labelled geometry')
    texture=np.stack([descriptors[id] for id in ids]);new_output(output)
    methods=['dino_nearest','dino_ridge','texture_ridge','fusion_ridge'];results={}
    for subset in ['all','without_source_exclusions']:
        indices=[i for i,id in enumerate(ids) if subset=='all' or not lookup[id].get('source_exclusion')]
        results[subset]={}
        for split in ['group','date']:
            groups=[lookup[id]['group'] if split=='group' else lookup[id]['group'].split('/')[0] for id in ids]
            results[subset][split]={}
            for method in methods:
                predictions=[];details=[]
                for i in indices:
                    train=[j for j in indices if groups[j]!=groups[i]]
                    classes,scores=predict(dino[train],texture[train],[labels[j] for j in train],dino[i:i+1],texture[i:i+1],method)
                    answer=classes[int(np.argmax(scores[0]))];predictions.append(answer)
                    details.append(dict(id=ids[i],actual=labels[i],predicted=answer,training_ids=[ids[j] for j in train]))
                results[subset][split][method]=dict(classification_summary([labels[i] for i in indices],predictions),rows=details)
    # New candidates ranked with transparent texture only; suggestions never become labels.
    queue_candidates=[];used={lookup[id]['sha256'] for id in ids};seen=set()
    for r in records:
        if r['role']!='candidate' or r.get('source_exclusion') or r['sha256'] in used|seen or r['id'] not in descriptors:continue
        seen.add(r['sha256']);train=[i for i,id in enumerate(ids) if lookup[id]['group']!=r['group']]
        tx,qx=standardized(texture[train],descriptors[r['id']][None])
        classes,scores=balanced_ridge(tx,[labels[i] for i in train],qx)
        if '液丝或间隙' not in classes:continue
        value=float(scores[0,classes.index('液丝或间隙')]);other=max(float(s) for c,s in zip(classes,scores[0]) if c!='液丝或间隙')
        queue_candidates.append(dict(id=r['id'],image=r['image'],sha256=r['sha256'],group=r['group'],priority=value-other))
    queue=[];counts=Counter()
    for r in sorted(queue_candidates,key=lambda r:r['priority'],reverse=True):
        if counts[r['group']]>=2:continue
        queue.append(r);counts[r['group']]+=1
        if len(queue)==12:break
    result=dict(results=results,queue=queue,label_sha256=sha256(label_path),features_sha256=sha256(source/'features.npz'),
        model=read_json(root/'adaptation_v1/visual/results.json')['model'],
        candidate_count=len(queue_candidates),production_authorized=False,
        protocol='Fixed ridge=1, class-balanced training weights, train-only standardization; development ablation on 36 reviewed images. No tuning on held outcomes.')
    write_json(output/'results.json',result);np.savez_compressed(output/'texture_features.npz',ids=np.array(ids),features=texture)
    cards=[]
    for r in queue:
        encoded=base64.b64encode(Path(r['image']).read_bytes()).decode()
        cards.append(f'<article><h2>{html.escape(r["id"])}</h2><img width="720" src="data:image/png;base64,{encoded}"><br><select data-id="{html.escape(r["id"])}"><option value="">未复核</option><option>完整滴可见</option><option>仅管道，无液滴</option><option>液丝或间隙</option><option>不确定</option></select></article>')
    page='<!doctype html><meta charset="utf-8"><title>局部特征重点样本</title><style>body{font:16px system-ui;margin:24px}img{max-width:100%}article{margin:24px 0}input,button,select{padding:8px}</style><h1>局部特征重点样本</h1><p>以下仅为待复核原图，选样分数不代表真实类别。确认完整滴存在时可选完整滴；无法判断可选不确定。</p><label>复核人<input id="reviewer"></label><button id="export">导出复核 JSON</button>'+''.join(cards)
    page+='<script>const source='+json.dumps(sha256(output/'results.json'))+''';document.getElementById('export').onclick=()=>{const reviewer=document.getElementById('reviewer').value.trim();if(!reviewer){alert('请填写复核人');return;}const rows=[...document.querySelectorAll('select[data-id]')].map(s=>({id:s.dataset.id,label:s.value||null,review_complete:!!s.value}));const u=URL.createObjectURL(new Blob([JSON.stringify({source_sha256:source,reviewer,rows},null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='visual_review_local.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};</script>'''+draft_script('visual')
    (output/'review.html').write_text(page,encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.root,a.output)
