"""Fixed-budget cross-block adaptation; never train a fold on its test images."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.learned_phase import LearnedPhaseProposer, normalized_strip
from tools.analyze_q2_v2 import read_json, write_json, sha256
from tools.endpoint_fusion_lab import evaluate, fuse, summarize, write_comparison_page


def uncertain_targets(reference: dict, gray: np.ndarray) -> tuple[np.ndarray,np.ndarray]:
    """Supervise repeat-agreed interior and observed carrier; ignore boundaries."""
    h,w=gray.shape
    x=np.linspace(0,w-1,720)
    y=np.zeros(720,np.float32)
    mask=np.zeros(720,np.float32)
    refs=sorted(reference['envelopes'],key=lambda r:r['mean'][0])
    upper=gray[max(1,int(h*.08)):int(h*.25)].mean(axis=0)
    lower=gray[int(h*.76):int(h*.94)].mean(axis=0)
    carrier=np.interp(x,np.arange(w),lower-upper)<-2.5
    for a,b in zip(refs,refs[1:]):
        known=(x>a['high'][1]+2)&(x<b['low'][0]-2)&carrier
        mask[known]=.5
    for ref in refs:
        core=(x>ref['high'][0]+2)&(x<ref['low'][1]-2)
        y[core]=1;mask[core]=1
    for a,b in reference['disputed']:
        mask[(x>=a-2)&(x<=b+2)]=0
    return y,mask


def fold_indices(rows: list, heldout: str) -> tuple[list,list]:
    train=[i for i,r in enumerate(rows) if r['block']!=heldout]
    test=[i for i,r in enumerate(rows) if r['block']==heldout]
    if not train or not test:
        raise ValueError('Empty fold')
    if {rows[i]['id'] for i in train}&{rows[i]['id'] for i in test}:
        raise ValueError('Fold identity overlap')
    return train,test


def run(study: Path, package: Path, dataset: Path, output: Path) -> None:
    import torch
    import torch.nn.functional as F
    if output.exists():
        raise ValueError('Refusing overwrite')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    report=read_json(study/'results.json'); rows=report['cases']
    model=dataset/'learned_phase.pt'
    if sha256(model)!=report['model_sha256'] or sha256(dataset/'dataset_manifest.json')!=report['manifest_sha256']:
        raise ValueError('Model provenance mismatch')
    key={r['id']:r['source'] for r in read_json(package/'key_keep_closed.json')}
    images=[]
    for row in rows:
        id=row['review_ids'][0]; path=package/'strips'/f'{id}.png'
        if sha256(path)!=key[id]['strip_sha256']:
            raise ValueError('Image changed')
        images.append(cv2.imread(str(path),0))
    targets=[uncertain_targets(r['reference'],im) for r,im in zip(rows,images)]
    # Match the fixed radiometric calibration used by predict, including the
    # normalization variance floor; raw and scaled tensors need not coincide.
    x=torch.from_numpy(np.stack([normalized_strip(im.astype(np.float32)*2.) for im in images]))
    y=torch.from_numpy(np.stack([v[0] for v in targets]))
    mask=torch.from_numpy(np.stack([v[1] for v in targets]))
    old=read_json(dataset/'dataset_manifest.json')['records']
    old_indices=[i for i,r in enumerate(old) if r['split']=='train']
    with np.load(dataset/'dataset.npz',allow_pickle=False) as data:
        ox,oy,om=[torch.from_numpy(data[k][old_indices].copy()) for k in ('x','body','mask')]
    output.mkdir(parents=True)
    config=dict(epochs=30,lr=.0001,seed=20261028,batch=6,rehearsal_weight=.5,
                boundary_ignore_px=2,probability_threshold='frozen checkpoint',
                selection='fixed budget, no test-label early stopping',production_authorized=False)
    write_json(output/'frozen_protocol.json',config)
    base=LearnedPhaseProposer(model)
    initial=deepcopy(base._network.state_dict())
    all_rows=[]; folds=[]
    def masked_loss(logits, labels, weights):
        return (F.binary_cross_entropy_with_logits(logits[:,0],labels,reduction='none')*weights).sum()/weights.sum().clamp(min=1)
    for block in sorted({r['block'] for r in rows})+['all_reviewed']:
        train,test=(list(range(len(rows))),[]) if block=='all_reviewed' else fold_indices(rows,block)
        torch.manual_seed(config['seed']); rng=np.random.default_rng(config['seed'])
        base._network.load_state_dict(initial); base._network.train()
        optimizer=torch.optim.AdamW(base._network.parameters(),lr=config['lr'],weight_decay=.001)
        history=[]
        for epoch in range(config['epochs']):
            losses=[]
            for batch in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/config['batch'])))):
                rehearsal=rng.choice(len(ox),min(6,len(ox)),replace=False)
                logits=base._network(x[batch]+torch.randn_like(x[batch])*.03)
                loss=masked_loss(logits,y[batch],mask[batch])+.5*masked_loss(base._network(ox[rehearsal]),oy[rehearsal],om[rehearsal])
                optimizer.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(base._network.parameters(),2)
                optimizer.step();losses.append(float(loss.detach()))
            history.append(float(np.mean(losses)))
        base._network.eval()
        path=output/f'fold_{block}.pt'
        torch.save(dict(schema='rough-phase-cnn-v1',production_authorized=False,
                        state_dict=base._network.state_dict(),threshold=base.threshold,
                        train_ids=[rows[i]['id'] for i in train],heldout_block=block,
                        parent_sha256=sha256(model),study_sha256=sha256(study/'results.json')),path)
        for i in test:
            row=deepcopy(rows[i]);gray=images[i];rules=row['variants']['rule']
            diag=row['diagnostics']
            learned=base.predict(gray.astype(np.float32)*2.) if diag.get('raw_contrast_snr',0)>=12 and diag.get('raw_contrast_span_gray',0)>=6 else []
            fusion=fuse(gray,rules,learned)
            variants=dict(rule=rules,adapted_cnn=learned,**{n:fusion[n] for n in ('bounded','average','union_proposals','guarded_union')})
            row['variants']=variants;row['scores']={n:evaluate(row['reference'],v) for n,v in variants.items()}
            all_rows.append(row)
        # Degenerate probes diagnose regressions; they are not real negative validation.
        probes={}
        probe_rng=np.random.default_rng(123)
        for name,im in [('blank',np.full((32,559),50,np.float32)),('noise',probe_rng.uniform(43,57,(32,559)).astype(np.float32))]:
            probes[name]=base.predict(im*2)
        record=dict(block=block,train_ids=[rows[i]['id'] for i in train],test_ids=[rows[i]['id'] for i in test],
                    model_sha256=sha256(path),loss_history=history,negative_probes=probes)
        if block=='all_reviewed':
            write_json(output/'research_model.json',dict(**record,path=str(path),
                independent_validation=False,production_authorized=False,
                note='All current reviews used for fitting; cross-fold scores do not evaluate these weights.'))
        else:
            folds.append(record)
        print('completed training group',block,flush=True)
    names=list(all_rows[0]['scores'])
    results=dict(protocol=config,study_sha256=sha256(study/'results.json'),runner_sha256=sha256(Path(__file__)),
                 historical_data_sha256=sha256(dataset/'dataset.npz'),folds=folds,cases=all_rows,
                 summaries={n:summarize([r['scores'][n] for r in all_rows]) for n in names},
                 production_parameters_changed=False,measurement_accepted=False,
                 note='Out-of-fold predictions from separate models, not one deployable model. Previously inspected development batch, not independent certification. No SAM/DINO execution.')
    write_json(output/'results.json',results)
    write_comparison_page(package,all_rows,output/'comparison.html')
    print(results['summaries'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('study','package','dataset','output'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();run(a.study,a.package,a.dataset,a.output)
