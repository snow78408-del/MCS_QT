"""Offline, fixed-budget SAM weak-label fine tuning with a rehearsal control."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.learned_phase import build_network, probability_intervals
from tools.replay_learned_phase import channel_strip
from tools.research_common import read_json, write_json, sha256, new_output


def weak_core(mask: np.ndarray) -> np.ndarray:
    """Only confident interior columns; no unlabeled pixel becomes background."""
    occupancy = (mask > 127).mean(axis=0)
    core = (occupancy >= .5).astype(np.uint8)
    core = cv2.erode(core[None], np.ones((1, 7), np.uint8))[0]
    if not 8 <= int(core.sum()) <= int(mask.shape[1] * .4):
        raise ValueError("Empty or channel-spanning weak candidate")
    return core.astype(np.float32)


def check_split(records: list[dict]) -> None:
    for key in ('image_sha256', 'uid'):
        train = {r[key] for r in records if r['split'] == 'train'}
        held = {r[key] for r in records if r['split'] != 'train'}
        if train & held:
            raise ValueError('Training/heldout overlap: '+key)


def weak_label_coverage(core: np.ndarray, body: np.ndarray, known: np.ndarray) -> dict:
    positive=np.asarray(core)>0
    old_positive=np.asarray(body)>.5
    supervised=np.asarray(known)>0
    if positive.shape!=old_positive.shape or positive.shape!=supervised.shape:
        raise ValueError('Mismatched weak-label dimensions')
    return dict(core_columns=int(positive.sum()),already_positive=int((positive&supervised&old_positive).sum()),
                unknown=int((positive&~supervised).sum()),conflicting_negative=int((positive&supervised&~old_positive).sum()))


def evaluate(prob: np.ndarray, records: list[dict], threshold: float) -> dict:
    from scipy.optimize import linear_sum_assignment
    tp = fp = fn = 0
    errors = []
    for p, row in zip(prob, records, strict=True):
        if not row['paired']:
            continue
        low, high = min(row['endpoints']), max(row['endpoints'])
        pred = [(a,b) for a,b in probability_intervals(p, threshold=threshold)
                if max(0,low) <= (a+b)/2 <= min(719,high)]
        truth = row['intervals']
        scores = np.zeros((len(pred),len(truth)))
        for i,(a,b) in enumerate(pred):
            for j,(c,d) in enumerate(truth):
                scores[i,j] = max(0,min(b,d)-max(a,c))/max(1,max(b,d)-min(a,c))
        ii,jj = linear_sum_assignment(-scores)
        pairs = [(i,j) for i,j in zip(ii,jj) if scores[i,j] >= .5]
        tp += len(pairs); fp += len(pred)-len(pairs); fn += len(truth)-len(pairs)
        for i,j in pairs:
            errors.extend(abs(pred[i][k]-truth[j][k])*(row['nx']-1)/719 for k in (0,1))
    return dict(tp=tp, fp=fp, fn=fn, f1=2*tp/max(1,2*tp+fp+fn),
                endpoint_mae_px=float(np.mean(errors)) if errors else None)


def run(dataset: Path, research: Path, output: Path, epochs: int = 30,
        seed: int = 20261025, noise_std: float = 0.) -> dict:
    if not 1 <= epochs <= 1000 or not np.isfinite(noise_std) or not 0 <= noise_std <= 1:
        raise ValueError('Invalid training budget or noise level')
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    manifest = read_json(dataset/'dataset_manifest.json')
    records = manifest['records']; check_split(records)
    checkpoint = torch.load(dataset/'learned_phase.pt', map_location='cpu', weights_only=True)
    if checkpoint['schema'] != 'rough-phase-cnn-v1' or checkpoint['production_authorized'] is not False:
        raise ValueError('Unexpected baseline checkpoint')
    data = np.load(dataset/'dataset.npz', allow_pickle=False)
    x,y,mask,edge = [torch.from_numpy(data[k]) for k in ('x','body','mask','edge')]
    train = [i for i,r in enumerate(records) if r['split']=='train']
    weak = np.zeros((len(records),720), np.float32)
    audit = []
    for folder in sorted(research.glob('sam_*')):
        p = folder/'proposals.json'
        if not p.exists(): continue
        package = read_json(p)
        for item in package['entries']:
            row = next((r for r in records if r['image_sha256']==item['source']['sha256']),None)
            reason = None
            if not folder.name.endswith('_box'): reason = 'point_only_variant_excluded_by_fixed_policy'
            elif row is None or row['split'] != 'train': reason = 'no_registered_training_image'
            if reason:
                audit.append(dict(package=str(p),id=item['id'],used=False,reason=reason));continue
            if sha256(Path(row['image'])) != row['image_sha256'] or sha256(folder/item['mask']) != item['mask_sha256']:
                raise ValueError('Source or mask changed')
            raw = cv2.imread(str(folder/item['mask']),0)
            if raw is None or raw.shape != (item['height'],item['width']):
                raise ValueError('Invalid mask geometry')
            geometry = dict(quad=row['quad'],nx=720,ny=24)
            try:
                core = weak_core(channel_strip(raw,geometry))
            except ValueError as exc:
                audit.append(dict(package=str(p),id=item['id'],used=False,reason=str(exc)));continue
            weak[records.index(row)] = core
            audit.append(dict(package=str(p),package_sha256=sha256(p),id=item['id'],used=True,
                              source_id=row['id'],positive_columns=int(core.sum()),label_type='SAM_weak_positive_only',
                              coverage=weak_label_coverage(core,data['body'][records.index(row)],data['mask'][records.index(row)])))
    if not weak.any(): raise ValueError('No eligible weak candidates')
    new_output(output)
    write_json(output/'weak_label_audit.json',dict(entries=audit,unlabeled_pixels_are_negative=False))
    w = torch.from_numpy(weak)
    base = build_network();base.load_state_dict(checkpoint['state_dict']);base.eval()
    models = {'baseline':base}
    histories = {}
    for name,weight in [('rehearsal_only',0.),('sam_weak',.2)]:
        torch.manual_seed(seed)
        net=deepcopy(base);net.train()
        optimizer=torch.optim.AdamW(net.parameters(),lr=.0001,weight_decay=.001)
        history=[]
        for epoch in range(epochs):
            batch=x[train]
            if noise_std:
                batch=batch+torch.randn_like(batch)*noise_std
            logits=net(batch)
            body=F.binary_cross_entropy_with_logits(logits[:,0],y[train],reduction='none')
            boundary=F.binary_cross_entropy_with_logits(logits[:,1],edge[train],reduction='none')
            supervised=(body*mask[train]).sum()/mask[train].sum().clamp(min=1)+.25*(boundary*(1+4*edge[train])).mean()
            positive=(F.softplus(-logits[:,0])*w[train]).sum()/w[train].sum().clamp(min=1)
            loss=supervised+weight*positive
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),2);optimizer.step()
            history.append(dict(epoch=epoch+1,loss=float(loss.detach()),weak_positive_loss=float(positive.detach())))
        net.eval();models[name]=net;histories[name]=history
        saved=dict(checkpoint,state_dict=net.state_dict(),production_authorized=False,
                   training_method=name,epochs=epochs,weak_weight=weight,seed=seed,noise_std=noise_std,parent_sha256=sha256(dataset/'learned_phase.pt'))
        torch.save(saved,output/(name+'.pt'))
    results={}
    for name,net in models.items():
        with torch.inference_mode(): prob=net(x).sigmoid()[:,0].numpy()
        np.save(output/(name+'_probability.npy'),prob)
        results[name]={}
        for split in ('train','val','test'):
            indices=[i for i,r in enumerate(records) if r['split']==split]
            results[name][split]=evaluate(prob[indices],[records[i] for i in indices],checkpoint['threshold'])
    report=dict(results=results,epochs=epochs,seed=seed,noise_std=noise_std,threshold=checkpoint['threshold'],
                dataset_sha256=sha256(dataset/'dataset_manifest.json'),arrays_sha256=sha256(dataset/'dataset.npz'),
                baseline_sha256=sha256(dataset/'learned_phase.pt'),script_sha256=sha256(Path(__file__)),
                used_weak_candidates=sum(r['used'] for r in audit),production_authorized=False,
                evaluation='Historical group-disjoint rough labels with shared dates; not a new independent or cross-date test. Raw network proposals, not live pipeline accuracy.',
                selection='Fixed epoch budget and baseline threshold; no heldout tuning.')
    write_json(output/'results.json',report);write_json(output/'history.json',histories)
    lines=['# SAM弱标签离线训练','',report['evaluation'],'',
           '|方法|训练F1|验证F1|历史测试F1|历史测试端点误差px|','|---|---:|---:|---:|---:|']
    for name,r in results.items():
        lines.append(f"|{name}|{r['train']['f1']:.4f}|{r['val']['f1']:.4f}|{r['test']['f1']:.4f}|{r['test']['endpoint_mae_px']}|")
    lines += ['', '仅把SAM内部可靠列作为弱正标签，未知区域不作负类。保留旧训练数据，固定训练预算及阈值。',
              '模型仅供离线研究，没有替换生产模型。候选筛选使用已有注册几何，人工粗范围不作为精确真值。']
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--research',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(run(a.dataset,a.research,a.output))
