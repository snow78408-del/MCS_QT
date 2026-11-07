"""Validate a reviewed queue, evaluate frozen references, then expand development data."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.rectified_roi import rectify_channel_frame
from tools.research_common import read_json,write_json,sha256,new_output,load_image
from tools.research_visual import DinoFeatures
from tools.research_refinement import class_scores
from tools.research_adaptation import classification_summary


def validate_review(review:dict, package:dict, package_hash:str) -> list[dict]:
    if review.get('source_sha256')!=package_hash or not str(review.get('reviewer','')).strip():
        raise ValueError('Review identity or reviewer mismatch')
    rows=review.get('rows',[]);ids=[r['id'] for r in rows]
    expected=[r['id'] for r in package['queue']]
    if len(ids)!=len(set(ids)) or set(ids)!=set(expected):
        raise ValueError('Review rows do not match queue')
    allowed={'完整滴可见','仅管道，无液滴','液丝或间隙','不确定'}
    for r in rows:
        if type(r.get('review_complete')) is not bool:
            raise ValueError('Explicit completion flag required')
        if r['review_complete'] and r.get('label') not in allowed:
            raise ValueError('Unknown label')
    return [r for r in rows if r['review_complete'] and r['label']!='不确定']


def run(root:Path,answers:Path,model:Path,output:Path,
        package_path:Path | None=None, reference:Path | None=None):
    package_path=package_path or root/'refinement_20261026/visual/results.json'
    package=read_json(package_path);review=read_json(answers)
    accepted=validate_review(review,package,sha256(package_path))
    if not accepted:raise ValueError('No completed definite labels')
    old=reference or root/'adaptation_v1/visual'
    prior_path=old/'merged_labels.json' if (old/'merged_labels.json').exists() else old/'results.json'
    prior=read_json(prior_path)
    if sha256(old/'features.npz')!=package['features_sha256']:
        raise ValueError('Frozen reference features changed')
    lookup={r['id']:r for r in read_json(root/'final_v2/inputs/visual_manifest.json')['records']}
    ids=prior['ids'];labels=prior['labels'];x=np.load(old/'features.npz')['channel_global']
    hashes={lookup[id]['sha256'] for id in ids}
    queue={r['id']:r for r in package['queue']}
    for r in accepted:
        source=lookup[r['id']]
        if source['sha256']!=queue[r['id']]['sha256'] or source['sha256'] in hashes:
            raise ValueError('Queue source changed or duplicate image')
        hashes.add(source['sha256'])
    extractor=DinoFeatures(model)
    if extractor.identity!=package['model']:raise ValueError('Model differs from frozen reference')
    new_output(output);shutil.copyfile(answers,output/'review_original.json')
    new_features=[]
    for r in accepted:
        source=lookup[r['id']];strip=rectify_channel_frame(load_image(source),source['walls'])
        if strip is None:raise ValueError('Reviewed image has no registered strip')
        new_features.append(extractor(strip)[0])
    nx=np.stack(new_features);new_ids=[r['id'] for r in accepted];new_labels=[r['label'] for r in accepted]
    # New labels are NEVER used in this frozen-reference evaluation.
    all_results={}
    for stage,train_ids,train_labels,train_x,test_ids,test_labels,test_x in [
        ('frozen_reference_to_new',ids,labels,x,new_ids,new_labels,nx),
        ('merged_development',ids+new_ids,labels+new_labels,np.vstack([x,nx]),ids+new_ids,labels+new_labels,np.vstack([x,nx]))]:
        all_results[stage]={}
        for split in ['group','date']:
            all_results[stage][split]={}
            for method in ['nearest','prototype']:
                predicted=[];details=[]
                for id,feature in zip(test_ids,test_x):
                    group=lookup[id]['group'];key=group if split=='group' else group.split('/')[0]
                    eligible=[i for i,tid in enumerate(train_ids) if (lookup[tid]['group'] if split=='group' else lookup[tid]['group'].split('/')[0])!=key]
                    if not eligible:answer=None
                    else:
                        classes,scores=class_scores(train_x[eligible],[train_labels[i] for i in eligible],feature[None],method)
                        answer=classes[int(np.argmax(scores[0]))]
                    predicted.append(answer);details.append(dict(id=id,predicted=answer,reference_count=len(eligible)))
                all_results[stage][split][method]=dict(classification_summary(test_labels,predicted),rows=details)
    np.savez_compressed(output/'features.npz',channel_global=np.vstack([x,nx]))
    write_json(output/'merged_labels.json',dict(ids=ids+new_ids,labels=labels+new_labels,
        review_sha256=sha256(answers),previous_sha256=sha256(prior_path),production_authorized=False))
    result=dict(new_counts=dict(Counter(new_labels)),merged_counts=dict(Counter(labels+new_labels)),results=all_results,
                review_sha256=sha256(answers),package_sha256=sha256(package_path),production_authorized=False,
                note='New labels evaluated against frozen old references first; queue was model-selected, not random independent sampling. Merged scores are exploratory.')
    write_json(output/'results.json',result)
    lines=['# 新一批视觉复核结果','',f'新增：{result["new_counts"]}；合并：{result["merged_counts"]}。','',
           '|评价|划分|方法|正确/总数|宏召回|','|---|---|---|---:|---:|']
    for stage,splits in all_results.items():
        for split,methods in splits.items():
            for method,r in methods.items():lines.append(f'|{stage}|{split}|{method}|{r["correct"]}/{r["n"]}|{r["macro_recall"]:.3f}|')
    lines+=['',f'先用旧{len(ids)}张参考评价新标签，再合并开发分析；新标签没有反向参与第一项预测。',
            '该批按模型相似度筛选，不是随机新工况测试。未改变生产分类或动态预测。']
    (output/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['root','answers','model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--package',type=Path);p.add_argument('--reference',type=Path)
    a=p.parse_args();print(run(a.root,a.answers,a.model,a.output,a.package,a.reference)['new_counts'])
