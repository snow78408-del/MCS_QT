"""Offline flow comparison with measured image support and current-step forecasts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import read,write
from tools.conditional_size_distribution import compare_targets,combine,target_probability
from tools.comprehensive_model_lab import predict_package

METRICS=('median_gray','contrast_p95_p05','laplacian_variance','saturated_fraction')


def image_metrics(path: Path) -> dict:
    pixels=cv2.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv2.IMREAD_GRAYSCALE)
    if pixels is None:raise ValueError('Unreadable image')
    p05,p50,p95=np.percentile(pixels,[5,50,95])
    return dict(shape=list(pixels.shape),median_gray=float(p50),contrast_p95_p05=float(p95-p05),
                laplacian_variance=float(cv2.Laplacian(pixels,cv2.CV_64F).var()),
                saturated_fraction=float(np.mean((pixels==0)|(pixels==255))))


def check_image(reference: dict, metrics: dict) -> dict:
    if metrics['shape']!=reference['shape']:
        return dict(status='unsupported_shape',outside_metrics=list(METRICS))
    outside=[k for k in METRICS if not reference['ranges'][k][0]<=metrics[k]<=reference['ranges'][k][1]]
    return dict(status='outside_reference' if outside else 'within_reference',outside_metrics=outside,
                note='Whole-image appearance only; cannot confirm wall registration, endpoints, or physical regime')


def advise(bundle: dict, *, domain: str, target_px: list, window: str='tail',
           current_metrics: dict | None=None, pre_bins: list | None=None,
           completed_bins: list | None=None, q_before: list | None=None,
           q_current: list | None=None) -> dict:
    if bundle.get('schema')!='offline-flow-advisor-v1':raise ValueError('Unsupported bundle')
    if len(target_px)!=2 or not np.isfinite(target_px).all() or target_px[0]<=0 or target_px[0]>target_px[1]:
        raise ValueError('Positive ordered pixel target interval required')
    if domain!=bundle['domain']:
        return dict(status='unsupported_domain',candidates=[],preferred_observed_setting=None,control_authorized=False)
    state=check_image(bundle['image_reference'],current_metrics) if current_metrics is not None else dict(status='image_not_supplied',outside_metrics=[])
    candidates=compare_targets(bundle['distribution'],*target_px,window=window)
    for row in candidates:
        stages=[r for r in bundle['stages'] if r['window']==window and r['q1']==row['q1'] and r['q2']==row['q2'] and r['mass']]
        values=[target_probability(combine([s for s in stages if s['block']==block]),*target_px) for block in sorted({s['block'] for s in stages})]
        row['between_block_probability_range']=[min(values),max(values)]
        row['conditioning']='historical observed candidates in requested time window; not switch outcome guarantee'
    supported=state['status']=='within_reference'
    preferred=candidates[0] if supported else None
    if preferred and preferred['probability_given_detected']==0:preferred=None
    current_forecasts=[]
    provided=[pre_bins is not None,completed_bins is not None,q_before is not None,q_current is not None]
    if any(provided) and not all(provided):raise ValueError('Current-step forecast requires pre bins, completed bins, before/current flows together')
    if all(provided):
        if q_before[0]!=70 or q_current[0]!=70 or q_before[1] not in (20,25) or q_current[1] not in (20,25):
            raise ValueError('Current-step forecast supports registered Q1=70, Q2=20/25 only')
        for horizon in (10,30,60):
            if len(completed_bins)+horizon//10<=30:
                current_forecasts.append(predict_package(bundle['prediction'],q_before=q_before,q_after=q_current,
                    pre_bins=pre_bins,completed_bins=completed_bins,horizon_s=horizon))
    return dict(status='offline_comparison' if supported else 'state_review_required',image_support=state,
                target_px=target_px,window=window,candidates=candidates,
                preferred_observed_setting=None if preferred is None else dict(q1=preferred['q1'],q2=preferred['q2']),
                current_step_forecasts=current_forecasts,
                state_labels=dict(wall_registration='not_verified',breakup_position='not_measured',flow_regime='unlabeled'),
                note='Comparison of recorded conditions, not automatic pump advice. Predictions describe current ongoing step, not unexecuted alternative switches.',
                control_authorized=False)


def prepare(root: Path, output: Path) -> None:
    if output.exists():raise ValueError('Refusing overwrite')
    reuse=root/'next_day_design_20261026/offline_reuse_20261026'
    replay=reuse/'replay_5hz.ndjson'
    sample_seconds=(15,45,75,105,135,165,195,225,255,285)
    images=[]
    for line in replay.read_text(encoding='utf-8').splitlines():
        r=json.loads(line)
        if r['slot'] not in {t*5 for t in sample_seconds}:continue
        path=Path(r['source_image']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if digest!=r['image_sha256']:raise ValueError('Original image hash changed')
        images.append(dict(block=r['block'],stage=r['stage'],time_s=r['elapsed_s'],role=r['role'],
                           image=str(path),sha256=digest,**image_metrics(path)))
    reference_rows=[r for r in images if r['block'] not in ('F_val','R_val')]
    shapes={tuple(r['shape']) for r in reference_rows}
    if len(shapes)!=1:raise ValueError('Mixed image geometries')
    # Exact observed support bounds are transparent descriptive bounds, not a
    # quality classifier tuned to validation failures or a calibrated alarm.
    reference=dict(shape=list(next(iter(shapes))),ranges={k:[min(r[k] for r in reference_rows),max(r[k] for r in reference_rows)] for k in METRICS},
                   blocks=sorted({r['block'] for r in reference_rows}),kind='observed_min_max_not_quality_acceptance')
    distribution_path=root/'conditional_size_distribution_20261027_v2/package.json'
    stages_path=root/'conditional_size_distribution_20261027_v2/stage_distributions.json'
    prediction_path=root/'comprehensive_model_lab_20261027/package.json'
    bundle=dict(schema='offline-flow-advisor-v1',domain='new_chip_20261026_01',
                distribution=read(distribution_path),stages=read(stages_path),prediction=read(prediction_path),image_reference=reference,
                source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [replay,distribution_path,stages_path,prediction_path]},
                evidence_scope='Historical development distribution includes validation observations; not an independent future probability test',
                control_authorized=False)
    output.mkdir(parents=True);write(output/'bundle.json',bundle);write(output/'image_state_samples.json',images)
    review=[dict(block=r['block'],stage=r['stage'],time_s=r['time_s'],**check_image(reference,r)) for r in images]
    write(output/'image_support_review.json',review)
    chosen=next(r for r in images if r['block']=='F_train' and r['stage']==1 and r['time_s']==135)
    example=advise(bundle,domain=bundle['domain'],target_px=[65,70],current_metrics=chosen)
    write(output/'example_comparison.json',example)
    lines=['# 离线选流量原型 v1','','将条件分布、现有短期预测接口、原图状态支持检查接入同一查询。输出历史流量候选、目标区间比例、跨块范围，以及当前正在执行的阶跃预测；不会把候选流量的历史分布冒充当前切换后的预测。','','## 原图状态补充','','固定抽样每段15/45/75/105/135/165/195/225/255/285秒，共'+str(len(images))+'张，逐张核对原图哈希。提取整幅亮度中位数、P95−P05对比度、拉普拉斯方差和饱和像素比例。参考范围只取非F_val/R_val的6轮。','','这是外观支持范围检查，不是清晰度验收；整幅指标可能被背景主导。管壁位置、切割点及物理流态仍输出未确认/未测量，不据此宣布完成真实过程与成像问题的区分。','','|参考指标|观察最小值|观察最大值|','|---|---:|---:|']
    for k,bounds in reference['ranges'].items():lines.append(f'|{k}|{bounds[0]:.5f}|{bounds[1]:.5f}|')
    lines+=['','## 已登记26日测量域：65–70px目标示例','','|Q1/Q2|历史条件比例|各块比例范围|检出覆盖率|','|---|---:|---|---:|']
    for row in example['candidates']:
        a,b=row['between_block_probability_range'];lines.append(f"|{row['q1']:g}/{row['q2']:g}|{row['probability_given_detected']:.1%}|{a:.1%}–{b:.1%}|{row['detection_coverage']:.1%}|")
    lines+=['','比例是帧/块平衡的检出候选分布，不是独立液滴成功率。示例当前图来自历史F_train，不能代表今天相机状态。不同芯片或缺少当前图时不产生首选设置；仍可展示同域历史比较供人工研究。参考范围内也不等于状态相同。','','## 完成与尚未完成','','已完成：离线统一查询、固定原图外观指标、跨轮分布差异提示、已有预测器接口、未知域与外观越界处理。尚未完成：切割位置自动量测、管壁位移核验、独立液滴去重、物理流态分类和直径标定。没有启动设备或集成生产控制。']
    (output/'原型说明.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'{len(images)} verified raw images; offline bundle ready')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    build=sub.add_parser('prepare');build.add_argument('--root',type=Path,required=True);build.add_argument('--output',type=Path,required=True)
    query=sub.add_parser('query');query.add_argument('--bundle',type=Path,required=True);query.add_argument('--request',type=Path,required=True);query.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.command=='prepare':prepare(a.root,a.output)
    else:
        if a.output.exists():raise ValueError('Refusing overwrite')
        request=read(a.request)
        if 'current_image' in request:request['current_metrics']=image_metrics(Path(request.pop('current_image')))
        write(a.output,advise(read(a.bundle),**request))
