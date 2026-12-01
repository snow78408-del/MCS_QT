"""Consolidate three new research implementations and conditional manual size evidence."""
from __future__ import annotations

import argparse
import html
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from backend.vision.rectified_roi import wall_line_quad
from tools.endpoint_precision_review import read,write,sha


def manual_evidence(experiments: Path) -> dict:
    correction=experiments/'flow_scan_20261105_preparation/offline_correction_20261105'
    sources=read(correction/'range_repeated_20261106_v2/merged_sources.json')
    answers=read(correction/'range_repeated_20261106_v2/merged_answers.json')
    pairs=list(zip(sources,answers))
    previous=experiments/'endpoint_precision_20261107_v1/new_block_review_final'
    latest=experiments/'offline_completion_20261107_v2/vision_v2'
    paths=[correction/'range_repeated_20261106_v2/merged_sources.json',correction/'range_repeated_20261106_v2/merged_answers.json']
    for package,answer_path in ((previous,previous.parent/'new_block_scored_v1/original_answers.json'),
                               (latest/'new_review',latest/'new_review_scored_answers6_v1/original_answers.json')):
        paths.extend([package/'key_keep_closed.json',answer_path])
        pairs.extend((dict(e['source'],id=e['id']),a) for e,a in zip(read(package/'key_keep_closed.json'),read(answer_path)['images']))
    geometry={int(s['q1']):s['geometry'] for s in read(correction/'results_v1/results.json')['stages']}
    objects=[];images=[];seen=set()
    for source,answer in pairs:
        if source['image_sha256'] in seen:raise ValueError('Duplicate manual source image')
        seen.add(source['image_sha256'])
        if sha(Path(source['image']))!=source['image_sha256']:raise ValueError('Manual image changed')
        if answer['frame_status']=='uncertain':continue
        q=int(source['q1'])
        quad,width,_=wall_line_quad(720,540,source['walls'])
        scale=50/geometry[q]['width_sensor_px']*(np.linalg.norm(quad[1]-quad[0])+np.linalg.norm(quad[2]-quad[3]))/2/(width-1)
        ds=[]
        for o in answer['objects']:
            if o['kind']!='complete':continue
            a,b=o['interval'];d=equivalent_sphere_diameter_px((b-a)*scale,50.,50.)
            objects.append(dict(id=source['id'],q1=q,q2=20,time_s=source['t'],length_strip_px=b-a,
                conditional_equivalent_diameter_um=d,image_sha256=source['image_sha256']))
            ds.append(d)
        images.append(dict(id=source['id'],q1=q,q2=20,time_s=source['t'],frame_status=answer['frame_status'],
                           manually_complete_objects=len(ds),conditional_diameters_um=ds))
    summary=[]
    for q in sorted(geometry):
        values=[o['conditional_equivalent_diameter_um'] for o in objects if o['q1']==q]
        row=dict(q1=q,q2=20,manual_objects=len(values),manual_reviewed_images=sum(r['q1']==q for r in images),
            sample_extrema_um=[min(values),max(values)] if values else None,
            independent_window_standard_errors_available=False,stable_range_um=None,mpc_range_um=None)
        repeated=[]
        for image in [r for r in images if r['q1']==q]:
            ds=sorted(image['conditional_diameters_um'])
            for i in range(len(ds)-2):
                if ds[i+2]-ds[i]<=2.:repeated.extend(ds[i:i+3])
        row['same_image_three_object_band_envelope_um']=[min(repeated),max(repeated)] if repeated else None
        summary.append(row)
    return dict(summary=summary,objects=objects,images=images,source_sha256={str(p):sha(p) for p in paths},
        physical_scale_certified=False,domain='conditional same-acquisition50x50um plug geometry',
        note='Sample extrema and simultaneous3-object2um bands only. Sparse manually reviewed images are not independent settled windows. No inference of stable/control range or generation probability.')


def table(headers,rows):
    return '<table><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr>'+''.join(
        '<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</table>'


def run(a):
    if (a.root/'report.html').exists():raise ValueError('Refusing overwrite')
    c=read(a.root/'completeness/results.json');r=read(a.root/'range_search/range_results.json');b=read(a.root/'range_search/search_results.json')
    m=manual_evidence(a.experiments);write(a.root/'manual_range_evidence.json',m)
    body='<h1>论文借鉴三项：实现、对照与限制</h1><p>离线实验接口，未接入默认实时控制；未连接设备、修改正式标定或确认MPC范围。</p>'
    body+='<h2>完整性判别：提高精度仍有取舍</h2><p>固定旧相区网络。旧62图中的59确定图加第一批28图训练判别器；最新28图49滴未参与拟合。该评测集先前的错误已被观察并激发本研究，因此是复用评测，不是新的盲验收。</p>'
    body+=table(['方法','TP','FP','FN','长度MAE / px','长度P95 / px'],[(s['method'],s['tp'],s['fp'],s['fn'],f"{s['length_mae_px']:.3f}",f"{s['length_p95_px']:.3f}") for s in c['summary']])
    body+='<p>反例只意味着未匹配人工完整滴，不自动等于液丝。边缘截断和未通过判别的候选保留独立状态。高召回分支中的R023负图误报仍未消除；当前判别器不证明物理断颈。</p><p><a href="completeness/report.html">逐图判别对照</a></p>'
    body+='<h2>主动范围学习：保留不连续区域</h2><p>有限Q1/Q2网格、显式测量域、异方差噪声和尺寸/CV/无效比例约束；模型支持、模型排除与未知分开。固定Q2扫描不能授权其他Q2区域。点置信区间未校准，不是同时覆盖或安全证明。</p>'
    range_summary=[]
    for scenario in ('stable','islands'):
        for policy in ('random','active'):
            rr=[x for x in r['runs'] if x['scenario']==scenario and x['policy']==policy]
            row=dict(scenario=scenario,policy=policy,mean_queries=float(np.mean([len(x['trace']) for x in rr])),
                mean_unresolved=float(np.mean([x['final']['unresolved'] for x in rr])),
                mean_supported=float(np.mean([x['final']['correct_supported'] for x in rr])),
                false_supported=sum(x['final']['false_supported'] for x in rr),false_rejected=sum(x['final']['false_rejected'] for x in rr))
            range_summary.append(row)
    body+=table(['合成场景','采样策略','平均采样数','平均未知格数','正确支持格数','错误支持/排除'],[(s['scenario'],s['policy'],f"{s['mean_queries']:.1f}",f"{s['mean_unresolved']:.1f}",f"{s['mean_supported']:.1f}",f"{s['false_supported']}/{s['false_rejected']}") for s in range_summary])
    body+='<p>每个场景3个预设种子、每次最多32点；主动算法若未知格只剩已采样点会提前停止，不能据此宣布全图已知。</p>'
    body+='<h2>真实人工证据与主动模型资格分开</h2><p>合并三批不同图像的人工完整滴。下面是未独立标尺核验的条件几何结果；不把稀疏单图CV或帧数充当独立稳定窗误差，未将这些值直接喂给范围GP。</p>'
    fmt=lambda x:'—' if x is None else f'{x[0]:.2f}–{x[1]:.2f}'
    body+=table(['Q1/Q2','完整滴标注数','图像样本极值 / μm','同图三主体重复带包络 / μm','MPC范围'],[(f"{s['q1']}/20",s['manual_objects'],fmt(s['sample_extrema_um']),fmt(s['same_image_three_object_band_envelope_um']),'未验证') for s in m['summary']])
    body+='<h2>噪声约束qLogNEI：实际调用BoTorch，q=1</h2><p>模型输出为尺寸、最差窗CV和无效比例，使用显式观测方差；CV/无效比例噪声仍是研究假设。初始化及连续成功确认沿用原BO。搜索失败和预算耗尽不推断物理不可达。</p>'
    body+=table(['合成场景','方法','完成/3','平均窗口数','平均不稳定窗口数'],[(s['scenario'],s['method'],s['completed'],f"{s['mean_windows']:.2f}",f"{s['mean_unstable_windows']:.2f}") for s in b['summary']])
    body+='<p>noisy场景SEM=0.35μm，3周期t区间半径本身超过0.6μm容差，所有方法均应不确认；这验证门槛保留，不说明该尺寸物理不可达。infeasible是人为设定CV全域超标。只跑3种子，不能外推实机收益。</p>'
    body+='<p><a href="range_search/search_results.json">逐次寻优与警告</a> · <a href="range_search/range_results.json">主动范围逐步结果</a> · <a href="manual_range_evidence.json">人工证据追溯</a> · <a href="validation.json">测试及版本</a></p>'
    page='<meta charset="utf-8"><title>三项论文方案实现</title><style>body{font:16px/1.65 system-ui;max-width:1180px;margin:35px auto;padding:0 20px;color:#182334}table{border-collapse:collapse;width:100%;margin:15px 0}th,td{border:1px solid #cbd5df;padding:7px;text-align:left}th{background:#edf4f9}</style>'+body
    (a.root/'report.html').write_text(page,encoding='utf-8')
    write(a.root/'summary.json',dict(completeness=c['summary'],range_learning=range_summary,noisy_search=b['summary'],
        hardware_requested=False,production_defaults_changed=False,physical_scale_certified=False,
        manual_evidence_objects=len(m['objects']),control_range_um=None))
    print('Three-item report and conditional manual evidence saved',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--experiments',type=Path,required=True);run(p.parse_args())
