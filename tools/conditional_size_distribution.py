"""Frame/block-balanced conditional candidate distributions, no hardware."""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import write


def summarize(frames: list) -> dict:
    good=[r for r in frames if r['candidate_lengths_strip_px']]
    if not good:return dict(raw_frames=len(frames),detected_frames=0,coverage=0.,support=[],mass=[])
    masses=defaultdict(float)
    for r in good:
        vals=r['candidate_lengths_strip_px']
        for v in vals:masses[float(v)]+=1/len(good)/len(vals)
    support=np.array(sorted(masses));mass=np.array([masses[v] for v in support]);mass/=mass.sum()
    mean=float(support@mass);sd=float(np.sqrt(((support-mean)**2)@mass))
    quantiles=np.interp([.05,.5,.95],np.cumsum(mass),support)
    return dict(raw_frames=len(frames),detected_frames=len(good),coverage=len(good)/len(frames),
                support=support.tolist(),mass=mass.tolist(),mean=mean,cv=sd/mean,p05=float(quantiles[0]),median=float(quantiles[1]),p95=float(quantiles[2]))


def combine(rows: list) -> dict:
    """Equal block weighting, then equal stages within each block."""
    groups=defaultdict(list)
    allgroups=defaultdict(list)
    for r in rows:
        allgroups[r['block']].append(r)
        if r['mass']:groups[r['block']].append(r)
    if not groups:raise ValueError('No observed candidate distributions')
    masses=defaultdict(float)
    for members in groups.values():
        for r in members:
            for v,w in zip(r['support'],r['mass']):masses[v]+=w/len(groups)/len(members)
    x=np.array(sorted(masses));w=np.array([masses[v] for v in x]);w/=w.sum();mean=float(x@w)
    quantiles=np.interp([.05,.5,.95],np.cumsum(w),x)
    return dict(support=x.tolist(),mass=w.tolist(),mean=mean,cv=float(np.sqrt(((x-mean)**2)@w)/mean),
                p05=float(quantiles[0]),median=float(quantiles[1]),p95=float(quantiles[2]),blocks=len(groups),
                total_blocks=len(allgroups),
                coverage=float(np.mean([np.mean([r['coverage'] for r in members]) for members in allgroups.values()])))


def target_probability(distribution: dict, lower: float, upper: float) -> float:
    if not np.isfinite([lower,upper]).all() or lower>upper:raise ValueError('Invalid target interval')
    x=np.array(distribution['support']);w=np.array(distribution['mass'])
    return float(w[(x>=lower)&(x<=upper)].sum())


def compare_targets(package: dict, lower: float, upper: float, window: str='tail', context: str='all') -> list:
    """Rank observed flow settings only; no extrapolation to unseen regions."""
    out=[]
    for d in package['distributions']:
        if d['window']!=window or d['context']!=context:continue
        out.append(dict(q1=d['q1'],q2=d['q2'],probability_given_detected=target_probability(d,lower,upper),
                        detection_coverage=d['coverage'],blocks=d['blocks'],mean_px=d['mean'],range90_px=[d['p05'],d['p95']]))
    if not out:raise ValueError('No observations for requested context')
    return sorted(out,key=lambda r:r['probability_given_detected'],reverse=True)


def run(source: Path, output: Path) -> None:
    import json
    if output.exists():raise ValueError('Refusing overwrite')
    allframes=[json.loads(line) for line in source.read_text(encoding='utf-8').splitlines()]
    flows={}
    for r in allframes:flows[(r['block'],r['stage'])]=(r['q1_command_ul_min'],r['q2_command_ul_min'])
    grouped=defaultdict(list)
    for r in allframes:
        for name,a,b in [('early',0,60),('middle',60,180),('tail',180,300)]:
            if a<=r['elapsed_s']<b:grouped[(r['block'],r['stage'],name)].append(r)
    stages=[]
    for (block,stage,window),frames in grouped.items():
        q1,q2=flows[(block,stage)];before=flows[(block,1)];after=flows[(block,2)]
        context='pre' if stage==1 else 'up' if after[1]>before[1] else 'down' if after[1]<before[1] else 'sham'
        stages.append(dict(block=block,stage=stage,window=window,context=context,q1=q1,q2=q2,
                           outlet_status='observed_after_R_val_onset_unknown' if block=='R_val' else 'prior_occurrence_reported_onset_unknown',**summarize(frames)))
    distributions=[]
    for window in ('early','middle','tail'):
        for q in sorted(set(flows.values())):
            for context in ('all','pre','up','down','sham'):
                rows=[r for r in stages if r['window']==window and (r['q1'],r['q2'])==q and (context=='all' or r['context']==context)]
                if rows:distributions.append(dict(window=window,q1=q[0],q2=q[1],context=context,**combine(rows)))
    package=dict(schema='conditional-candidate-size-v1',domain='new_chip_20261026_01',distributions=distributions,
                 unit='candidate axial strip pixels',sampling='equal block, equal stage, equal detected frame, equal candidate within frame',
                 meaning='Candidate in a detected frame, not independent generated droplets; no physical diameter calibration',control_authorized=False)
    # Leave one whole block out. Compare pooled flow distribution against matching
    # observed pre/post context, without claiming a latent physical regime.
    scores=[]
    grid=np.arange(30.,150.25,.25)
    def cdf(d):
        x=np.array(d['support']);w=np.array(d['mass']);return np.array([w[x<=v].sum() for v in grid])
    for r in stages:
        if not r['mass']:continue
        base=[s for s in stages if s['block']!=r['block'] and s['window']==r['window'] and s['q1']==r['q1'] and s['q2']==r['q2']]
        matched=[s for s in base if s['context']==r['context']]
        if not matched or not base:continue
        for name,train in [('flow_window',base),('flow_window_context',matched)]:
            d=combine(train);loss=float(np.mean((cdf(d)-cdf(r))**2))
            scores.append(dict(block=r['block'],stage=r['stage'],window=r['window'],context=r['context'],method=name,
                               cdf_mse=loss,mean_error_px=d['mean']-r['mean'],training_blocks=sorted({s['block'] for s in train})))
    output.mkdir(parents=True);write(output/'package.json',package);write(output/'stage_distributions.json',stages);write(output/'block_holdout.json',scores)
    examples={f'{a}-{b}px':compare_targets(package,a,b) for a,b in [(65,70),(70,75),(75,80)]}
    write(output/'target_examples.json',examples)
    lines=['# 按条件分区的尺寸概率分布与目标区间查询','','当前落实为10月26日同一登记芯片、Q1=70、Q2=20/25的经验条件分布。分区依据已知流量、段内时间窗和切换方向，不根据误差事后分组。没有将统计分组命名为挤压、射流或堵塞。','','对象是检出帧内候选轴向像素滴长：块等权、块内段等权、有效帧等权、帧内候选等权。避免候选多/帧数多的轮次自动主导，但没有追踪去重，不能等同独立生成液滴分布或合格率。检出覆盖率另报，漏检不是尺寸为零。所有后段保留。','','|时间窗|Q2|块数|检出覆盖率|均值px|CV|5%–95% px|','|---|---:|---:|---:|---:|---:|---|']
    for d in distributions:
        if d['context']=='all':lines.append(f"|{d['window']}|{d['q2']:g}|{d['blocks']}|{d['coverage']:.1%}|{d['mean']:.2f}|{d['cv']:.1%}|{d['p05']:.2f}–{d['p95']:.2f}|")
    lines+=['','## 示例目标区间：末期180–300秒','','|目标px|Q2=20落入比例|Q2=25落入比例|','|---|---:|---:|']
    for key,rows in examples.items():lines.append(f"|{key}|"+'|'.join(f"{next(r['probability_given_detected'] for r in rows if r['q2']==q):.1%}" for q in (20,25))+'|')
    lines+=['','以上为历史条件观测比例，不是新芯片未来概率保证。Q1未扫描，接口只排序已有流量组合，不补出二维曲面、不声称区间外无解。接口不下发泵指令。','','## 分区是否有价值：整块留出分布误差','','|时间窗|仅流量＋时间窗CDF误差|再加切换上下文CDF误差|','|---|---:|---:|']
    for window in ('early','middle','tail'):
        means=[]
        for method in ('flow_window','flow_window_context'):
            rr=[r for r in scores if r['window']==window and r['method']==method]
            means.append(np.mean([np.mean([r['cdf_mse'] for r in rr if r['block']==b]) for b in {r['block'] for r in rr}]))
        lines.append(f'|{window}|{means[0]:.5f}|{means[1]:.5f}|')
    lines+=['','CDF误差在固定30–150px网格计算，越低越好；以块等权汇总。同一块另一段也从训练删除。分区若更差，就保留为展示条件而不升级推荐模型。两方向只有少数块，不据小差异宣布物理区域已辨认。']
    (output/'分区概率结果.md').write_text('\n'.join(lines),encoding='utf-8')
    print('saved',len(stages),'stage-window distributions')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
