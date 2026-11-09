"""Review fixed-flow fluctuation from frozen all-frame replay; no hardware IO."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from tools.full_vision_replay import read,write,sha,time_cells,support_in_window


def run(replay: Path, output: Path):
    if output.exists():raise ValueError('Refusing overwrite')
    stages=read(replay/'results.json')['stages'];summaries=[]
    for stage in stages:
        q=stage['q1'];rows=[]
        for name,digest in stage['chunks'].items():
            path=replay/f'Q{q}'/name
            if sha(path)!=digest:raise ValueError('Frozen replay changed')
            rows.extend(read(path)['rows'])
        times=np.array([r['time_s'] for r in rows]);left,right=time_cells(times)
        per_frame=[];ds_all=[];weights=[]
        for r,start,end in zip(rows,left,right):
            ds=[equivalent_sphere_diameter_px((b-a)*stage['nominal_axial_um_per_px'],50.,50.) for a,b in r['verified']]
            per_frame.append(float(np.median(ds)) if ds else np.nan)
            dt=max(0.,min(end,300.)-max(start,60.))
            if ds and dt>0:ds_all.extend(ds);weights.extend([dt/len(ds)]*len(ds))
        per_frame=np.array(per_frame);periods=[]
        for start in range(0,300,10):
            w=support_in_window(left,right,start,start+10);valid=np.isfinite(per_frame)&(w>0)
            coverage=float(w[valid].sum()/10.)
            center=float(np.average(per_frame[valid],weights=w[valid])) if coverage>=.8 else None
            periods.append(dict(start_s=start,candidate_time_coverage=coverage,period_center_um=center))
        tail=[p['period_center_um'] for p in periods if p['start_s']>=60 and p['period_center_um'] is not None]
        quantiles=None
        if ds_all:
            order=np.argsort(ds_all);x=np.array(ds_all)[order];w=np.array(weights)[order];w/=w.sum()
            quantiles=np.interp([.05,.5,.95],np.cumsum(w),x).tolist()
        summaries.append(dict(q1=q,q2=20,periods=periods,post60_valid_periods=len(tail),
            post60_period_center_range_um=[min(tail),max(tail)] if tail else None,
            post60_period_center_cv_percent=float(np.std(tail)/np.mean(tail)*100) if tail else None,
            post60_candidate_quantiles_um=quantiles,independent_droplet_count=None,
            physical_accuracy_verified=False,physical_stability_certified=False))
        print(q,len(tail),summaries[-1]['post60_period_center_range_um'],quantiles,flush=True)
    output.mkdir(parents=True)
    write(output/'fixed_flow_observations.json',dict(stages=summaries,source_replay_sha256=sha(replay/'results.json'),
        implementation_sha256=sha(Path(__file__)),window_s=10,minimum_candidate_time_coverage=.8,
        post_startup_interval_s=[60,300],physical_units='conditional 50x50um and frozen optical geometry',
        note='Time-weighted frame medians for period centres; candidate P5/P95 separately. Repeated frames are not independent droplets. Missing detections do not prove no formation. Coverage rule is an audit selection, not a learned stability threshold.'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,1,figsize=(11,7),constrained_layout=True)
    for q,a in zip((40,50),axs):
        s=next(s for s in summaries if s['q1']==q)
        a.plot([p['start_s']+5 for p in s['periods']],
               [p['period_center_um'] if p['period_center_um'] is not None else np.nan for p in s['periods']],'-o',ms=3)
        a.axvspan(0,60,color='gray',alpha=.15,label='0-60s, shown separately')
        lo,hi=s['post60_period_center_range_um'];a.axhspan(lo,hi,color='green',alpha=.10,label='Observed 60-300s period-centre range')
        a.set(title=f'Q1/Q2 = {q}/20 uL/min, recorded 5-minute acquisition',ylabel='Conditional size (um)',xlim=(0,300));a.grid(alpha=.2);a.legend(fontsize=8)
    axs[-1].set_xlabel('Elapsed seconds; 10s time-weighted frame-median averages')
    fig.savefig(output/'observed_centres.png',dpi=150);plt.close(fig)
    table=''.join(f"<tr><td>{s['q1']}/20</td><td>{s['post60_valid_periods']}/24</td><td>{s['post60_period_center_range_um']}</td><td>{s['post60_candidate_quantiles_um']}</td></tr>" for s in summaries)
    page=f'''<!doctype html><html lang="zh"><meta charset="utf-8"><title>固定流量实际波动复核</title><style>body{{font:17px/1.65 'Microsoft YaHei',sans-serif;max-width:1100px;margin:35px auto}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccd;padding:8px}}img{{max-width:100%}}</style><h1>用之前的数据区分波动与过渡</h1><p>来源为七档92,436帧冻结识别回放。每10秒按实际时间加权帧中位数，不能把100Hz突发当作更长观察。候选时间覆盖不足80%的窗口留空，不以空检出判断没成滴。</p><p>50/20在60–300秒窗口中心约72.91–73.26μm，支持有波动而中心稳定的判断。40/20前60秒明显爬升，之后窗口中心约73.18–74.07μm，仍有缓慢变化但幅度远小于启动段。这里是自动候选的条件尺寸，不能宣称全部端点或物理尺寸已经正确。</p><img src="observed_centres.png"><h2>中心波动与单主体波动分别报告</h2><table><tr><th>流量</th><th>60秒后有效窗口</th><th>10秒窗口中心范围μm</th><th>候选尺寸P5/中位/P95 μm</th></tr>{table}</table><p>最后一列保留同一滴多帧可见的时间分布，不是独立生成滴分布。稳态允许这种有界波动；平均中心是否漂移和波动是否超限需要分开判断。70档证据稀疏不能判未生成。60、80、90、100档的空缺和漂移需结合原图核查，不能只按整体CV下结论。</p><p>此前F057单帧71.87μm保留为模型条件算例，不作为明天调节用稳态基线；明天用新的连续合格稳态窗口统计建立基线。</p></html>'''
    (output/'report.html').write_text(page,encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();run(args.replay,args.output)
