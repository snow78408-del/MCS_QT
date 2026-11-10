"""Summarize every declared paired case, retaining improvements and regressions."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from tools.offline_fluctuating_control import read,write


def run(args) -> None:
    rows={};protocols=[read(group/'protocol.json') for group in args.paired]
    for protocol in protocols[1:]:
        for key in ('candidate_hashes','baseline_hashes','all_cases_declared_before_run'):
            if protocol[key]!=protocols[0][key]:raise ValueError('different source or case protocols')
    names=[r['name'] for r in protocols[0]['all_cases_declared_before_run']]
    for group in args.paired:
        for name in names:
            path=group/(name+'.json')
            if path.exists():
                if name in rows:raise ValueError('duplicate paired case')
                rows[name]=read(path)
    if set(rows)!=set(names):raise ValueError('all declared cases must be included')
    ordered=[rows[name] for name in names]
    summary={mode:{key:float(np.mean([r[mode][key] for r in ordered])) for key in
        ('late_mae_um','late_band_fraction','transactions','failed_proposals','solve_p95_ms')}
        for mode in ('before','after')}
    changes=np.array([r['after']['late_mae_um']-r['before']['late_mae_um'] for r in ordered])
    summary.update(cases=len(names),improved=int(sum(changes<-.0001)),unchanged=int(sum(abs(changes)<=.0001)),
        regressed=int(sum(changes>.0001)),physical_performance_validated=False,
        source_protocols=[str(g/'protocol.json') for g in args.paired])
    write(args.output/'summary.json',summary)
    fig,axes=plt.subplots(1,2,figsize=(13,6),layout='constrained')
    x=np.arange(len(names))
    for axis,key,label in zip(axes,('late_mae_um','late_band_fraction'),('Late mean absolute error (um)','Periods within target +/-1 um')):
        for offset,mode,color in [(-.2,'before','#788999'),(.2,'after','#217c90')]:
            axis.barh(x+offset,[r[mode][key] for r in ordered],height=.38,label=mode,color=color)
        axis.set_yticks(x,names);axis.invert_yaxis();axis.set_xlabel(label);axis.legend()
    axes[1].set_xlim(0,1)
    fig.suptitle('Known curved/noisy cases: model-feedback MPC before and after action gears')
    fig.savefig(args.output/'paired_comparison.png',dpi=150);plt.close(fig)
    lines=['# 误差分档MPC离线对照','',
        '同一模型反馈结构、当前修改前源码为基线，12个既有情景双方均重新运行。'
        '相同虚拟环境、单线程BLAS、360秒对象积分、编码和波形；未连接设备。',
        '这些是已知开发情景，不是盲测或真实闭环达标证据。末段统计为180至360秒、每10秒结束的19个窗口。','',
        '| 案例 | MAE 改前→改后 μm | 带内比例 改前→改后 | 事务 改前→改后 |',
        '| --- | ---: | ---: | ---: |']
    for r in ordered:
        a,b=r['before'],r['after']
        lines.append(f"| {r['name']} | {a['late_mae_um']:.4f} → {b['late_mae_um']:.4f} | "
            f"{a['late_band_fraction']:.1%} → {b['late_band_fraction']:.1%} | {a['transactions']} → {b['transactions']} |")
    a,b=summary['before'],summary['after']
    lines.extend(['',f"平均MAE {a['late_mae_um']:.4f} → {b['late_mae_um']:.4f}μm；带内比例 "
        f"{a['late_band_fraction']:.2%} → {b['late_band_fraction']:.2%}。",
        f"{summary['improved']}例改善、{summary['unchanged']}例基本不变、{summary['regressed']}例退步。"
        f"总事务{sum(r['before']['transactions'] for r in ordered)} → {sum(r['after']['transactions'] for r in ordered)}。",'',
        '![全部案例](paired_comparison.png)','',
        '首版仅设流量最小幅度的失败候选及部分对照保留于paired_single_thread/和candidate_flow_only_*.py；'
        '该版中断后未继续采用。最终版增加首步预测尺寸响应要求，中档允许到请求上限。','',
        '实机归档决策截面复核见recorded_response_decision_audit.json。保持实际提交历史，'
        '不把新计划提交到旧观测中；窗口结束后0.25秒为公开时钟假设，热启动计划为空。'
        '后半段在原路径内仍找不到优于保持的立即动作。档位不会自动扩大实验域，'
        '也不把声明模型范围视为物理可达范围。','',
        '全套测试日志见full_pytest_final.log；新增分档回归覆盖大步、编码、边界剩余行程、'
        '等待真实输入响应、虚拟延期计划与弱灵敏通道凑幅度。'])
    (args.output/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--paired',nargs='+',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    run(p.parse_args())
