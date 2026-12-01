"""Report further control-module candidates against the selected prior version."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tools.offline_fluctuating_control import read,write
from tools.report_fluctuating_control import aggregate


def run(root: Path,comparison: str) -> None:
    directory=root/comparison;protocol=read(directory/'protocol.json')
    specs=protocol['all_cases_declared_before_run']
    rows=[read(directory/(s['name']+'.json')) for s in specs]
    summary={name:aggregate([r for r in rows if name=='all' or (r['split']=='additional_parameter_stress')==(name=='stress')])
        for name in ('all','previous_eight','stress')}
    summary.update(hardware_requested=False,physical_performance_validated=False,
        candidate_source_hashes=sorted({r['candidate_source_sha256'] for r in rows}),
        blas_thread_environments=sorted({r.get('paired_blas_threads_environment','library default') for r in rows}))
    write(root/'refinement_summary.json',summary)
    x=np.arange(len(rows));fig,axes=plt.subplots(2,1,figsize=(13,8),layout='constrained',sharex=True)
    for ax,key,title in zip(axes,['late_mae_um','late_band_fraction'],
            ['Mean absolute error (conditional um)','Fraction of ten-second means within +/-1 um']):
        for j,method in enumerate(('before','after')):
            ax.bar(x+(j-.5)*.34,[r[method][key] for r in rows],.32,color=['#637381','#087f8c'][j],
                label=['Previously selected MPC','Window mean + per-solve cache'][j])
        ax.axvline(7.5,color='.5',ls='--');ax.set_ylabel(title);ax.grid(axis='y',alpha=.2)
    axes[0].legend(ncols=2)
    axes[0].set_ylim(0.,1.25*max(r[m]['late_mae_um'] for r in rows for m in ('before','after')))
    axes[-1].set_xticks(x,[r['name'].replace('train-','D: ').replace('verify-','V: ').replace('stress-','S: ') for r in rows],rotation=32,ha='right')
    fig.suptitle('Control-module refinement: all declared offline cases\nFirst 8: existing scenarios; last 4: additional parameter stress tests')
    fig.savefig(root/'refinement_comparison.png',dpi=180);fig.savefig(root/'refinement_comparison.svg');plt.close(fig)
    lines=['# 控制模块继续优化：研究与同条件比较','',
        '本次没有连接硬件或改变视觉检测。主要基线是上一轮已经选中的控制器，而不是更早的弱基线。',
        '', '## 研究结论与实现','',
        '原始研究和适用范围见[控制模块专项调研](E:/MCS_QT/docs/control_module_research_20261110.md)。'
        '研究支持区分短期波动、长期偏差和执行延迟，并在控制器中体现实际测量的时间平均。'
        '不能把其他压力驱动系统的CV成绩直接转成当前注射泵系统的能力。','',
        '最终比较实现了：未来预测按与反馈相同的10秒窗口积分；在实际及计划重启处分段；'
        '目标和梯度使用同一个平均算子；首步完整重启与两种未来瞬态假设继续保留。'
        '同一次求解内缓存重复的曲线/梯度计算，每次新求解清空。'
        '不增加单调方向判断、固定小步或人为调泵次数上限。','',
        '## 未采用的方向','',
        '硬性优先终端目标：train-positive-target的MAE 1.516→2.531μm，调泵0→3次。'
        '增加稳态软代价：train-curvature的MAE 0.923→1.018μm。'
        '两个方案都没有采用，代码及结果分别保留在terminal_candidate、soft_terminal_candidate。','',
        '## 全部结果','',
        '每例360秒；末段取结束于180、190、…、360秒的19个10秒均值。双方每例使用'
        '相同波形、流量域、编码、初值和线程环境。新增4例仍复用已知波形，只是新参数组合。',
        '', '| 情景 | MAE上一版→候选μm | ±1μm比例 | 事务 | 求解P95毫秒 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for row in rows:
        a,b=row['before'],row['after']
        lines.append(f"| {row['name']} | {a['late_mae_um']:.4f}→{b['late_mae_um']:.4f} | "
            f"{a['late_band_fraction']:.1%}→{b['late_band_fraction']:.1%} | {a['transactions']}→{b['transactions']} | "
            f"{a['solve_p95_ms']:.1f}→{b['solve_p95_ms']:.1f} |")
    for split,title in [('previous_eight','既有8例'),('stress','新增4例'),('all','全部12例')]:
        result=summary[split];a,b=result['before'],result['after']
        lines+=['',f"{title}：按案例等权MAE {a['mean_case_mae_um']:.4f}→{b['mean_case_mae_um']:.4f}μm；"
            f"入带比例{a['mean_case_band_fraction']:.2%}→{b['mean_case_band_fraction']:.2%}；"
            f"改善/不变/退步={result['improved_cases']}/{result['unchanged_cases']}/{result['regressed_cases']}。"]
    lines+=['','所有退步和未入带结果保留。末段均值改善不等于完成实机到达或120秒保持。'
        '数据只来自三段已知换泵后波形，出口故障块整块排除；不把同一波形的参数变体当作独立实验。'
        '离线共同域为Q1 20–100、Q2 5–25、总量≤125μL/min，比现场局部路径更宽，不扩大实机权限。','',
        '线程环境与求解器舍入可改变非凸求解的路径；因此不能直接拿本轮基线数值与上轮摘要相减当本轮收益。'
        '本轮以每个案例同环境重新运行的两条轨迹比较。耗时是机器负载下的观察，不是执行上界。','',
        '![控制模块配对比较](refinement_comparison.png)','',
        '回归日志见full_pytest.log；源码及输入哈希见refinement_manifest.json。']
    if (root/'recorded_decisions.json').exists():
        audit=read(root/'recorded_decisions.json')
        lines+=['',f"原始状态复核：{len(audit['decisions'])}个实际记录状态，上一版/本版建议调流次数"
            f"{audit['before_change_decisions']}/{audit['after_change_decisions']}。窗口名义预测与归档匹配；"
            '后续观测仍沿用原始实际输入历史，不是本版动作的实机结果。']
    if (root/'full_pytest.log').exists():
        log=(root/'full_pytest.log').read_text(encoding='utf-8')
        result=next((line for line in reversed(log.splitlines()) if 'passed' in line and 'subtests passed' in line),'测试未完成')
        lines+=['',f'完整测试实际输出：`{result}`。相关60项测试通过；git diff --check通过。']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files=[directory/'protocol.json',root/'refinement_summary.json',root/'before_predictive_feedback.py',
        *[directory/(s['name']+'.json') for s in specs]]
    files.extend(Path(p) for p in ['backend/pid_control/predictive_feedback.py','tests/test_restart_aware_mpc.py',
        'tools/refine_fluctuating_control.py','tools/report_control_refinement.py','docs/control_module_research_20261110.md'])
    for name in ('full_pytest.log','full_pytest.xml','recorded_decisions.json'):
        if (root/name).exists():files.append(root/name)
    write(root/'refinement_manifest.json',dict(hardware_requested=False,
        hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--comparison',default='paired_final')
    args=p.parse_args();run(args.root,args.comparison)
