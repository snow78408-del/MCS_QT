"""Report learning refinements inside the user-selected model-feedback structure."""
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


def run(root: Path) -> None:
    directory=root/'paired_bias_gain';protocol=read(directory/'protocol.json')
    specs=protocol['all_cases_declared_before_run'];rows=[read(directory/(s['name']+'.json')) for s in specs]
    earlier=[read(root/'paired'/(s['name']+'.json')) for s in specs]
    covariance_only=[read(root/'paired_single_weight'/(s['name']+'.json')) for s in specs]
    forecast=read(directory/'recorded_forecast_review.json')
    summary={name:aggregate([r for r in rows if name=='all' or (r['split']=='additional_parameter_stress')==(name=='stress')])
        for name in ('all','previous_eight','stress')}
    summary.update(double_weight_attempt=aggregate(earlier),covariance_only_attempt=aggregate(covariance_only),
        residual_pi_reference=aggregate([dict(before=r['reference_pi'],after=r['reference_pi']) for r in rows])['before'],
        recorded_forecast_mae_um=forecast['mean_abs_error_um'],hardware_requested=False,
        selected_structure='feedback updates augmented model; MPC alone selects flows')
    write(root/'summary.json',summary)
    fig,axes=plt.subplots(2,1,figsize=(12,8),layout='constrained',sharex=True)
    x=np.arange(len(rows))
    for ax,key,title in zip(axes,['late_mae_um','late_band_fraction'],
            ['Mean absolute error (conditional um)','Fraction of ten-second means within +/-1 um']):
        for j,mode in enumerate(('before','after')):
            ax.bar(x+(j-.5)*.34,[r[mode][key] for r in rows],.32,
                label=['Initial model-feedback MPC','Command-conditioned learning'][j],color=['#637381','#087f8c'][j])
        ax.set_ylabel(title);ax.grid(axis='y',alpha=.2);ax.axvline(7.5,color='.5',ls='--')
    axes[0].legend(ncols=2);axes[0].set_ylim(0,1.25*max(r[m]['late_mae_um'] for r in rows for m in ('before','after')))
    axes[-1].set_xticks(x,[r['name'] for r in rows],rotation=32,ha='right')
    fig.suptitle('Control-model learning refinement: same feedback-model-MPC architecture')
    fig.savefig(root/'model_learning_comparison.png',dpi=180);fig.savefig(root/'model_learning_comparison.svg');plt.close(fig)
    lines=['# 选定结构后的模型学习改进','',
        '用户选择“反馈更新预测模型，MPC统一决定流量”。本次继续离线改进这个结构，'
        '实验跟踪入口默认启用模型反馈；没有操作真实泵或相机。','',
        '## 学习机制','',
        '从实际已提交命令推算窗口开始时尚未消退的响应量级u。保持原暂态过程方差，'
        '持续偏差增益乘以R_eff/(R_eff+u²)，降低暂态样本进入永久偏置的权重。'
        '没有额外PI流量、方向锁定、最小步幅或固定禁止调流的等待。'
        '这些量是模型条件先验，不是已测量的物理参数或统计置信区间。','',
        '## 三种分配方式','',
        '| 方式 | 全部12例末段MAEμm | 入带比例 |', '| --- | ---: | ---: |']
    for label,row in [('首版模型反馈',summary['all']['before']),
            ('增大暂态方差并压低偏差增益',summary['double_weight_attempt']['after']),
            ('只增大暂态过程方差',summary['covariance_only_attempt']['after']),
            ('保持暂态方差、只调整偏差学习增益',summary['all']['after'])]:
        lines.append(f"| {label} | {row['mean_case_mae_um']:.4f} | {row['mean_case_band_fraction']:.2%} |")
    lines+=['','双重处理的完整源码和全部结果保留在candidate_double_weight_model_observer.py及paired/。'
        '只增大方差版本在paired_single_weight/，本版在paired_bias_gain/。'
        '三种方式使用已知的同一组12情景，无外部盲测结论。','',
        '## 逐例对照','',
        '| 情景 | 首版模型→本版MAEμm | 原残差PI参考MAEμm | 入带比例 | 事务 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for r in rows:
        a,b=r['before'],r['after']
        lines.append(f"| {r['name']} | {a['late_mae_um']:.4f}→{b['late_mae_um']:.4f} | "
            f"{r['reference_pi']['late_mae_um']:.4f} | {a['late_band_fraction']:.1%}→{b['late_band_fraction']:.1%} | "
            f"{a['transactions']}→{b['transactions']} |")
    for split,label in [('previous_eight','既有8例'),('stress','4个压力情景'),('all','全部12例')]:
        result=summary[split];a,b=result['before'],result['after']
        lines+=['',f"{label}：MAE {a['mean_case_mae_um']:.4f}→{b['mean_case_mae_um']:.4f}μm；"
            f"改善/不变/退步={result['improved_cases']}/{result['unchanged_cases']}/{result['regressed_cases']}。"]
    ratio=summary['all']['after']['mean_case_mae_um']/summary['all']['before']['mean_case_mae_um']
    lines+=['',('本版按案例等权平均误差改善。' if ratio<1 else '本版没有降低整体平均误差，不能将该机制记作控制性能优化成功。'),
        '原8例的平均误差仍退步，收益主要来自4个压力情景；原残差PI参考平均误差为'
        f"{summary['residual_pi_reference']['mean_case_mae_um']:.4f}μm，本版尚未超过它。"
        '按用户选择在模型反馈结构内继续改进，不能据总体均值宣称全面更优。',
        '所有退步和未到达目标的情景保留；不把平均改善或减少动作记作完成120秒实机保持。','',
        '![同结构闭环比较](model_learning_comparison.png)','',
        '## 数据与复现边界','',
        '基线为首版模型反馈，冻结控制器和观察器源码；开发4例曾重跑双方验证一致，'
        '后续比较复用同一确定性仿真的冻结基线，不作求解时间结论。原残差PI只列参考，没有重新作为主结构。'
        '每例360秒，末段为结束于180、190、…、360秒的19个10秒均值。'
        '共享流量域Q1 20–100、Q2 5–25、总量≤125μL/min、请求单步≤6；不扩大实际局部路径域。','',
        '波形只来自三段换泵后有效记录，出口故障块整块排除。12个参数情景不是12个独立实机实验。'
        '真实恒流预测核对的两个块共13个后续窗口，首版/本版MAE为'
        f"{forecast['mean_abs_error_um']['before']:.5f}/{forecast['mean_abs_error_um']['after']:.5f}μm；"
        '没有指令时没有改变原观察器行为。这是下一窗预测结果，不是新闭环实绩。','',
        '实现说明：[持续偏差与暂态分离](E:/MCS_QT/docs/model_learning_separation_20261110.md)。'
        '源码和输入哈希见manifest.json。']
    log=(root/'full_pytest_selected.log').read_text(encoding='utf-8') if (root/'full_pytest_selected.log').exists() else ''
    result=next((s for s in reversed(log.splitlines()) if 'passed' in s and 'subtests passed' in s),'测试未完成')
    lines+=['',f'完整回归：`{result}`。']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files=[root/'summary.json',root/'before_predictive_feedback.py',root/'before_model_observer.py',
        directory/'protocol.json',directory/'recorded_forecast_review.json',root/'candidate_double_weight_model_observer.py',
        root/'candidate_covariance_only_model_observer.py',
        *[directory/(s['name']+'.json') for s in specs],*[root/'paired'/(s['name']+'.json') for s in specs],
        *[root/'paired_single_weight'/(s['name']+'.json') for s in specs]]
    files.extend(Path(p) for p in ['backend/pid_control/model_observer.py','backend/pid_control/predictive_feedback.py',
        'tools/run_live_historical_mpc_trial.py','tools/refine_model_learning.py','tools/report_model_learning.py',
        'tests/test_model_observer.py','docs/model_learning_separation_20261110.md'])
    for name in ('full_pytest_selected.log','full_pytest_selected.xml'):
        if (root/name).exists():files.append(root/name)
    write(root/'manifest.json',dict(hardware_requested=False,physical_performance_validated=False,
        hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True)
    run(p.parse_args().root)
