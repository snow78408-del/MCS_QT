"""Report prediction-model feedback separately from closed-loop performance."""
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
    directory=root/'paired';protocol=read(directory/'protocol.json')
    specs=protocol['all_cases_declared_before_run'];rows=[read(directory/(r['name']+'.json')) for r in specs]
    forecast=read(directory/'recorded_forecast_review.json')
    summary={name:aggregate([r for r in rows if name=='all' or (r['split']=='additional_parameter_stress')==(name=='stress')])
        for name in ('all','previous_eight','stress')}
    summary.update(hardware_requested=False,physical_performance_validated=False,
        recorded_prediction_mae_um=forecast['mean_abs_error_um'],default_changed=False,
        independent_recorded_forecast_episodes=len({r['source'] for r in forecast['periods']}),
        recommendation='experimental optional observer; prediction and control results must be assessed separately')
    write(root/'summary.json',summary)
    fig,axes=plt.subplots(2,1,figsize=(12,8),layout='constrained',sharex=True)
    for ax,key,label in zip(axes,['late_mae_um','late_band_fraction'],
            ['Mean absolute error (conditional um)','Fraction of ten-second means within +/-1 um']):
        for j,mode in enumerate(('before','after')):
            ax.bar(np.arange(len(rows))+(j-.5)*.34,[r[mode][key] for r in rows],.32,
                label=['Residual PI in MPC prediction','Feedback-updated prediction model'][j],color=['#637381','#087f8c'][j])
        ax.set_ylabel(label);ax.grid(axis='y',alpha=.2);ax.axvline(7.5,color='.6',ls='--')
    axes[0].legend(ncols=2);axes[0].set_ylim(0,1.25*max(r[m]['late_mae_um'] for r in rows for m in ('before','after')))
    axes[-1].set_xticks(np.arange(len(rows)),[r['name'] for r in rows],rotation=32,ha='right')
    fig.suptitle('Offline closed-loop comparison: model-feedback candidate versus selected prior controller')
    fig.savefig(root/'closed_loop_comparison.png',dpi=180);fig.savefig(root/'closed_loop_comparison.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4),layout='constrained')
    for mode,label,color in [('before','Residual PI','#637381'),('after','Model state observer','#087f8c')]:
        ax.plot(np.arange(len(forecast['periods'])),[r[mode]['error_um'] for r in forecast['periods']],'.-',label=label,color=color)
    ax.axhline(0,color='.5',lw=.5);ax.set_xlabel('Chronological forecast window within each episode')
    ax.set_ylabel('Forecast minus next observed mean (um)');ax.legend();ax.grid(alpha=.2)
    changes=[i-.5 for i in range(1,len(forecast['periods'])) if forecast['periods'][i]['source']!=forecast['periods'][i-1]['source']]
    for cut in changes:ax.axvline(cut,color='.5',ls='--')
    ax.set_title('Recorded fixed-flow history: one-window-ahead forecasts before seeing each sample')
    fig.savefig(root/'recorded_predictions.png',dpi=180);plt.close(fig)
    lines=['# 反馈用于更新MPC预测模型：实现与验证','',
        '本次仅离线操作。新增可选--model-feedback，保留原默认残差PI。',
        '', '## 当前结构与改进结构','',
        '原版本已经是“残差PI修正预测，再由MPC求流量”，没有在MPC之后另加一套PID流量。'
        '新模式明确把反馈用于更新预测模型的两个状态：持续偏差b、衰减扰动z。',
        '', '`D_model(t) = D_nominal(Q_history, t) + b + z * exp(-elapsed/tau_z)`','',
        '实测周期均值与相同源窗口的名义预测比较，以带协方差和有界创新的状态观测器更新b、z。'
        'MPC使用更新后的未来均值曲线；稳态选点也扣除持续偏差b。P/I动作分量为零，流量只由MPC求解。'
        '原始预测、修正预测、创新和状态均可审计。未辨识两通道独立增益、曲率或物理压力时间常数。','',
        '设计参考[非线性偏差消除MPC研究](https://arxiv.org/html/2412.08104v2)。'
        '这是本地的小型增广输出模型，并非论文完整状态空间控制器或稳定性证明的复现。','',
        '## 真实记录的预测核对','',
        f"2个有后续观测的有效块，首6周期作基线，随后{len(forecast['periods'])}个窗口逐一先预测再观察。"
        '原实际工作点始终保留50/20，不提交假设动作。',
        f"下一窗MAE：{forecast['mean_abs_error_um']['before']:.4f}→{forecast['mean_abs_error_um']['after']:.4f}μm。"
        '这些窗口相关，不能视为13次独立实验；只说明预测，不说明新闭环的控制成绩。','',
        '![真实记录预测](recorded_predictions.png)','',
        '## 闭环对照','',
        '12例与上一轮相同的已知波形及参数，独立对象逐秒积分，每例360秒；末段为19个10秒均值。'
        '开发4例重新运行基线；其余8例复用相同确定性仿真的冻结基线轨迹，不作本轮配对耗时结论。',
        '', '| 情景 | MAE旧→模型反馈μm | ±1μm比例 | 事务 |', '| --- | ---: | ---: | ---: |']
    for row in rows:
        a,b=row['before'],row['after']
        lines.append(f"| {row['name']} | {a['late_mae_um']:.4f}→{b['late_mae_um']:.4f} | "
            f"{a['late_band_fraction']:.1%}→{b['late_band_fraction']:.1%} | {a['transactions']}→{b['transactions']} |")
    for split,label in [('previous_eight','既有8例'),('stress','4个压力情景'),('all','全部12例')]:
        result=summary[split];a,b=result['before'],result['after']
        lines+=['',f"{label}：MAE {a['mean_case_mae_um']:.4f}→{b['mean_case_mae_um']:.4f}μm，"
            f"入带比例{a['mean_case_band_fraction']:.2%}→{b['mean_case_band_fraction']:.2%}，"
            f"改善/不变/退步={result['improved_cases']}/{result['unchanged_cases']}/{result['regressed_cases']}。"]
    lines+=['','![完整闭环结果](closed_loop_comparison.png)','',
        '## 采用范围与限制','',
        '保留显式可选模式，不自动替换默认方法。输出偏差更好估计，仍可能把动态失配解释成持久偏差，'
        '进而引导MPC选择不合适的工作点。原数据中的混合两路输入、重启瞬态和慢漂移尚不能分开辨识'
        '独立两路增益；不能靠反馈一次性改整条非线性曲线。','',
        '观察器只接受新鲜有效且满足既有重启排除规则的窗口；失败求解不提交观察器状态。'
        '新增模式不改变流量域、CV≤10%、目标合格与保持、泵事务或停机规则。'
        '与单独训练的残差模型同时启用需要联合设计，因此入口明确拒绝该组合。','',
        '下一步应比较时变模型误差与持续偏差的分离方式，再评价控制收益，而不是仅按下一窗预测误差选型。',
        '', '入口：实验运行器原参数加--model-feedback；本次未运行--live。'
        '完整源码、输入及测试哈希见manifest.json。']
    if (root/'full_pytest.log').exists():
        log=(root/'full_pytest.log').read_text(encoding='utf-8')
        result=next((s for s in reversed(log.splitlines()) if 'passed' in s and 'subtests passed' in s),'测试未完成')
        lines+=['',f'完整回归：`{result}`。']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    files=[root/'before_predictive_feedback.py',directory/'protocol.json',directory/'recorded_forecast_review.json',root/'summary.json',
        *[directory/(s['name']+'.json') for s in specs]]
    files.extend(Path(p) for p in ['backend/pid_control/predictive_feedback.py','backend/pid_control/model_observer.py',
        'tools/run_live_historical_mpc_trial.py','tools/benchmark_model_feedback.py','tools/report_model_feedback.py','tests/test_model_observer.py',
        'docs/model_feedback_20261110.md','backend/pid_control/README.md'])
    for name in ('full_pytest.log','full_pytest.xml'):
        if (root/name).exists():files.append(root/name)
    write(root/'manifest.json',dict(hardware_requested=False,default_changed=False,
        hashes={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
    run(parser.parse_args().root)
