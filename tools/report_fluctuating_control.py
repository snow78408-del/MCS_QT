"""Report paired offline results without replacing real experimental outcomes."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from tools.offline_fluctuating_control import read,write


def aggregate(rows: list[dict]) -> dict:
    result={}
    for method in ('before','after'):
        moves=np.concatenate([np.diff(np.array([q for _,q in r[method]['commands']]),axis=0) for r in rows])
        magnitudes=np.max(abs(moves),axis=1) if len(moves) else np.array([])
        result[method]=dict(
            mean_case_mae_um=float(np.mean([r[method]['late_mae_um'] for r in rows])),
            mean_case_band_fraction=float(np.mean([r[method]['late_band_fraction'] for r in rows])),
            transactions=sum(r[method]['transactions'] for r in rows),
            failed_proposals=sum(r[method]['failed_proposals'] for r in rows),
            cases_at_least_90_percent_in_band=sum(r[method]['late_band_fraction']>=.9 for r in rows),
            maximum_case_p95_solve_ms=max(r[method]['solve_p95_ms'] for r in rows),
            encoded_move_max_ul_min=float(magnitudes.max()) if len(moves) else 0.,
            encoded_move_min_nonzero_ul_min=float(magnitudes.min()) if len(moves) else 0.,
            encoded_moves_over_3_ul_min=int(np.sum(magnitudes>3.)))
    differences=[r['after']['late_mae_um']-r['before']['late_mae_um'] for r in rows]
    result.update(improved_cases=sum(d<-1e-6 for d in differences),
        unchanged_cases=sum(abs(d)<=1e-6 for d in differences),regressed_cases=sum(d>1e-6 for d in differences))
    return result


def report(root: Path) -> None:
    rows=read(root/'paired_v2/results.json')['cases']
    if len(rows)!=8:raise ValueError('all eight declared cases must finish before reporting')
    protocol=read(root/'paired_v2/protocol.json')
    waves=protocol['training_waves']+[read(root/'paired_v2/verification_wave.json')]
    summary={split:aggregate([r for r in rows if split=='all' or r['split']==split])
        for split in ('all','development','chronological_verification')}
    summary['earlier_v1_all']=aggregate(read(root/'paired_full/results.json')['cases'])
    summary['hardware_requested']=False
    summary['physical_counterfactual_replay']=False
    write(root/'comparison_summary.json',summary)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#637381','#087f8c']
    fig,axes=plt.subplots(3,1,figsize=(11,10),layout='constrained',sharex=True)
    x=np.arange(len(rows));labels=[r['name'].replace('train-','D: ').replace('verify-','V: ') for r in rows]
    for ax,key,title in zip(axes,['late_mae_um','late_band_fraction','transactions'],
            ['Mean absolute error (conditional um)','Fraction of ten-second means within +/-1 um','Pump transactions (simulated)']):
        for j,method in enumerate(('before','after')):
            values=[r[method][key] for r in rows]
            ax.bar(x+(j-.5)*.34,values,width=.32,color=colors[j],label=['Before','Revised'][j])
        ax.set_ylabel(title);ax.axvline(3.5,color='.6',ls='--');ax.grid(axis='y',alpha=.2)
    axes[0].legend(ncols=2)
    axes[-1].set_xticks(x,labels,rotation=20,ha='right')
    fig.suptitle('Paired offline tests: curved plant + recorded fluctuations\n'
        'D: development; V: chronological parameter checks; simulated outcomes')
    for extension in ('png','svg'):fig.savefig(root/f'paired_comparison.{extension}',dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(3,1,figsize=(11,8),layout='constrained')
    for ax,wave in zip(axes,waves):
        p=wave['periods'];times=np.array([v['window_end']-p[0]['window_start'] for v in p])
        values=np.asarray(wave['values_um'])
        ax.plot(times,values,'o-',ms=4,lw=1.4,color=colors[1],label='Recorded mean, before any action')
        trend=values-np.array(wave['detrended_wave_um'])
        ax.plot(times,trend,'--',color='.45',label='Linear trend removed only for disturbance simulation')
        ax.set_title(f"{wave['source']}: {len(p)} periods; {wave['direction_changes']} direction reversals")
        ax.set_ylabel('Conditional diameter (um)');ax.grid(alpha=.2)
    axes[0].legend(fontsize=8);axes[-1].set_xlabel('Period end relative to source cohort start (s)')
    fig.suptitle('Real constant-flow observations: preserve fluctuations and reversals')
    for extension in ('png','svg'):fig.savefig(root/f'recorded_fluctuations.{extension}',dpi=180)
    plt.close(fig)

    fig,axes=plt.subplots(2,4,figsize=(17,7),layout='constrained',sharey=True)
    for ax,row in zip(axes.flat,rows):
        for j,method in enumerate(('before','after')):
            trace=row[method]['trajectory']
            ax.plot([t['t'] for t in trace],[t['error_um'] for t in trace],'.-',ms=3,lw=1.,
                color=colors[j],label=['Before','Revised'][j])
        ax.axhspan(-1.,1.,color='#b6d7a8',alpha=.3)
        ax.axhline(0.,color='.5',lw=.5);ax.grid(alpha=.15);ax.set_title(row['name']);ax.set_xlabel('Time (s)')
    axes[0,0].legend();axes[0,0].set_ylabel('Measured minus target (um)');axes[1,0].set_ylabel('Measured minus target (um)')
    fig.suptitle('All declared synthetic trajectories, including failures to reach target\n'
        'Points: decision-window means; scoring uses a common regular ten-second grid')
    for extension in ('png','svg'):fig.savefig(root/f'decision_trajectories.{extension}',dpi=180)
    plt.close(fig)

    lines=['# 曲线与自然波动：离线控制优化结果','',
        '本次没有连接相机或泵，没有改变原实验的成绩。所有尺寸沿用原50×50μm条件换算。','',
        '保留非线性曲率、周期波动和短暂反向。主要修正是：未来调泵的重启瞬态也进入MPC轨迹，'
        '对比无此瞬态与拟合瞬态两种未来，用较大误差代价选动作，并按首步实际编码核算完整重启。'
        '单步由预测差距决定，上界6μL/min，没有增加单调方向规则或固定小步。','',
        '## 数据','',
        '| 来源 | 首动作前完整周期 | 均值最小–最大μm | 方向反转次数 | 平均周期CV% |',
        '| --- | ---: | ---: | ---: | ---: |']
    for w in waves:
        lines.append(f"| {w['source']} | {len(w['periods'])} | {min(w['values_um']):.3f}–{max(w['values_um']):.3f} | "
            f"{w['direction_changes']} | {w['mean_cv_percent']:.3f} |")
    lines+=['','出口故障块round2_optimized_target72p5_run01整块排除，原始数据保留。'
        '波动来源允许CV超过10%的有效周期，这些周期不作为合格目标窗口。'
        '每段去除一次线性趋势后保留波形，仿真采用反射拼接；源时间、原值、趋势及SHA256在protocol/verification_wave中。','',
        '## 配对结果','',
        '每例360秒，双方使用相同初值、历史曲线、观察残差、流量域、最大步幅和泵编码；'
        '被控对象独立逐秒积分，增加声明的增益、惯性、延迟、曲率、漂移与重启偏差。'
        '末段分数取结束于180、190、…、360秒的19个10秒均值（覆盖171–360秒）。',
        '离线域为Q1 20–100、Q2 5–25μL/min、总量≤125、Q1≥2Q2；未施加现场联合路径。'
        '这比最新实机局部路径的Q1上界58更宽，只用于两算法共同压力测试，不授权扩大实机域。',
        '', '| 情景 | MAE旧→新μm | ±1μm比例旧→新 | 事务旧→新 |', '| --- | ---: | ---: | ---: |']
    for r in rows:
        a,b=r['before'],r['after']
        lines.append(f"| {r['name']} | {a['late_mae_um']:.3f}→{b['late_mae_um']:.3f} | "
            f"{a['late_band_fraction']:.1%}→{b['late_band_fraction']:.1%} | {a['transactions']}→{b['transactions']} |")
    for split,title in [('development','开发4例'),('chronological_verification','后续波形4例'),('all','全部8例')]:
        a,b=summary[split]['before'],summary[split]['after']
        lines+=['',f"{title}按案例等权MAE {a['mean_case_mae_um']:.4f}→{b['mean_case_mae_um']:.4f}μm；"
            f"±1μm比例 {a['mean_case_band_fraction']:.2%}→{b['mean_case_band_fraction']:.2%}；"
            f"事务 {a['transactions']}→{b['transactions']}。"]
    new=summary['all']['after']
    lines+=['',f"新方案{new['transactions']}次编码后调流，单次最大通道变化的范围为"
        f"{new['encoded_move_min_nonzero_ul_min']:.3f}–{new['encoded_move_max_ul_min']:.3f}μL/min；"
        f"其中{new['encoded_moves_over_3_ul_min']}次超过3μL/min。保持、小步和接近上界的动作均由预测代价选择。"]
    oldv1=read(root/'paired_full/results.json')['cases']
    earlier=next(r for r in oldv1 if r['name']=='verify-positive-pulse')
    lines+=['','初版只按拟合瞬态优化，在反向瞬态情景verify-positive-pulse中MAE '
        f"{earlier['before']['late_mae_um']:.3f}→{earlier['after']['late_mae_um']:.3f}μm，出现退步。"
        '该结果保存在paired_full，未删除。最终版本改为两种未来轨迹；最终表也保留全部情景。',
        '',f"最终MAE改善/不变/退步案例数：{summary['all']['improved_cases']}/"
        f"{summary['all']['unchanged_cases']}/{summary['all']['regressed_cases']}。"
        f"新方案末段入带比例≥90%的案例只有{summary['all']['after']['cases_at_least_90_percent_in_band']}/8；"
        '不能将少调泵或平均误差下降记作所有目标已到达。','',
        f"本机各案例求解P95中的最大值，旧约{summary['all']['before']['maximum_case_p95_solve_ms']/1000:.2f}秒，"
        f"新约{summary['all']['after']['maximum_case_p95_solve_ms']/1000:.2f}秒；优化增加了计算量。"
        '测试期间还有其他离线任务并行，这是本次机器负载下的观测，不是实时执行上界。'
        '求解器可能保留失败尝试并采用重新核验的可行计划，不能将没有冻结等同于每次求解收敛。','',
        '这不是新实机轨迹：真实波形只提供扰动，曲率/惯性偏差为人工设定。'
        '后续波形已在此前对话中查看，且中间退步推动了本轮方法修改，属于开发后的时间顺序检查，'
        '不是外部盲测。8个案例不足以说明总体优劣或所有动态下的性能。','',
        '## 原决策状态复核','',
        'recorded_decisions_v2.json重建最新块的实际输入历史，窗口名义预测与归档一致。'
        '原算法两次调泵所在的原始状态，新算法选择保持。后面观测始终属于原始实际动作，'
        '不能视为新方案保持后仍会发生的结果。决策时刻采用归档事务开始或窗口末+0.02秒近似，'
        '不用于时序性能结论。','',
        '## 图与复现','',
        '![真实波动](recorded_fluctuations.png)','', '![配对结果](paired_comparison.png)','',
        '![全部轨迹](decision_trajectories.png)','',
        '命令模板（项目虚拟环境；输出目录必须不存在）：','', '```powershell',
        '.venv/Scripts/python.exe -m tools.offline_fluctuating_control --data-root <实机归档根> '
        '--historical-model <adapted_model.json> --baseline-source <before_predictive_feedback.py> '
        '--output <新的目录> --seconds 360',
        '.venv/Scripts/python.exe -m tools.report_fluctuating_control --root <本归档根>', '```','',
        '最终完整pytest：2099 passed、6 subtests passed，159.37秒；1条既有BoTorch数据未标准化警告。'
        '相关32项测试通过；git diff --check通过。完整测试及源码/输入哈希见full_pytest_final.xml、manifest.json；原始结果不回写。']
    (root/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    paths=[root/'before_predictive_feedback.py',root/'after_v1_predictive_feedback.py',root/'after_v2_predictive_feedback.py',
        *[root/part for part in ['paired_v2/results.json','paired_v2/protocol.json','paired_v2/verification_wave.json',
            'paired_full/results.json','recorded_decisions_v2.json']]]
    paths.extend(Path(p) for p in ['backend/pid_control/predictive_feedback.py','backend/pid_control/restart_response.py',
        'tools/offline_fluctuating_control.py','tools/audit_restart_aware_decisions.py','tools/report_fluctuating_control.py',
        'tests/test_restart_aware_mpc.py','tests/test_offline_fluctuating_control.py'])
    data_root=root.parent/'live_validation_20261110_round1'
    model_path=Path(read(data_root/'next_cv10_target72p5_run01/controller_evidence.json')['model_source'])
    paths.extend([model_path,data_root/'observed_response_path_with_restart.json',
        data_root/'round2_optimized_target72p5_run01/operator_annotation.json'])
    for name in ('full_pytest_final.xml','full_pytest_final.log'):
        if (root/name).exists():paths.append(root/name)
    write(root/'manifest.json',dict(hardware_requested=False,physical_performance_validated=False,
        source_sha256={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    report(parser.parse_args().root)
