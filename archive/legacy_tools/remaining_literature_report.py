"""Build the remaining-reference comparison report and scientific figures."""
from __future__ import annotations

import argparse
import html
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.endpoint_precision_review import read,write,sha


def table(headers,rows):
    return '<table><tr>'+''.join('<th>'+html.escape(str(h))+'</th>' for h in headers)+'</tr>'+''.join(
        '<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row)+'</tr>' for row in rows)+'</table>'


def build(root: Path) -> None:
    if (root/'report.html').exists():raise ValueError('Refusing overwrite')
    spectra=read(root/'spectral_results.json')
    workpoints=read(root/'workpoint_trials.json')['runs']
    crossings=read(root/'crossing_trials.json')['runs']
    identity=read(root/'actual_crossing_status.json')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Microsoft YaHei'
    fig,axes=plt.subplots(7,1,figsize=(12,12),sharex=True)
    for ax,q in zip(axes,(40,50,60,70,80,90,100)):
        with np.load(root/f'Q{q}_optical_proxies.npz',allow_pickle=False) as d:
            t,y=d['time_s'],d['local_phase_contrast']
            # This is only a display of equal one-second bins, never input to
            # the timestamp-domain spectral calculation.
            centers,values=[],[]
            for second in range(300):
                mask=(t>=second)&(t<second+1)
                if mask.any():centers.append(second+.5);values.append(float(np.median(y[mask])))
            ax.plot(centers,values,color='#236b8e',lw=1)
            ax.set_ylabel(f'Q{q}/20')
            for left,right in ((0,30),(180,210),(270,300)):ax.axvspan(left,right,color='#ecb54c',alpha=.15)
            ax.grid(alpha=.15)
    axes[0].set_title('固定下游窗口的光学相区对比：每秒中位数仅用于显示')
    axes[-1].set_xlabel('记录时间 / s')
    fig.text(.07,.01,'浅黄色为100Hz突发段。纵轴为灰度对比，不是直径、流量或已识别泵脉动。',fontsize=10)
    fig.tight_layout(rect=(0,.035,1,1));fig.savefig(root/'optical_time_traces.png',dpi=140);plt.close(fig)
    q80=[r for r in spectra['optical_spectra'] if r['q1']==80 and r['signal']=='local_phase_contrast' and r.get('frequency_hz')]
    fig,ax=plt.subplots(figsize=(10,4))
    for r in q80:
        frequency=np.array(r['frequency_hz']);power=np.array(r['normalized_power'])
        mask=frequency<=1.
        ax.plot(frequency[mask],power[mask],label=f"{r['start_s']:.0f}–{r['stop_s']:.0f}s")
    ax.axvline(.05,color='#a74646',ls='--',label='10s指令采样示例上限0.05Hz')
    ax.set_xlabel('频率 / Hz');ax.set_ylabel('归一化Lomb–Scargle功率')
    ax.set_title('80/20光学代理的分段低频谱：不作泵原因归因')
    ax.legend(fontsize=9,ncol=3);ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(root/'Q80_low_frequency.png',dpi=150);plt.close(fig)
    body='<h1>其余文献借鉴：工作点余量、跨帧统计与波动诊断</h1><p>2026-11-07，纯离线。不连接设备、不改正式标定或默认BO/MPC。新增研究结果不代表实机精度已提高。</p>'
    body+='<h2>1. 稳定区内部的工作点选择</h2><p>按声明的Q1/Q2扰动盒，计算到未知/失效网格单元、缺失网格和实验硬边界的余量。只有目标带内、模型支持且余量足够的点才建议；没有合适点时返回空，不选择未知区兜底。有限网格内部的连续支持仍是假设，不是实测流态边界。</p>'
    body+=table(['合成场景','方法','扰动Q1/Q2','选择点','扰动后目标/质量/实验约束同时合格比例'],[
        (r['scenario'],r['method'],r['perturbation'],r['point'],f"{r['mean_qualified_fraction']:.1%}" if r.get('mean_qualified_fraction') is not None else '无可选点') for r in workpoints])
    body+='<p>每个比较使用3个固定种子、每种子1000个矩形均匀扰动。稳定场景两方法均100%；分离区例子的改善主要来自避开实验流量边界；锐利质量边界例子验证避开CV跃迁。区域标签使用已知合成真值以单独测试选点，不能据此声称本机稳定区已辨识。</p>'
    body+='<h2>2. 每条合格轨迹只测一次过线</h2><p>使用实际相邻帧dt换算独立速度上界。相区未接受、缺少独立速度来源、视野变化或允许位移超过半个可见滴间距时，不确认身份。过线时间保留观察括号，并单独给出线性运动假设下的估计；统计保存在有界窗口。</p>'
    body+=table(['合成帧率','帧候选总数','合格图像过线数','真值过线数','歧义步骤'],[
        (r['frame_rate_hz'],r['frame_candidate_count'],r['qualified_image_crossings'],r['expected_true_gate_crossings'],r['ambiguous_steps']) for r in crossings])
    body+='<p>100/20Hz在同一合成过程中均计10次过线，避免2496/498个重复框被当成不同滴；2Hz下拒绝身份。七档真实数据仍缺独立运动界和在线相区资格，合格过线数保持0，物理生成数为未知，不能把0解释成未生成。</p>'
    body+=table(['真实流量Q1/20','已有1Hz帧候选总数','合格图像过线','物理生成总数'],[(r['q1'],r['diagnostic_frame_candidates'],r['qualified_image_crossings'],'未知') for r in identity])
    body+='<h2>3. 七档92,436帧的变采样率波动分析</h2><p>核对已登记换泵后来源、manifest和原扶正缓存哈希，使用存储的主机单调时钟。100Hz突发与20Hz基础段分开，长缺口再分段；不做零填补或把非均匀数据直接FFT。保留局部相区对比和整体亮度两个光学代理，独立分析已有1Hz条件直径序列。</p>'
    body+='<img style="width:100%" src="optical_time_traces.png"><img style="width:100%" src="Q80_low_frequency.png">'
    body+='<p>多数40/50档高频主峰解释的方差较低，不能据最高峰强行命名泵周期。部分70/80等高档时段出现低频结构，若峰在搜索下界、周期不足3次或功率弱，会明确标记。可能原因包括液丝/液滴通过、光学变化、混叠和真实过程变化，现有证据不能确定泵致波动。</p>'
    body+='<p>时间曲线中也可见台阶和持续水平变化；台阶本身就会产生低频谱能量。“周期候选”只表示谱形需要复核，不证明稳定振荡或泵步进频率。</p>'
    body+='<p>0.05Hz仅是10秒指令采样的示例上限，不是已辨识闭环带宽；低于该值也不证明MPC能消除，高于该值不能靠更频繁写指令宣称解决。</p>'
    for q in (40,50,60,70,80,90,100):
        rr=[r for r in spectra['optical_spectra'] if r['q1']==q and r['signal']=='local_phase_contrast']
        body+=f'<details><summary>Q{q}/20：各采集段光学代理结果</summary>'+table(
            ['时间段/s','采样模式','状态','主峰Hz','归一化功率','限制标记'],[
                (f"{r['start_s']:.2f}–{r['stop_s']:.2f}",r['acquisition_mode'],r['status'],
                 f"{r['dominant_frequency_hz']:.4f}" if r.get('dominant_frequency_hz') else '—',
                 f"{r['normalized_peak_power']:.3f}" if r.get('normalized_peak_power') is not None else '—',
                 ', '.join(r.get('reliability_flags',[]))) for r in rr])+'</details>'
    body+='<h2>仍需实测的部分</h2><p>独立流速/运动界、实际泵步进频率或压力/流量传感器同步记录、已核验标尺和双输入响应，才能完成泵原因归因与实机工作点/控制带宽验证。当前不生成新的正式MPC范围或自动控制设置。</p>'
    body+='<p>参考：<a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC10694034/">稳定边界距离论文</a> · <a href="https://github.com/ottobonn/DropletTracker">DropletTracker歧义语义</a> · <a href="https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lombscargle.html">SciPy Lomb–Scargle</a> · <a href="https://sauretlab.umd.edu/publications/2014_Li_LabChip_SyringePumps_FlowRateFluctuations_AllAqueous.pdf">注射泵波动论文</a></p>'
    body+='<p><a href="spectral_results.json">完整频谱与来源</a> · <a href="workpoint_trials.json">工作点扰动对照</a> · <a href="crossing_trials.json">轨迹统计对照</a> · <a href="validation.json">验证记录</a></p>'
    (root/'report.html').write_text('<meta charset="utf-8"><title>其余文献离线优化</title><style>body{font:16px/1.65 system-ui;max-width:1200px;margin:35px auto;padding:0 20px;color:#182334}table{border-collapse:collapse;width:100%;margin:15px 0}th,td{border:1px solid #cbd5df;padding:7px;text-align:left}th{background:#edf4f9}details{margin:15px 0}</style>'+body,encoding='utf-8')
    write(root/'report_provenance.json',dict(report_implementation_sha256=sha(Path(__file__)),
        hardware_requested=False,raw_frames=spectra['raw_frames'],production_defaults_changed=False))
    print('Remaining-reference report and figures saved',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);build(p.parse_args().root)
