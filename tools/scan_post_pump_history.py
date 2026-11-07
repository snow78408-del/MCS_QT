"""Inventory registered post-pump data and fit date-local response candidates."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import read,write,build_pairs,fit_model,record


def kind(q0: np.ndarray,q1: np.ndarray) -> str:
    changed=abs(q1-q0)>1e-6
    return 'joint' if changed.all() else 'q1_only' if changed[0] else 'q2_only' if changed[1] else 'sham'


def scan(root: Path,reuse: Path,output: Path) -> None:
    if output.exists():raise ValueError('Refusing overwrite')
    cross=root/'cross_domain_project_20261024'
    historical=cross/'offline_completion_20261024/cross_date_1hz_curated.json'
    source_manifest=cross/'source_manifest.json'
    data=read(historical);stages=deepcopy(data['stages'])
    recent=read(reuse/'today_block_statistics.json')
    session_paths={}
    for b in recent:
        p=reuse.parent/'captures'/b['session']/'session_summary.json';ss=read(p);session_paths[b['block']]=str(p)
        for i,segment in enumerate(ss['segments']):
            stages.append(dict(uid=f"20261026_{b['block']}_{i+1}",date='20261026',block=b['block'],
                q1=segment['q1_ul_min'],q2=segment['q2_ul_min'],exclusion=None,
                original_role=b['role'],measurement_domain='20261026_5hz_phase_scale2',
                bins={'main':[dict(t=j*10+5,value=v['value'] if v['qualified'] else None) for j,v in enumerate(b['bins'][i])]}))
    if len({s['uid'] for s in stages})!=len(stages):raise ValueError('Duplicate stage identities')
    inventory=[]
    for s in stages:
        values=np.array([b['value'] if b['value'] is not None else np.nan for b in s['bins']['main']],float)
        def median(a):return float(np.nanmedian(a)) if np.isfinite(a).any() else None
        inventory.append(dict(uid=s['uid'],date=s['date'],block=s['block'],q1=s['q1'],q2=s['q2'],
             exclusion=s.get('exclusion'),qualified_bins=int(np.isfinite(values).sum()),
             middle_median_px=median(values[6:18]),tail_median_px=median(values[18:]),
             original_role=s.get('original_role','historical_development'),
             measurement_domain=s.get('measurement_domain','historical_1hz_registered_profile'),
             chip_id=None if s['date']!='20261026' else 'new_chip_20261026_01',
             physical_diameter_available=False))
    pairs,excluded=build_pairs(stages,'main')
    transitions=[]
    for p in pairs:
        transitions.append(dict(uid=p['uid'],date=p['date'],block=p['block'],kind=kind(p['q0'],p['q1']),
            q_before=p['q0'].tolist(),q_after=p['q1'].tolist(),baseline_px=p['base'],
            middle_effect_px=float(np.nanmedian(p['post'][6:18])-p['base']),
            tail_effect_px=float(np.nanmedian(p['post'][18:])-p['base'])))
    models={};folds=[]
    for date in sorted({s['date'] for s in stages}):
        # Preserve latest validation roles: fit latest candidate only on the original training blocks.
        train=[p for p in pairs if p['date']==date and kind(p['q0'],p['q1'])!='sham'
               and (date!='20261026' or p['block'] in ('R_train','F_train'))]
        if not train:continue
        model=fit_model(train)
        identified=[bool(np.any(abs(np.array(model['excitation_vectors'])[:,i])>1e-6)) for i in (0,1)]
        models[date]=dict(model=model,identified_q1=identified[0],identified_q2=identified[1],
                         coefficient_unit='log length / log flow',date_is_not_chip_identity=True)
        for p in train:
            other=[t for t in train if t['group']!=p['group']]
            if other:folds.append(record(p,fit_model(other),'same_date_whole_block_out'))
    # Audit raw session summaries independently of curated measurements. Do not
    # invent pump dates from filesystem modification time or count retries as new independent blocks.
    raw_paths=subprocess.run(['rg','--files',str(root),'-g','session_summary.json'],capture_output=True,text=True,check=True).stdout.splitlines()
    known_dirs={str((Path(f['image']).parent.parent if Path(f['image']).parent.name=='frames' else Path(f['image']).parent).resolve()).casefold() for s in read(source_manifest)['stages'] for f in s['frames']}
    known_dirs.update(str(Path(p).parent.resolve()).casefold() for p in session_paths.values())
    summaries=[]
    for name in raw_paths:
        p=Path(name);s=read(p)
        parent=str(p.parent.resolve()).casefold()
        completed=s.get('result_layers',{}).get('run_completed',s.get('completed'))
        classification=('synthetic_fixture' if 'synthetic' in parent else 'registered_source' if parent in known_dirs
                        else 'incomplete_or_failed' if completed is False else 'completed_additional_or_alias')
        summaries.append(dict(path=str(p),source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),classification=classification,
            linked_by_frame_directory=parent in known_dirs,completed=s.get('result_layers',{}).get('run_completed',s.get('completed')),
            raw_frames=(s.get('frame_facts') or {}).get('saved'),
            segment_flows=[[v.get('q1_ul_min'),v.get('q2_ul_min')] for v in s.get('segments',[])],
            scope='metadata inventory; unmatched may be failed/repeated/preflight/nested or uncatalogued; no automatic pooling'))
    output.mkdir(parents=True)
    write(output/'stage_inventory.json',inventory);write(output/'transition_inventory.json',transitions)
    write(output/'excluded_pairs.json',excluded);write(output/'session_summary_inventory.json',summaries)
    write(output/'local_models.json',models);write(output/'block_holdout_scores.json',folds)
    summary=dict(stage_count=len(stages),dates=sorted({s['date'] for s in stages}),
                 stage_counts=dict(Counter(s['date'] for s in stages)),eligible_pair_kinds=dict(Counter(t['kind'] for t in transitions)),
                 excluded_pairs=len(excluded),session_summaries=len(summaries),unlinked_summaries=sum(not r['linked_by_frame_directory'] for r in summaries),
                 pump_boundary='Pump hardware README records replacement-pump communication on 2026-09-28; exact physical replacement time not established. All registered October dates included.',
                 source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [historical,source_manifest,reuse/'today_block_statistics.json',Path(__file__)]},
                 raw_images_remeasured=False,hardware_connected=False)
    write(output/'scan_summary.json',summary)
    lines=['# 换泵后历史扫描与Q1/Q2关系','',
           '硬件README记录9月28日更换后的泵通信成功，精确更换时刻未另行确认。范围依据已有换泵后登记清单（10月8/13/14/16/23日），追加10月26日八轮；不按日期排除已登记数据；有缺壁、覆盖不足等记录按段保留。', '',
           f"共{len(stages)}段，来自{len(summary['dates'])}个日期；历史58段与10月26日16段。复用已有测量，没有重新识别全部原图。", '',
           '|日期|段数|Q1范围μL/min|Q2范围μL/min|', '|---|---:|---|---|']
    for date in summary['dates']:
        rows=[s for s in stages if s['date']==date]
        lines.append(f"|{date}|{len(rows)}|{min(s['q1'] for s in rows):g}–{max(s['q1'] for s in rows):g}|{min(s['q2'] for s in rows):g}–{max(s['q2'] for s in rows):g}|")
    lines+=['','## 日期局部动态拟合','','模型：log(L/L基线)=[g1·log(Q1/Q1基线)+g2·log(Q2/Q2基线)]×一阶响应。L为候选像素滴长，不是物理直径。各日期独立拟合；10月26日只用原训练轮，验证轮仍单列。日期也不等于芯片身份。','','|日期|Q1增益|Q2增益|τ秒|延迟秒|输入秩|','|---|---:|---:|---:|---:|---:|']
    for date,v in models.items():
        m=v['model'];g1=f"{m['coefficients'][0]:.4f}" if v['identified_q1'] else '未激励'
        g2=f"{m['coefficients'][1]:.4f}" if v['identified_q2'] else '未激励'
        lines.append(f"|{date}|{g1}|{g2}|{m['tau']:g}|{m['delay']:g}|{m['excitation_rank']}|")
    lines+=['','## Q1单独变化的直接证据','','|日期/块|Q1前→后（Q2固定）|中期长度变化px|末段变化px|','|---|---|---:|---:|']
    for t in transitions:
        if t['kind']=='q1_only':lines.append(f"|{t['date']}/{t['block']}|{t['q_before'][0]:g}→{t['q_after'][0]:g}（{t['q_before'][1]:g}）|{t['middle_effect_px']:+.3f}|{t['tail_effect_px']:+.3f}|")
    lines+=['','## 完整性与使用范围','',f"可进入既有覆盖门槛的相邻转换分类：{summary['eligible_pair_kinds']}；未通过或有既有排除记录的相邻转换{len(excluded)}个，原因见excluded_pairs.json。所有74段仍在清单，不以模型好坏删除。",'',
            f"另外搜索到{len(summaries)}份session_summary.json，其中{summary['unlinked_summaries']}份不能通过原图父目录直接关联这74段。全部已登记待核对；可能包括失败重录、预检、嵌套目录或未编目的数据，不能声称74段就是磁盘全部采集。",'',
            '历史使用1 Hz原图抽样汇总，10月26日为5 Hz与显式2倍相位强度标定。物理标尺、通道深度和跨芯片对应未统一，因此不把绝对像素尺寸混成一条通用直径曲线。不同来源可用于分批响应、转移诊断和异常研究。', '',
            '所有日期局部参数、按完整补液块留出的预测误差均保存。系数大小只是现有候选测量上的描述，不代表泵流量已独立校准或物理因果真值。']
    (output/'历史扫描结果.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summary)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--reuse',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();scan(a.root,a.reuse,a.output)
