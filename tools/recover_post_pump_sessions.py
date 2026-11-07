"""Resolve missing session links and reuse fixed-geometry hold measurements."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import read, write
from tools.historical_adaptive_prediction import predict


def bin_rows(rows: list, duration: int) -> list:
    result = []
    for start in range(0, duration, 10):
        values = [r['length_px'] for r in rows if start <= r['t'] < start+10 and r['length_px'] is not None]
        result.append(dict(start_s=start, valid_samples=len(values),
                           value=float(np.median(values)) if len(values) >= 5 else None))
    return result


def run(root: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    inventory = read(root/'post_pump_scan_20261027_v2/additional_session_audit.json')
    evidence = {
        'total70_ratios_20261008': ('already_indexed_video_extracts', 'all_20261008_analysis_20261009/process_all_20261008.py'),
        'point2_50_20': ('already_indexed_grid_frames', 'cross_domain_project_20261024/source_manifest.json'),
        'model_validation_group2_20261013': ('already_indexed_grid_frames', 'cross_domain_project_20261024/source_manifest.json'),
        'C_lowQ1_20261016_run01': ('hardware_incident_anomaly_only', 'experiment_20261016/lab_capture_handoff.md'),
        'capture': ('image_degradation_anomaly_only', 'new_chip_B_20261023_170039/measurement_review/复核结论.md'),
        'replacement_H720_20261016_run01': ('recovered_constant_flow', 'experiment_20261016/replacement_H720_20261016_run01/analysis/monitor.json'),
        'replacement_short120_20261016_run01': ('recovered_constant_flow', 'experiment_20261016/replacement_short120_20261016_run01/recognition/results.json'),
    }
    resolved = []
    for item in inventory:
        name = Path(item['path']).parent.name
        status, source = evidence[name]
        p = root/source
        resolved.append(dict(session=item['path'], status=status, evidence=str(p),
                             evidence_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    long_source = root/evidence['replacement_H720_20261016_run01'][1]
    short_source = root/evidence['replacement_short120_20261016_run01'][1]
    long = read(long_source)
    short = read(short_source)
    short_rows = [dict(t=r['t'], length_px=float(np.median([v[2] for v in r['intervals']])) if r['intervals'] else None)
                  for r in short['traces']['0']]
    datasets = []
    for name, rows, duration, source in [('H720', long['rows'], 720, long_source), ('short120', short_rows, 120, short_source)]:
        bins = bin_rows(rows, duration)
        values = [b['value'] for b in bins]
        scores = []
        # Every forecast uses a preceding 60-second baseline and at most 30
        # completed bins. Overlapping origins are not independent experiments.
        for horizon in (10, 30, 60):
            for method in ('last', 'smooth', 'smooth_drift'):
                errors = []
                for origin in range(6, len(values)-horizon//10+1):
                    begin = max(6, origin-20)
                    pre = [v for v in values[begin-6:begin] if v is not None]
                    target = values[origin+horizon//10-1]
                    if len(pre) < 4 or target is None:
                        continue
                    base = float(np.median(pre))
                    estimate = predict(np.full(30, base), base, values[begin:origin], horizon, method)
                    errors.append(estimate-target)
                scores.append(dict(horizon_s=horizon, method=method, targets=len(errors),
                                   rmse_px=float(np.sqrt(np.mean(np.square(errors)))) if errors else None))
        datasets.append(dict(name=name, source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                             bins=bins, scores=scores, measurement_accepted=False,
                             use='fixed-geometry candidate pixel length; constant-flow drift only; no flow gain identification'))
    output.mkdir(parents=True)
    write(output/'resolved_sessions.json', resolved)
    write(output/'constant_flow_data.json', datasets)
    lines = ['# 遗漏会话核对与恒流数据复用', '', '7份会话已分类：3份在旧索引内（视频抽帧或grid_frames目录未被原扫描关联），2份有已记录异常，2份恒流观察恢复已有候选测量。没有增加重复阶跃样本。', '',
             'C run01有脱管记录且发生时间不明；旧R1有切换前开始的亮度退化，作为异常来源保留。两份恒流记录各自使用原来的固定几何，不能跨视野沿用坐标。没有重新选择最平稳窗口，也没有使用旧的假设微米直径。', '',
             '|记录|10秒箱有效/总数|跨度s|最近值RMSE px|平滑RMSE px|漂移外推RMSE px|', '|---|---|---:|---:|---:|---:|']
    for d in datasets:
        for h in (10, 30, 60):
            vals = [x['rmse_px'] for x in d['scores'] if x['horizon_s'] == h]
            formatted = ['—' if v is None else f'{v:.3f}' for v in vals]
            lines.append(f"|{d['name']}|{sum(b['value'] is not None for b in d['bins'])}/{len(d['bins'])}|{h}|"+'|'.join(formatted)+'|')
    lines += ['', '每箱至少5个有效1Hz样本；起始缺测保留。预测仅用过去观测，起点重叠不作为独立重复。恒流数据单独报告，不计入输入阶跃模型的训练或验证样本数。']
    (output/'会话复用结果.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'Resolved {len(resolved)} sessions; recovered {sum(len(d["bins"]) for d in datasets)} bins')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
