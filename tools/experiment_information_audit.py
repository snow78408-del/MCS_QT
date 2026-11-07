"""Offline information/budget audit of the proposed eight-block Q1 experiment."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.analyze_q2_v2 import read_json, write_json, sha256


def planned_blocks() -> list[dict]:
    definitions = [
        ('C0', [67.5, 22.5], [67.5, 22.5], 'training'),
        ('X20_up', [60, 20], [75, 20], 'training'),
        ('X25_down', [75, 25], [60, 25], 'training'),
        ('X25_up', [60, 25], [75, 25], 'training'),
        ('X20_down', [75, 20], [60, 20], 'training'),
        ('C1', [67.5, 22.5], [67.5, 22.5], 'training'),
        ('V_up', [65, 22.5], [70, 22.5], 'validation'),
        ('V_down', [70, 22.5], [65, 22.5], 'validation'),
    ]
    return [dict(id=name, before=q0, after=q1, role=role, duration_per_stage_s=300.)
            for name, q0, q1, role in definitions]


def flow_features(q: list) -> np.ndarray:
    a, b = (np.array(q, float)-[67.5, 22.5])/[7.5, 2.5]
    return np.array([a, b, a*b])


def design_diagnostics(blocks: list[dict]) -> dict:
    training = [b for b in blocks if b['role'] == 'training']
    if not training:
        raise ValueError('Training blocks required')
    features = np.vstack([flow_features(b[k]) for b in training for k in ('before', 'after')])
    ordinary = np.column_stack([np.ones(len(features)), features])
    # Remove a separate unknown offset for every refill block. Between-block
    # differences then cannot masquerade as identifiable within-block effects.
    within = features.reshape(-1, 2, 3)
    within = (within-within.mean(axis=1, keepdims=True)).reshape(-1, 3)
    stage = np.tile([-.5, .5], len(training))
    with_stage = np.column_stack([within, stage])
    values = np.linalg.svd(within, compute_uv=False)
    identifiable = {}
    for i, name in enumerate(('q1', 'q2', 'q1_q2_interaction')):
        target = np.eye(3)[i]
        residual = target-within.T @ np.linalg.lstsq(within.T, target, rcond=None)[0]
        identifiable[name] = bool(np.linalg.norm(residual) < 1e-8)
    q1_counts = {}
    for q2 in (20., 25.):
        q1_counts[str(q2)] = {
            direction: int(sum(b['before'][1] == q2 == b['after'][1]
                               and np.sign(b['after'][0]-b['before'][0]) == sign for b in training))
            for direction, sign in [('up', 1), ('down', -1)]}
    return dict(training_ids=[b['id'] for b in training], training_blocks=len(training),
                static_rank=int(np.linalg.matrix_rank(ordinary)), static_columns=4,
                block_adjusted_flow_rank=int(np.linalg.matrix_rank(within)), flow_columns=3,
                block_adjusted_identifiable=identifiable,
                flow_and_common_stage_rank=int(np.linalg.matrix_rank(with_stage)),
                singular_values=values.tolist(), directional_repeats=q1_counts,
                centers=[b['id'] for b in training if b['before'] == b['after']],
                note='Interaction is difference of Q1 slopes across Q2; arbitrary block-specific slopes remain unresolved')


def budget(block: dict, startup_s: float = 45., transition_s: float = 60.) -> dict:
    q0, q1 = np.asarray(block['before'], float), np.asarray(block['after'], float)
    duration = float(block['duration_per_stage_s'])
    if not np.isfinite([*q0, *q1, duration, startup_s, transition_s]).all() or np.any(q0 <= 0) or np.any(q1 <= 0):
        raise ValueError('Positive finite flows required')
    if duration <= 0 or startup_s < 0 or transition_s < 0:
        raise ValueError('Invalid time budget')
    nominal = (q0+q1)*duration/60.
    # Same design envelope as the source plan: +.5 each pump, 10 uL margin,
    # Startup and transaction both use the higher setting, preserving the
    # original conservative plan rather than silently tightening its budget.
    upper = ((q0+q1+1.)*duration + (np.maximum(q0, q1)+.5)*startup_s
             + (np.maximum(q0, q1)+.5)*transition_s)/60.+10.
    return dict(id=block['id'], nominal_ul=nominal.tolist(), upper_ul=upper.tolist(),
                below_900_ul=bool(np.all(upper <= 900)), hardware_executable=False)


def historical_background(points: list[dict], date: str = '20261026') -> dict:
    rows = [r for r in points if r['date'] == date and r['window'] == 'tail'
            and not r['excluded'] and r['value'] is not None]
    shams = []
    for block in sorted({r['block'] for r in rows}):
        members = sorted([r for r in rows if r['block'] == block], key=lambda r: r['uid'])
        if len(members) == 2 and all(members[0][q] == members[1][q] for q in ('q1', 'q2')):
            shams.append(dict(block=block, difference_px=members[1]['value']-members[0]['value']))
    changes = [r['difference_px'] for r in shams]
    # Both shift and spread matter; a zero sample SD does not mean no background.
    envelope = max(map(abs, changes)) if changes else None
    return dict(date=date, same_flow_blocks=shams, samples=len(changes),
                maximum_absolute_shift_px=envelope,
                sample_sd_px=float(np.std(changes, ddof=1)) if len(changes) >= 2 else None,
                measurement_noise_separated=False,
                note='Historical observed stop/start differences, not a future bound or a causal correction')


def run(points_path: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    blocks = planned_blocks()
    full = design_diagnostics(blocks)
    variants = {'full': full}
    for removed in ('C0', 'C1', 'X20_up', 'X20_down', 'X25_up', 'X25_down'):
        variants['without_'+removed] = design_diagnostics([b for b in blocks if b['id'] != removed])
    bg = historical_background(read_json(points_path))
    budgets = [budget(b) for b in blocks]
    scenarios = []
    for slope in (.05, .1, .2, .4):
        effect = slope*15.
        scenarios.append(dict(assumed_abs_q1_slope_px_per_ul_min=slope, change_for_15_ul_min_px=effect,
                              above_historical_sham_envelope=None if bg['maximum_absolute_shift_px'] is None
                              else effect > bg['maximum_absolute_shift_px']))
    output.mkdir(parents=True)
    write_json(output/'audit.json', dict(designs=variants, background=bg, sensitivity_scenarios=scenarios,
               budgets=budgets, plan=blocks, points_sha256=sha256(points_path),
               runner_sha256=sha256(Path(__file__)), hardware_executable=False,
               human_endpoint_precision_available=False, control_authorized=False))
    lines = ['# 八轮方案信息量与资源核查', '',
             '结论：保留6轮辨识/参考＋2轮验证，暂不增加专门Q2切换，也不因设计矩阵满秩而删去反向或中心轮。'
             '本文件是离线设计核查，不是可执行采集配置。', '',
             '## 能辨识什么', '',
             f'不考虑轮次偏移时，截距/Q1/Q2/交互矩阵秩为{full["static_rank"]}/4。'
             f'允许每次补液有独立偏移后，流量部分秩为{full["block_adjusted_flow_rank"]}/3：'
             '可辨识两个Q2水平内的Q1局部作用及其差异，Q2绝对主效应与轮次偏移混淆。'
             '共同第二段偏移可以作为敏感性模型加入，但不能假定所有工况的停启效应相同。', '',
             '因此主交付应是“Q2=20和25时，Q1上/下调的方向与幅度是否重复”，'
             '二维静态曲面仍只作附加比较。块特异的响应斜率、非线性漂移和真实迟滞不由此设计独立识别。', '',
             '|删除轮次|静态秩|消除轮次偏移后秩|丢失的信息|', '|---|---:|---:|---|']
    for name, result in variants.items():
        if name == 'full':
            continue
        removed = name.removeprefix('without_')
        loss = '失去早晚中心对照的一端' if removed.startswith('C') else '该Q2水平失去一个方向，角点独立重复减少'
        lines.append(f'|{removed}|{result["static_rank"]}/4|{result["block_adjusted_flow_rank"]}/3|{loss}|')
    lines += ['', '秩不下降不等于这轮冗余。两次反向配对能检查方向一致性；'
              '两次中心能观察早晚变化。验证两轮完全不用于设计拟合或主方法选择。', '',
              '## 历史背景与可分辨变化', '',
              f'26日同值停启、前后末120秒的合格阶段中位数差共{bg["samples"]}组：', '',
              '|轮次|后段−前段 px|', '|---|---:|']
    for r in bg['same_flow_blocks']:
        lines.append(f'|{r["block"]}|{r["difference_px"]:+.3f}|')
    lines += ['', f'最大绝对差={bg["maximum_absolute_shift_px"]} px；组间样本标准差={bg["sample_sd_px"]} px。'
              '这包含过程与测量变化，不是独立测量噪声，也不是下一次实验的上界，不能用4组数据承诺统计功效。', '',
              '|假设Q1斜率绝对值 px/(μL/min)|15 μL/min输入差对应px|超过历史最大同值差|', '|---|---:|---|']
    for r in scenarios:
        lines.append(f'|{r["assumed_abs_q1_slope_px_per_ul_min"]}|{r["change_for_15_ul_min_px"]:.2f}|{r["above_historical_sham_envelope"]}|')
    lines += ['', '这些斜率是假设，不是已知Q1增益。独立端点参考尚未完成，因此不填写精确最小可检测效应。'
              '若变化仅约1像素，不能仅凭该幅度宣布可分辨，应结合重复方向、独立端点参考与当天背景；'
              '不为追求显著性扩大流量范围或追加轮次。', '',
              '## 采集资源复核', '',
              '|轮次|45秒启动＋60秒切换油上界μL|水上界μL|每路≤900μL|', '|---|---:|---:|---|']
    for r in budgets:
        lines.append(f'|{r["id"]}|{r["upper_ul"][0]:.3f}|{r["upper_ul"][1]:.3f}|{r["below_900_ul"]}|')
    total = np.sum([b['upper_ul'] for b in budgets], axis=0)
    lines += ['', f'8轮设计包络总量：油{total[0]/1000:.3f}mL、水{total[1]/1000:.3f}mL。'
              '每轮重新补满，死体积/排气/独立试采另计。正式观测80分钟；3–4小时是单次工作预算，不是完成项目的承诺。', '',
              '## 明确的执行与分析顺序', '',
              '1. 先完成当前端点盲复核；新视野仍须重新做可见性与标尺登记。',
              '2. 保持原八轮顺序与预声明时窗。前6轮完成后停泵冻结；7/8轮不参与拟合。',
              '3. Q1响应按每轮后末窗−前末窗报告，上/下调按输入方向对齐，并保留每轮原差值；'
              '不得把段内帧数当独立实验数。中心同值差只作背景参照，不直接从所有响应中扣除。',
              '4. 对端点0.02/0.03/0.04口径报告响应方向敏感性；人工误差与参数敏感性分开。',
              '5. 记录出口状态的实际时刻、首次通液时间、累计泵运行时间、累计名义体积。'
              '起点不明就记未知，不能用模型残差倒推。',
              '6. 当前新工况白名单、固定启动计时和非Q2冻结检查点仍需适配与离线预检；'
              '本核查不改变它们，也不自动启动设备。']
    (output/'实验补缺口建议.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'rank={full["static_rank"]}/4; block-adjusted={full["block_adjusted_flow_rank"]}/3; shams={bg["samples"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--points', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.points, args.output)
