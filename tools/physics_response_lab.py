"""Offline dimensionless-input, stable-lag candidates with forward-date selection.

The hydraulic RC analogy constrains response shape, not measured R or C.
Q1/Q2 are pump settings; no phase identity or squeezing regime is assumed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import TIMES, baseline, forecast, write
from tools.historical_adaptive_prediction import load_pairs, fit_past, predict

CANDIDATES = ('ratio_rc', 'ratio_total_rc', 'ratio_total_cascade')
HORIZONS = (10, 30, 60)
TAUS = (10., 30., 60., 120.)
DELAYS = (0., 10., 30.)
BASELINE = 'existing_offset'


def flows(q: list | np.ndarray) -> np.ndarray:
    result = np.asarray(q, float)
    if result.shape != (2,) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError('Two positive finite pump settings required')
    return result


def inputs(q: list | np.ndarray, family: str) -> np.ndarray:
    if family not in CANDIDATES:
        raise ValueError('Unknown physical-structure candidate')
    q = flows(q)
    # Normalisations set units only; they do not impose a measured operating point.
    ratio = (q[1] / q[0]) / (20. / 70.)
    return np.array([ratio] if family == 'ratio_rc' else [ratio, np.log(q.sum() / 90.)])


def response(tau: float, delay: float, cascade: bool = False) -> np.ndarray:
    if not np.isfinite([tau, delay]).all() or tau <= 0 or delay < 0:
        raise ValueError('Positive time constant and nonnegative delay required')
    x = np.maximum(TIMES - delay, 0.) / tau
    # One stable lag, or two identical stable lags in series; no oscillatory pole.
    return 1. - (1. + x if cascade else 1.) * np.exp(-x)


def fit(pairs: list[dict], family: str) -> dict:
    if not pairs:
        raise ValueError('Training transitions required')
    counts = Counter(p['group'] for p in pairs)
    excitation, raw_excitation, targets, weights = [], [], [], []
    for p in pairs:
        excitation.append(inputs(p['q1'], family) - inputs(p['q0'], family))
        raw_excitation.append(np.log(flows(p['q1']) / flows(p['q0'])))
        post = np.asarray(p['post'], float)
        if post.shape != (30,) or not np.isfinite(p['base']) or p['base'] <= 0:
            raise ValueError('Positive baseline and thirty time bins required')
        valid = np.isfinite(post) & (post > 0)
        if not valid.any() or np.any(np.isfinite(post) & (post <= 0)):
            raise ValueError('Invalid measured lengths')
        target = np.full(30, np.nan)
        target[valid] = np.log(post[valid] / p['base'])
        targets.append(target)
        weights.append(np.full(valid.sum(), 1. / (counts[p['group']] * valid.sum())))
    excitation = np.asarray(excitation)
    y = np.concatenate([t[np.isfinite(t)] for t in targets])
    w = np.concatenate(weights)
    grid = []
    for tau in TAUS:
        for delay in DELAYS:
            shape = response(tau, delay, family.endswith('cascade'))
            x = np.vstack([(shape[:, None] * e)[np.isfinite(t)] for e, t in zip(excitation, targets)])
            # Fixed numerical regularisation does not add excitation information.
            coef = np.linalg.solve(x.T @ (w[:, None] * x) + 1e-6 * np.eye(x.shape[1]), x.T @ (w * y))
            grid.append(dict(tau=tau, delay=delay, coefficients=coef.tolist(),
                             loss=float(np.sum(w * (x @ coef - y) ** 2) / w.sum())))
    best = min(grid, key=lambda r: r['loss'])
    settings = np.vstack([p[k] for p in pairs for k in ('q0', 'q1')])
    return dict(**best, family=family, excitation_vectors=excitation.tolist(),
                input_excitation_vectors=np.asarray(raw_excitation).tolist(),
                input_rank=int(np.linalg.matrix_rank(raw_excitation)),
                feature_rank=int(np.linalg.matrix_rank(excitation)),
                flow_min=settings.min(axis=0).tolist(), flow_max=settings.max(axis=0).tolist(),
                training_ids=[p['uid'] for p in pairs], training_groups=sorted(counts),
                control_authorized=False)


def unsupported(vector: np.ndarray, space: list) -> bool:
    a = np.asarray(space, float).T
    residual = vector - a @ np.linalg.lstsq(a, vector, rcond=None)[0]
    return bool(np.linalg.norm(residual) > 1e-7 * max(1., np.linalg.norm(vector)))


def plan(model: dict, base: float, q_before: list, q_after: list) -> dict:
    q0, q1 = flows(q_before), flows(q_after)
    if not np.isfinite(base) or base <= 0:
        raise ValueError('Positive baseline required')
    delta = inputs(q1, model['family']) - inputs(q0, model['family'])
    reasons = []
    if unsupported(np.log(q1 / q0), model['input_excitation_vectors']):
        reasons.append('unidentified_input_direction')
    if unsupported(delta, model['excitation_vectors']):
        reasons.append('unidentified_feature_direction')
    if any(np.any(q < model['flow_min']) or np.any(q > model['flow_max']) for q in (q0, q1)):
        reasons.append('outside_training_flow_bounds')
    effect = float(delta @ np.asarray(model['coefficients']))
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        values = base * np.exp(effect * response(model['tau'], model['delay'], model['family'].endswith('cascade')))
    if not np.isfinite(values).all() or np.any(values <= 0):
        reasons.append('invalid_numerical_prediction')
    return dict(values=None if reasons else values.tolist(), unsupported_reasons=reasons,
                note='Within bounds is not dense coverage or a verified physical regime')


def choose(scores: list[dict], horizon: int) -> str:
    rows = [r for r in scores if r['horizon_s'] == horizon]
    dates = sorted({r['date'] for r in rows})
    if len(dates) < 2:
        return BASELINE
    def loss(name: str, date: str) -> float:
        rr = [r for r in rows if r['method'] == name and r['date'] == date]
        return float(np.mean([np.mean([r['relative_rmse'] for r in rr if r['group'] == g])
                              for g in sorted({r['group'] for r in rr})]))
    eligible = []
    for name in CANDIDATES:
        # New candidate needs >=5% mean gain and no prior date worse than baseline.
        ratios = [loss(name, d) / max(loss(BASELINE, d), 1e-12) for d in dates]
        if np.isfinite(ratios).all() and max(ratios) <= 1. and np.mean(ratios) <= .95:
            eligible.append((float(np.mean(ratios)), name))
    return min(eligible)[1] if eligible else BASELINE


def predict_package(package: dict, *, pre_bins: list, completed_bins: list,
                    q_before: list, q_after: list, horizon_s: int = 30) -> dict:
    if package.get('schema') != 'physics-response-offline-v1' or horizon_s not in HORIZONS:
        raise ValueError('Unsupported package or horizon')
    pre = np.array([np.nan if v is None else v for v in pre_bins], float)
    if pre.shape != (30,) or np.isinf(pre).any() or np.any(pre[np.isfinite(pre)] <= 0):
        raise ValueError('Thirty positive or missing baseline bins required')
    base = baseline(pre)
    q0, q1 = flows(q_before), flows(q_after)
    name = package['policy'][str(horizon_s)]
    fallback_reasons = []
    selected_model = package['models'].get(name)
    raw = plan(selected_model, base, q0, q1) if selected_model is not None else None
    if raw is not None and raw['values'] is not None:
        planned = np.asarray(raw['values'])
    else:
        fallback_reasons = raw['unsupported_reasons'] if raw else []
        name = BASELINE
        old = package['baseline_model']
        planned = forecast(pre, q0, q1, old)['flow'] if old else np.full(30, base)
    # Baseline is also explicitly labelled when it extrapolates an unexcited input.
    old = package['baseline_model']
    unmodeled = (unsupported(np.log(q1 / q0), old['excitation_vectors']) if old
                 else bool(np.linalg.norm(q1 - q0) > 1e-7)) if name == BASELINE else False
    bounds = package['flow_bounds']
    outside = any(np.any(q < bounds[0]) or np.any(q > bounds[1]) for q in (q0, q1))
    value = predict(planned, base, completed_bins, horizon_s, 'offset')
    if not np.isfinite(value):
        raise ValueError('Nonfinite prediction')
    origin = len(completed_bins) * 10
    return dict(predicted_length_px=value, method=name, fallback_reasons=fallback_reasons,
                unidentified_input_direction=unmodeled, outside_training_flow_bounds=outside,
                target_interval_s=[origin + horizon_s - 10, origin + horizon_s],
                physical_parameters_identified=False, control_authorized=False)


def evaluate(pairs: list[dict]) -> tuple[list, dict]:
    scores, folds = [], {}
    for date in sorted({p['date'] for p in pairs}):
        training = [p for p in pairs if p['date'] < date and np.any(abs(p['q1'] - p['q0']) > 1e-6)]
        if not training:
            continue
        models = {name: fit(training, name) for name in CANDIDATES}
        settings = np.vstack([p[k] for p in training for k in ('q0', 'q1')])
        package = dict(schema='physics-response-offline-v1', models=models,
                       baseline_model=fit_past(pairs, date)['q2'],
                       policy={str(h): choose(scores, h) for h in HORIZONS},
                       trained_before=date, flow_bounds=[settings.min(axis=0).tolist(), settings.max(axis=0).tolist()],
                       retrospective_development=True, control_authorized=False)
        folds[date] = package
        for p in [p for p in pairs if p['date'] == date]:
            if any(p['group'] in m['training_groups'] for m in models.values()):
                raise ValueError('Whole-block leakage')
            for h in HORIZONS:
                for name in (BASELINE, *CANDIDATES):
                    candidate = dict(package, policy={str(h): name})
                    results = [predict_package(candidate, pre_bins=p['pre'].tolist(),
                               completed_bins=[float(v) if np.isfinite(v) else None for v in p['post'][:i]],
                               q_before=p['q0'], q_after=p['q1'], horizon_s=h) for i in range(31 - h // 10)]
                    predicted = np.array([r['predicted_length_px'] for r in results])
                    actual = p['post'][h // 10 - 1:]
                    valid = np.isfinite(actual)
                    error = predicted[valid] - actual[valid]
                    rmse = float(np.sqrt(np.mean(error ** 2)))
                    scores.append(dict(date=date, group=p['group'], uid=p['uid'], block=p['block'],
                                       method=name, horizon_s=h, rmse_px=rmse, relative_rmse=rmse / p['base'],
                                       selected=package['policy'][str(h)] == name,
                                       fallback_count=sum(bool(r['fallback_reasons']) for r in results),
                                       unsupported_count=sum(r['unidentified_input_direction'] for r in results),
                                       predictions=predicted.tolist(), actual=[float(v) if np.isfinite(v) else None for v in actual]))
    return scores, folds


def run(root: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    pairs, exclusions = load_pairs(root)
    scores, folds = evaluate(pairs)
    if not folds:
        raise ValueError('At least two dates with training transitions required')
    output.mkdir(parents=True)
    write(output / 'scores.json', scores)
    write(output / 'folds.json', folds)
    write(output / 'package.json', folds[max(folds)])
    write(output / 'exclusions.json', exclusions)
    write(output / 'provenance.json', dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          pair_ids=[p['uid'] for p in pairs], input_sha256=hashlib.sha256(repr([
              (p['uid'], p['q0'].tolist(), p['q1'].tolist(), p['pre'].tolist(), p['post'].tolist()) for p in pairs
          ]).encode()).hexdigest(), control_authorized=False))
    lines = ['# 物理结构约束离线优化', '',
             '仅比较三种候选：归一化Q2/Q1的一阶惯性、比值加总流量的一阶惯性、两级串联惯性。'
             '输入是泵设定，不声称实际流量、相别或RC参数已辨识。无相别依据时不强制增益符号。', '',
             '按日期向前训练，整轮等权；策略在目标日期评分前冻结。过去至少两日期均不变差且平均改善≥5%才换模型。'
             '所有方法使用同一个过去残差更新；候选超出激励方向/流量外框时回退并计数。当前结果是历史开发回放。', '',
             '|日期|跨度s|事先选定|旧模型RMSE px|选定RMSE px|', '|---|---:|---|---:|---:|']
    for date, package in folds.items():
        for h in HORIZONS:
            def mean(name: str) -> float:
                rr = [r for r in scores if r['date'] == date and r['horizon_s'] == h and r['method'] == name]
                return float(np.mean([np.mean([r['rmse_px'] for r in rr if r['group'] == g])
                                      for g in sorted({r['group'] for r in rr})]))
            name = package['policy'][str(h)]
            lines.append(f'|{date}|{h}|{name}|{mean(BASELINE):.3f}|{mean(name):.3f}|')
    last_date = max(folds)
    lines += ['', f'## {last_date}全部候选（不是事后选型）', '',
              '|跨度s|方法|整块等权RMSE px|回退次数|未辨识输入次数|', '|---|---|---:|---:|---:|']
    for h in HORIZONS:
        for name in (BASELINE, *CANDIDATES):
            rr = [r for r in scores if r['date'] == last_date and r['horizon_s'] == h and r['method'] == name]
            error = float(np.mean([np.mean([r['rmse_px'] for r in rr if r['group'] == g])
                                  for g in sorted({r['group'] for r in rr})]))
            lines.append(f'|{h}|{name}|{error:.3f}|{sum(r["fallback_count"] for r in rr)}|'
                         f'{sum(r["unsupported_count"] for r in rr)}|')
    lines += ['', '所有候选逐轮结果和回退数保存在scores.json；未删除反向后段。包冻结于最后评估日期之前，'
              '不含该日期拟合结果。零时差或非零时间常数是粗网格拟合值，不是独立泵/管路测量。'
              '本工具未接入硬件或替换正式模型。']
    (output / '结果.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'{len(pairs)} transitions; {len(scores)} scores; policy={folds[max(folds)]["policy"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
