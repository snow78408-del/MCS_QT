"""Forward-date offline forecasts; no hardware, no future-bin adaptation."""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import read, write, build_pairs, fit_model, forecast

METHODS = ('last', 'smooth', 'smooth_drift', 'flow', 'offset', 'drift', 'q2_offset', 'q2_drift')


def predict(planned: np.ndarray, base: float, history: list, horizon: int,
            method: str) -> float:
    """History contains only completed 10-second bins, including missing slots."""
    if horizon not in (10, 30, 60) or method not in METHODS:
        raise ValueError('Unsupported forecast settings')
    target = len(history) + horizon // 10 - 1
    if len(planned) != 30 or target >= 30 or not np.isfinite(base) or base <= 0:
        raise ValueError('Invalid baseline or target')
    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in history):
        raise ValueError('History must contain positive measurements or None')
    good = [(i, float(v)) for i, v in enumerate(history) if v is not None]
    if method == 'last':
        return good[-1][1] if good else base
    offset = 0.
    for i, v in good:
        # Relative clipping keeps sensor-pixel domains separate.
        offset += .25 * np.clip(v - planned[i] - offset, -.03 * base, .03 * base)
    value = planned[target]
    if method != 'flow':
        value += offset
    if method in ('drift', 'q2_drift', 'smooth_drift') and len(good) >= 4:
        tail = [(i, v - planned[i]) for i, v in good if i >= len(history) - 6]
        if len(tail) >= 4:
            x, y = np.asarray(tail).T
            slope = np.polyfit(x, y, 1)[0]
            slope = np.clip(slope, -.01 * base, .01 * base)
            value += slope * 3 * (1 - np.exp(-(target - x[-1]) / 3))
    return max(float(value), .001)


def load_pairs(root: Path) -> tuple[list, list]:
    stages = deepcopy(read(root / 'cross_domain_project_20261024/offline_completion_20261024/cross_date_1hz_curated.json')['stages'])
    recent = root / 'next_day_design_20261026'
    for block in read(recent / 'offline_reuse_20261026/today_block_statistics.json'):
        session = read(recent / 'captures' / block['session'] / 'session_summary.json')
        for i, segment in enumerate(session['segments']):
            stages.append(dict(uid=f"20261026_{block['block']}_{i+1}", date='20261026', block=block['block'],
                q1=segment['q1_ul_min'], q2=segment['q2_ul_min'], exclusion=None,
                bins={'main': [dict(value=b['value'] if b['qualified'] else None) for b in block['bins'][i]]}))
    return build_pairs(stages, 'main')


def fit_past(pairs: list, date: str) -> dict:
    train = [p for p in pairs if p['date'] < date and np.any(abs(p['q1'] - p['q0']) > 1e-6)]
    q2 = [p for p in train if abs(p['q1'][0] - p['q0'][0]) < 1e-6]
    return dict(full=fit_model(train) if train else None, q2=fit_model(q2) if q2 else None)


def choose(scores: list, horizon: int) -> str:
    eligible = [r for r in scores if r['horizon_s'] == horizon]
    if not eligible:
        return 'last'
    # Equal group weight; selection is made before seeing the target date.
    def loss(method: str) -> float:
        rows = [r for r in eligible if r['method'] == method]
        return float(np.mean([np.mean([r['relative_rmse_percent'] for r in rows if r['group'] == g])
                              for g in {r['group'] for r in rows}]))
    return min(METHODS, key=loss)


def predict_from_history(package: dict, *, base: float, q_before: list, q_after: list,
                         completed_bins: list, horizon_s: int = 10) -> dict:
    """Callable development API. Flows are commanded µL/min; output is strip pixels."""
    if package.get('schema') != 'historical-adaptive-offline-v1':
        raise ValueError('Unsupported package')
    if horizon_s not in (10, 30, 60):
        raise ValueError('Unsupported horizon')
    q0, q1 = np.asarray(q_before, float), np.asarray(q_after, float)
    if q0.shape != (2,) or q1.shape != (2,) or not np.isfinite([q0, q1]).all() or np.any(q0 <= 0) or np.any(q1 <= 0):
        raise ValueError('Two positive finite flows required')
    method = package['policy'][str(horizon_s)]
    model = None if method.startswith('smooth') else package['models']['q2' if method.startswith('q2') else 'full']
    plan = np.full(30, base) if model is None else forecast(np.full(30, base), q0, q1, model)['flow']
    value = predict(plan, base, completed_bins, horizon_s, method)
    radius = package['error_radius_relative'].get(str(horizon_s))
    interval = None if radius is None else [max(.001, value - radius * base), value + radius * base]
    residuals = [v - plan[i] for i, v in enumerate(completed_bins) if v is not None]
    alert = None if radius is None or len(residuals) < 3 else bool(all(abs(v) > radius * base for v in residuals[-3:]))
    delta = np.log(q1 / q0)
    unmodeled = None
    if model is not None:
        excitation = np.asarray(model['excitation_vectors'])
        projection = excitation.T @ np.linalg.lstsq(excitation.T, delta, rcond=None)[0]
        unmodeled = float(np.linalg.norm(delta-projection))
    return dict(predicted_length_px=value, empirical_error_range_px=interval,
                range_note='Past-date absolute-error 90th percentile; not calibrated confidence or a guarantee',
                persistent_model_deviation=alert, method=method,
                unmodeled_log_flow_change_norm=unmodeled,
                deviation_note='Heuristic mismatch alert; does not identify physical fault cause',
                target_interval_s=[(len(completed_bins)+horizon_s//10-1)*10, (len(completed_bins)+horizon_s//10)*10],
                control_authorized=False)


def run(root: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    pairs, exclusions = load_pairs(root)
    records, selected, fold_models = [], [], {}
    dates = sorted({p['date'] for p in pairs})
    for date in dates:
        models = fit_past(pairs, date)
        # Entire first date seeds training; it has no historical model to evaluate.
        if models['full'] is None:
            continue
        policy = {str(h): choose(records, h) for h in (10, 30, 60)}
        fold_models[date] = dict(models=models, policy=policy)
        for pair in [p for p in pairs if p['date'] == date]:
            plans = {name: (forecast(pair['pre'], pair['q0'], pair['q1'], model)['flow']
                     if model else np.full(30, pair['base'])) for name, model in models.items()}
            for horizon in (10, 30, 60):
                for method in METHODS:
                    planned = np.full(30, pair['base']) if method.startswith('smooth') else plans['q2' if method.startswith('q2') else 'full']
                    predictions = []
                    for t in range(31-horizon//10):
                        history = [float(v) if np.isfinite(v) else None for v in pair['post'][:t]]
                        predictions.append(predict(planned, pair['base'], history, horizon, method))
                    actual = pair['post'][horizon//10-1:]
                    valid = np.isfinite(actual)
                    error = np.asarray(predictions)[valid] - actual[valid]
                    row = dict(uid=pair['uid'], group=pair['group'], date=date, block=pair['block'],
                               horizon_s=horizon, method=method, rmse_px=float(np.sqrt(np.mean(error**2))),
                               relative_rmse_percent=float(100*np.sqrt(np.mean(error**2))/pair['base']),
                               relative_errors=(error/pair['base']).tolist(), predictions=predictions)
                    records.append(row)
                    if method == policy[str(horizon)]:
                        selected.append(row)
    # Freeze on historical dates only. October 26 remains evaluation-only here.
    training_scores = [r for r in records if r['date'] < '20261026']
    policy = {str(h): choose(training_scores, h) for h in (10, 30, 60)}
    radii = {}
    for h in (10, 30, 60):
        errors = [abs(e) for r in selected if r['date'] < '20261026' and r['horizon_s'] == h for e in r['relative_errors']]
        radii[str(h)] = float(np.quantile(errors, .9)) if errors else None
    package = dict(schema='historical-adaptive-offline-v1', models=fit_past(pairs, '20261026'), policy=policy,
                   error_radius_relative=radii, trained_before='20261026', unit='candidate axial strip pixels',
                   control_authorized=False, retrospective_development=True)
    output.mkdir(parents=True)
    write(output/'package.json', package)
    write(output/'forecasts.json', records)
    write(output/'selected_forecasts.json', selected)
    write(output/'fold_models.json', fold_models)
    write(output/'excluded_pairs.json', exclusions)
    lines = ['# 历史自适应离线预测', '', '按日期向前回放；模型及方法选择只使用更早日期，整日隔离也保证整轮隔离。当前轮仅使用已完成10秒箱更新；不删除后段，不根据验证结果改选方法。所有结果仍属于已见历史数据上的开发回测。', '',
             '校正候选：流量模型、历史残差偏置、受限漂移外推、仅Q2先验，以及最近值。误差范围取更早日期回放绝对误差90%分位，不是已校准置信区间。', '',
             '|日期|预测跨度s|自动选择的平均RMSE px|最近值平均RMSE px|选择方法|', '|---|---:|---:|---:|---|']
    for date in fold_models:
        for h in (10, 30, 60):
            a = [r for r in selected if r['date'] == date and r['horizon_s'] == h]
            b = [r for r in records if r['date'] == date and r['horizon_s'] == h and r['method'] == 'last']
            lines.append(f"|{date}|{h}|{np.mean([r['rmse_px'] for r in a]):.3f}|{np.mean([r['rmse_px'] for r in b]):.3f}|{fold_models[date]['policy'][str(h)]}|")
    lines += ['', '表格为该日各转换RMSE均值，不把不同像素标定直接合并。方法选择使用按完整块等权的相对误差；包中不含10月26日数据拟合或选择。该比较单列于既有本地Q2模型，未替换原冻结模型。']
    (output/'结果.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'{len(pairs)} eligible transitions; {len(records)} forecasts; policy={policy}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
