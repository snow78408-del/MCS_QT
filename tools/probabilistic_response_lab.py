"""Causal state correction and predictive-distribution comparisons, offline only."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import read, write, forecast
from tools.historical_adaptive_prediction import load_pairs, fit_past, predict

METHODS = ('offset', 'normal_level_slow', 'normal_level_fast', 'normal_trend', 'student_level', 'student_trend', 'log_level')
FAMILIES = ('normal', 'student4', 'skewnormal', 'lognormal')


def state_prediction(plan: np.ndarray, base: float, history: list, horizon: int, method: str) -> float:
    if method not in METHODS or horizon not in (10, 30, 60):
        raise ValueError('Unsupported method or horizon')
    target = len(history) + horizon//10 - 1
    if len(plan) != 30 or target >= 30 or base <= 0 or not np.isfinite(base):
        raise ValueError('Invalid baseline or target')
    if not np.isfinite(plan).all() or np.any(plan <= 0):
        raise ValueError('Positive finite plan required')
    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in history):
        raise ValueError('Positive history or None required')
    if method == 'offset':
        return predict(plan, base, history, horizon, 'q2_offset')
    trend = method.endswith('trend')
    transition = np.array([[1., 1. if trend else 0.], [0., .85 if trend else 0.]])
    noise = .02**2
    process = np.diag([noise*(.03 if method.endswith('slow') else .3), noise*.01 if trend else 0.])
    mean, covariance = np.zeros(2), np.diag([noise, noise*.01 if trend else 0.])
    for i, value in enumerate(history):
        if value is not None:
            observation = np.log(value/plan[i]) if method == 'log_level' else (value-plan[i])/base
            innovation = observation-mean[0]
            variance = covariance[0, 0]+noise
            # A single Student-t inspired innovation reweighting step, not an
            # exact Student-t posterior or a claimed calibrated filter.
            weight = min(1., 5./(4.+innovation**2/variance)) if method.startswith('student') else 1.
            effective_noise = noise/max(weight, 1e-6)
            gain = covariance[:, 0]/(covariance[0, 0]+effective_noise)
            mean += gain*innovation
            update = np.eye(2)-np.outer(gain, [1., 0.])
            covariance = update@covariance@update.T+effective_noise*np.outer(gain, gain)
        mean = transition@mean
        covariance = transition@covariance@transition.T+process
    for _ in range(horizon//10-1):
        mean = transition@mean
    value = plan[target]*np.exp(np.clip(mean[0], -5, 5)) if method == 'log_level' else plan[target]+base*mean[0]
    return max(.001, float(value))


def fit_distribution(rows: list, family: str) -> dict:
    if family not in FAMILIES:
        raise ValueError('Unknown distribution')
    x = np.concatenate([r['log_ratios'] if family == 'lognormal' else r['errors'] for r in rows])
    if len(x) < 20:
        raise ValueError('Insufficient past residuals')
    if family in ('normal', 'lognormal'):
        params = [float(np.mean(x)), max(float(np.std(x)), 1e-6)]
    elif family == 'student4':
        params = list(stats.t.fit(x, fdf=4))
    else:
        params = list(stats.skewnorm.fit(x))
    return dict(family=family, parameters=params, sample_count=len(x),
                note='Pooled correlated forecast errors; descriptive fit, not independent replicates')


def interval(model: dict, prediction: float, base: float) -> list:
    family, params = model['family'], model['parameters']
    distribution = stats.t if family == 'student4' else stats.skewnorm if family == 'skewnormal' else stats.norm
    quantiles = distribution.ppf([.05, .95], *params)
    bounds = prediction*np.exp(quantiles) if family == 'lognormal' else prediction+base*quantiles
    return [max(.001, float(v)) for v in bounds]


def interval_score(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return upper-lower+20*np.maximum(lower-actual, 0)+20*np.maximum(actual-upper, 0)


def choose_method(rows: list, horizon: int) -> str:
    if not rows:
        return 'offset'
    def loss(method: str) -> float:
        subset = [r for r in rows if r['horizon_s'] == horizon and r['method'] == method]
        return float(np.mean([np.mean([r['relative_rmse'] for r in subset if r['group'] == g])
                              for g in {r['group'] for r in subset}]))
    return min(METHODS, key=loss)


def predict_package(package: dict, *, base: float, q_before: list, q_after: list,
                    completed_bins: list, horizon_s: int = 10) -> dict:
    """Return the past-selected point forecast and all four candidate ranges."""
    if package.get('schema') != 'probabilistic-response-lab-v1' or horizon_s not in (10, 30, 60):
        raise ValueError('Unsupported package or horizon')
    q0, q1 = np.asarray(q_before, float), np.asarray(q_after, float)
    if q0.shape != (2,) or q1.shape != (2,) or not np.isfinite([q0,q1]).all() or np.any(q0<=0) or np.any(q1<=0):
        raise ValueError('Two positive finite flow values required')
    model = package['flow_model']
    plan = forecast(np.full(30, base), q0, q1, model)['flow'] if model else np.full(30, base)
    method = package['policy'][str(horizon_s)]
    value = state_prediction(plan, base, completed_bins, horizon_s, method)
    return dict(predicted_length_px=value, method=method,
                candidate_90_percent_ranges={name: interval(distribution, value, base)
                  for name, distribution in package['distributions'].get(str(horizon_s), {}).items()},
                target_interval_s=[(len(completed_bins)+horizon_s//10-1)*10, (len(completed_bins)+horizon_s//10)*10],
                note='Retrospective candidate ranges; coverage not guaranteed; Q1 effect not identified by Q2-only prior',
                control_authorized=False)


def run(root: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    pairs, excluded = load_pairs(root)
    records, distribution_scores, folds = [], [], {}
    for date in sorted({p['date'] for p in pairs})[1:]:
        models = fit_past(pairs, date)
        policy = {str(h): choose_method(records, h) for h in (10, 30, 60)}
        fitted = {}
        for h in (10, 30, 60):
            past = [r for r in records if r['horizon_s'] == h and r['method'] == policy[str(h)]]
            if past:
                fitted[str(h)] = {f: fit_distribution(past, f) for f in FAMILIES}
        folds[date] = dict(policy=policy, distributions=fitted, flow_model=models['q2'])
        for pair in [p for p in pairs if p['date'] == date]:
            plan = forecast(pair['pre'], pair['q0'], pair['q1'], models['q2'])['flow'] if models['q2'] else np.full(30, pair['base'])
            for h in (10, 30, 60):
                actual = pair['post'][h//10-1:]
                mask = np.isfinite(actual)
                for method in METHODS:
                    predictions = np.array([state_prediction(plan, pair['base'], [float(v) if np.isfinite(v) else None for v in pair['post'][:t]], h, method) for t in range(31-h//10)])
                    errors = (actual[mask]-predictions[mask])/pair['base']
                    record = dict(uid=pair['uid'], group=pair['group'], block=pair['block'], date=date,
                                  method=method, horizon_s=h, base=pair['base'], predictions=predictions.tolist(),
                                  errors=errors.tolist(), log_ratios=np.log(actual[mask]/predictions[mask]).tolist(),
                                  rmse_px=float(np.sqrt(np.mean((errors*pair['base'])**2))),
                                  relative_rmse=float(np.sqrt(np.mean(errors**2))))
                    records.append(record)
                    if method != policy[str(h)] or str(h) not in fitted:
                        continue
                    for family, model in fitted[str(h)].items():
                        bounds = np.array([interval(model, v, pair['base']) for v in predictions])
                        low, high = bounds[mask].T
                        distribution_scores.append(dict(date=date, block=pair['block'], group=pair['group'], horizon_s=h,
                            method=method, family=family, targets=int(mask.sum()),
                            coverage=float(np.mean((actual[mask]>=low)&(actual[mask]<=high))),
                            width_px=float(np.mean(high-low)),
                            interval_score_relative=float(np.mean(interval_score(actual[mask], low, high))/pair['base']),
                            bounds=bounds.tolist()))
    output.mkdir(parents=True)
    write(output/'forecasts.json', records)
    write(output/'distribution_scores.json', distribution_scores)
    write(output/'folds.json', folds)
    write(output/'excluded_pairs.json', excluded)
    write(output/'package.json', dict(schema='probabilistic-response-lab-v1', **folds['20261026'],
                                     trained_before='20261026', control_authorized=False))
    diagnostics = []
    for row in records:
        if row['method'] != folds[row['date']]['policy'][str(row['horizon_s'])]:
            continue
        error = np.array(row['errors'])
        # These descriptive diagnostics retain order and do not assign iid p-values.
        diagnostics.append(dict(date=row['date'], block=row['block'], horizon_s=row['horizon_s'],
             n=len(error), bias_relative=float(np.mean(error)),
             skewness=float(stats.skew(error, bias=False)),
             excess_kurtosis=float(stats.kurtosis(error, bias=False)),
             adjacent_observed_error_correlation=float(np.corrcoef(error[:-1], error[1:])[0,1]),
             correlation_note='Adjacent valid errors; missing target bins omitted; not always exact lag 1'))
    write(output/'residual_diagnostics.json', diagnostics)
    lines = ['# 动态校正与分布模型回放', '', '每个目标日期仅使用更早日期的模型和回放误差；同日整轮隔离。10月26日未用于参数或方法选择。数据为历史开发回测，非新增前瞻验证。没有删除后段。', '',
             '动态候选：固定偏置、慢/快随机游走偏移、阻尼趋势、Student-t启发式稳健更新、对数偏移。过程噪声及观测噪声使用固定候选设置；Student更新是近似重加权，不是精确t滤波。', '',
             '|日期|跨度s|历史选择|RMSE px|原偏置RMSE px|', '|---|---:|---|---:|---:|']
    for date, fold in folds.items():
        for h in (10, 30, 60):
            selected = [r['rmse_px'] for r in records if r['date']==date and r['horizon_s']==h and r['method']==fold['policy'][str(h)]]
            old = [r['rmse_px'] for r in records if r['date']==date and r['horizon_s']==h and r['method']=='offset']
            lines.append(f"|{date}|{h}|{fold['policy'][str(h)]}|{np.mean(selected):.3f}|{np.mean(old):.3f}|")
    lines += ['', '## 10月26日名义90%预测区间', '', '|跨度s|分布|平均覆盖率|平均宽度px|相对区间评分↓|','|---|---|---:|---:|---:|']
    for h in (10, 30, 60):
        for family in FAMILIES:
            subset = [r for r in distribution_scores if r['date']=='20261026' and r['horizon_s']==h and r['family']==family]
            lines.append(f"|{h}|{family}|{np.mean([r['coverage'] for r in subset]):.1%}|{np.mean([r['width_px'] for r in subset]):.3f}|{np.mean([r['interval_score_relative'] for r in subset]):.4f}|")
    lines += ['', '预测区间使用actual−prediction的历史误差；对数正态使用log(actual/prediction)，不拟合可为负的原始误差。Student-t固定自由度4。偏态正态允许左右不对称。区间评分同时惩罚过宽和漏覆盖，不能只看覆盖率。', '',
              '相邻预测误差相关；不把普通独立样本正态检验的p值当结论。分布拟合按残差点汇总，方法选择按完整块等权；不同日期分别报告像素误差。误差分布拟合没有自动改变点预测。']
    (output/'分析结果.md').write_text('\n'.join(lines), encoding='utf-8')
    print(f'{len(records)} point forecast records; {len(distribution_scores)} interval records')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.root, args.output)
