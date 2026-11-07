"""Past-only change detection and delayed-feedback model mixing."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import write, forecast
from tools.historical_adaptive_prediction import load_pairs, fit_past, predict
from tools.probabilistic_response_lab import state_prediction

METHODS = ('offset', 'last', 'reset_confirmed', 'reset_immediate', 'adaptive_mix')


def forecast_history(plan: np.ndarray, base: float, history: list, horizon_s: int, method: str) -> dict:
    if method not in METHODS or horizon_s not in (10, 30, 60):
        raise ValueError('Unsupported settings')
    t, h = len(history), horizon_s//10
    # Reuse validated bounded-history interface.
    original = predict(plan, base, history, horizon_s, 'q2_offset')
    if method in ('offset', 'last'):
        value = original if method == 'offset' else predict(plan, base, history, horizon_s, 'last')
        return dict(predicted_length_px=value, events=[], weights=None)
    if method.startswith('reset'):
        offset, sign, count = 0., 0., 0
        events = []
        threshold = .04*base
        required = 2 if method == 'reset_confirmed' else 1
        for i, value in enumerate(history):
            if value is None:
                sign, count = 0., 0
                continue
            innovation = value-plan[i]-offset
            current = float(np.sign(innovation)) if abs(innovation)>threshold else 0.
            count = count+1 if current and current==sign else 1 if current else 0
            sign = current
            if count >= required:
                offset = value-plan[i]
                events.append(dict(available_at_s=(i+1)*10, residual_px=float(innovation)))
                sign, count = 0., 0
            else:
                offset += .25*np.clip(innovation, -.03*base, .03*base)
        return dict(predicted_length_px=max(.001,float(plan[t+h-1]+offset)), events=events, weights=None)
    # Only forecasts whose target has already been observed may update weights.
    # The h-step loss becomes available h bins after issuance, not immediately.
    losses = np.zeros(3)
    for origin in range(max(0,t-h+1)):
        target = origin+h-1
        value = history[target]
        if value is None:
            continue
        experts = expert_values(plan, base, history[:origin], horizon_s)
        errors = np.minimum(((experts-value)/(.03*base))**2, 25.)
        losses = .85*losses+.15*errors
    weights = np.exp(-(losses-np.min(losses)))
    weights /= weights.sum()
    value = float(weights@expert_values(plan, base, history, horizon_s))
    return dict(predicted_length_px=value, events=[], weights=weights.tolist())


def expert_values(plan: np.ndarray, base: float, history: list, horizon: int) -> np.ndarray:
    return np.array([predict(plan,base,history,horizon,'q2_offset'),
                     predict(plan,base,history,horizon,'last'),
                     state_prediction(plan,base,history,horizon,'normal_level_fast')])


def choose(rows: list, horizon: int) -> str:
    if not rows:
        return 'offset'
    def loss(method: str) -> float:
        subset = [r for r in rows if r['method']==method and r['horizon_s']==horizon]
        return float(np.mean([np.mean([r['relative_rmse'] for r in subset if r['group']==g]) for g in {r['group'] for r in subset}]))
    return min(METHODS, key=loss)


def run(root: Path, output: Path) -> None:
    if output.exists():
        raise ValueError('Refusing overwrite')
    pairs, excluded = load_pairs(root)
    rows, folds = [], {}
    for date in sorted({p['date'] for p in pairs})[1:]:
        model = fit_past(pairs,date)['q2']
        policy = {str(h):choose(rows,h) for h in (10,30,60)}
        folds[date] = dict(policy=policy, flow_model=model)
        for p in [p for p in pairs if p['date']==date]:
            plan = forecast(p['pre'],p['q0'],p['q1'],model)['flow'] if model else np.full(30,p['base'])
            for h in (10,30,60):
                actual = p['post'][h//10-1:]
                mask = np.isfinite(actual)
                for method in METHODS:
                    results = [forecast_history(plan,p['base'],[float(v) if np.isfinite(v) else None for v in p['post'][:t]],h,method) for t in range(31-h//10)]
                    predictions = np.array([r['predicted_length_px'] for r in results])
                    error = predictions[mask]-actual[mask]
                    rows.append(dict(uid=p['uid'],group=p['group'],date=date,block=p['block'],method=method,horizon_s=h,
                        rmse_px=float(np.sqrt(np.mean(error**2))),relative_rmse=float(np.sqrt(np.mean(error**2))/p['base']),
                        predictions=predictions.tolist(),events=results[-1]['events'],weights=[r['weights'] for r in results]))
    output.mkdir(parents=True)
    write(output/'forecasts.json',rows)
    write(output/'folds.json',folds)
    write(output/'excluded_pairs.json',excluded)
    write(output/'package.json',dict(schema='switching-response-lab-v1',**folds['20261026'],trained_before='20261026',control_authorized=False))
    lines=['# 状态切换与快速跟踪研究','','固定候选：原偏置、最近值、连续两箱同向大残差确认后重置偏置、单箱立即重置、按已兑现预测误差混合三个专家。阈值4%基线，原更新裁剪3%，参数未按R_val调优。重置是预测状态调整，不代表确认物理故障。','','每一天只用更早日期选方法和拟合Q2先验。混合权重只用已经到达预测目标时刻的误差，不提前使用未来箱。整个后段保留。该数据已被多次查看，结果仍是回顾性开发。','','|日期|跨度s|历史选择|平均RMSE px|原偏置RMSE px|','|---|---:|---|---:|---:|']
    for date,f in folds.items():
        for h in (10,30,60):
            a=[r['rmse_px'] for r in rows if r['date']==date and r['horizon_s']==h and r['method']==f['policy'][str(h)]]
            b=[r['rmse_px'] for r in rows if r['date']==date and r['horizon_s']==h and r['method']=='offset']
            lines.append(f"|{date}|{h}|{f['policy'][str(h)]}|{np.mean(a):.3f}|{np.mean(b):.3f}|")
    lines+=['','## 26日所有候选（比较用途，不按此表回选）','','|跨度s|原偏置|最近值|两箱确认重置|立即重置|动态混合|','|---|---:|---:|---:|---:|---:|']
    for h in (10,30,60):
        vals=[np.mean([r['rmse_px'] for r in rows if r['date']=='20261026' and r['horizon_s']==h and r['method']==m]) for m in METHODS]
        lines.append(f'|{h}|'+ '|'.join(f'{v:.3f}' for v in vals)+'|')
    lines+=['','## R_val与F_val单列','','|轮次|跨度s|原偏置|最近值|两箱确认重置|立即重置|动态混合|','|---|---:|---:|---:|---:|---:|---:|']
    for b in ('F_val','R_val'):
        for h in (10,30,60):
            vals=[next(r['rmse_px'] for r in rows if r['date']=='20261026' and r['block']==b and r['horizon_s']==h and r['method']==m) for m in METHODS]
            lines.append(f'|{b}|{h}|'+ '|'.join(f'{v:.3f}' for v in vals)+'|')
    (output/'研究结果.md').write_text('\n'.join(lines),encoding='utf-8')
    print(f'{len(rows)} forecast records; selected={folds["20261026"]["policy"]}')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();run(a.root,a.output)
