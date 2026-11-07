"""Grouped forward-date model comparison using past-only input/quality features."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import read, write, forecast
from tools.historical_adaptive_prediction import load_pairs, fit_past, predict

FAMILIES = ('separate', 'ratio_total', 'interaction', 'prestate', 'dynamic', 'quality', 'hierarchical')
TARGETS = ('relative', 'log', 'increment')
RIDGES = (.1, 1., 10.)


def quality_index(root: Path) -> dict:
    data = read(root/'cross_domain_project_20261024/offline_completion_20261024/cross_date_1hz_curated.json')
    result = {s['uid']: [b['candidates']/b['raw'] if b['raw'] else 0. for b in s['bins']['main']] for s in data['stages']}
    for b in read(root/'next_day_design_20261026/offline_reuse_20261026/today_block_statistics.json'):
        for i, bins in enumerate(b['bins']):
            result[f"20261026_{b['block']}_{i+1}"] = [
                v.get('measurable_cells',v.get('measurable',0))/v.get('raw_cells',v.get('raw',0))
                if v.get('raw_cells',v.get('raw',0)) else 0. for v in bins]
    return result


def past_stats(values: np.ndarray, base: float) -> list:
    good = np.isfinite(values)
    if not good.any():
        return [0., 0., 0., 0.]
    y = values[good]/base-1
    slope = np.polyfit(np.arange(len(values))[good], y, 1)[0] if good.sum() >= 3 else 0.
    return [float(y[-1]), float(np.median(y)), float(np.std(y)), float(slope)]


def features(p: dict, history: np.ndarray, quality: list, horizon: int, family: str) -> np.ndarray:
    """No post-stage array or future quality is accepted by this feature API."""
    if family not in FAMILIES or horizon not in (10,30,60):
        raise ValueError('Unsupported feature settings')
    t = (len(history)+horizon//10-1)*10+5
    dq = np.log(p['q1']/p['q0'])
    k = 1-np.exp(-t/30.)
    x = [1., *(dq*k)]
    if family == 'ratio_total':
        x = [1., (dq[1]-dq[0])*k, np.log(sum(p['q1'])/sum(p['q0']))*k]
    if family == 'interaction':
        x += [dq[0]**2*k, dq[1]**2*k, dq[0]*dq[1]*k,
              np.log(p['q0'][0]/70)*dq[0]*k, np.log(p['q0'][1]/20)*dq[1]*k]
    if family in ('prestate','dynamic','quality','hierarchical'):
        pre = past_stats(p['pre'][-6:],p['base'])
        x += pre+[pre[-1]*3*(1-np.exp(-t/30)), float(np.mean(np.isfinite(p['pre'][-6:])))]
    if family in ('dynamic','quality','hierarchical'):
        for tau,delay in ((10.,0.),(90.,0.),(30.,20.)):
            x += list(dq*(1-np.exp(-max(t-delay,0)/tau)))
        x += [max(dq[1],0)*k, min(dq[1],0)*k]
        state = past_stats(history[-6:],p['base'])
        x += state+[float(bool(len(history))), state[-1]*horizon/10]
    if family in ('quality','hierarchical'):
        q = quality[-6:]
        coverage = float(np.mean(np.isfinite(history[-6:]))) if len(history) else 1.
        reliability = float(np.mean(q)) if q else p['pre_quality']
        x += [p['pre_quality'], reliability, coverage, reliability*state[0], coverage*state[0]]
    return np.array(x,float)


def examples(pairs: list, quality: dict, horizon: int) -> list:
    rows = []
    for pair in pairs:
        before,after = pair['uid'].split('->')
        p = dict(pair,pre_quality=float(np.mean(quality[before][-6:])))
        for origin in range(31-horizon//10):
            target = origin+horizon//10-1
            actual = p['post'][target]
            if not np.isfinite(actual):
                continue
            history = p['post'][:origin]
            valid = history[np.isfinite(history)]
            anchor = float(valid[-1]) if len(valid) else p['base']
            rows.append(dict(uid=p['uid'],group=p['group'],date=p['date'],block=p['block'],origin=origin,
                target=target,base=p['base'],actual=float(actual),anchor=anchor,
                x={f:features(p,history,quality[after][:origin],horizon,f) for f in FAMILIES}))
    return rows


def fit(rows: list, family: str, target: str, ridge: float) -> dict:
    x = np.vstack([r['x'][family] for r in rows])
    counts = Counter(r['group'] for r in rows)
    weights = np.array([1/counts[r['group']] for r in rows]);weights /= weights.sum()
    center = weights@x
    scale = np.sqrt(weights@((x-center)**2));scale[scale<1e-4]=1.
    center[0],scale[0]=0.,1.
    z = (x-center)/scale
    main_dim = z.shape[1]
    groups = sorted(counts)
    if family == 'hierarchical':
        # Penalized group intercept/flow slopes are nuisance effects. An unseen
        # batch uses the shared coefficients, then current history calibrates it.
        random = np.zeros((len(rows),3*len(groups)))
        for i,row in enumerate(rows):
            j=groups.index(row['group'])*3
            random[i,j:j+3]=row['x'][family][:3]
        z=np.column_stack([z,random])
    y=np.array([np.log(r['actual']/r['base']) if target=='log' else
                (r['actual']-(r['anchor'] if target=='increment' else r['base']))/r['base'] for r in rows])
    penalty=np.full(z.shape[1],ridge*.01);penalty[0]=ridge*.001
    penalty[main_dim:]=.01
    coef=np.linalg.solve(z.T@(weights[:,None]*z)+np.diag(penalty),z.T@(weights*y))
    return dict(family=family,target=target,ridge=ridge,center=center.tolist(),scale=scale.tolist(),
                coefficients=coef[:main_dim].tolist(),training_groups=groups,
                random_coefficients=coef[main_dim:].tolist())


def predict_row(model: dict, row: dict) -> float:
    x=(row['x'][model['family']]-np.array(model['center']))/np.array(model['scale'])
    y=float(x@np.array(model['coefficients']))
    if model['target']=='log':
        return float(row['base']*np.exp(np.clip(y,-3,3)))
    return max(.001,float((row['anchor'] if model['target']=='increment' else row['base'])+row['base']*y))


def record(rows: list, predictions: list, name: str, horizon: int) -> list:
    result=[]
    for uid in dict.fromkeys(r['uid'] for r in rows):
        indexes=[i for i,r in enumerate(rows) if r['uid']==uid]
        first=rows[indexes[0]]
        errors=np.array([predictions[i]-rows[i]['actual'] for i in indexes])
        result.append(dict(uid=uid,group=first['group'],date=first['date'],block=first['block'],model=name,
            horizon_s=horizon,rmse_px=float(np.sqrt(np.mean(errors**2))),
            relative_rmse=float(np.sqrt(np.mean(errors**2))/first['base']),
            relative_errors=(errors/first['base']).tolist(),
            origins=[rows[i]['origin'] for i in indexes],predictions=[float(predictions[i]) for i in indexes]))
    return result


def select(scores: list, horizon: int) -> str:
    rows=[r for r in scores if r['horizon_s']==horizon]
    if not rows:return 'existing_offset'
    def loss(name: str) -> float:
        subset=[r for r in rows if r['model']==name]
        return float(np.mean([np.mean([r['relative_rmse'] for r in subset if r['group']==g]) for g in {r['group'] for r in subset}]))
    # Existing method wins exact ties; selection is never based on target-date loss.
    return min(['existing_offset','last']+sorted({r['model'] for r in rows}-{'existing_offset','last'}),key=loss)


def predict_package(package: dict, *, q_before: list, q_after: list, pre_bins: list,
                    completed_bins: list, horizon_s: int = 10,
                    pre_quality: float | None = None, completed_quality: list | None = None) -> dict:
    """Offline main-model interface, with explicit pixel units and flow bounds."""
    from tools.evaluate_response_transfer import baseline
    if package.get('schema')!='comprehensive-offline-v1' or horizon_s not in (10,30,60):
        raise ValueError('Unsupported package or horizon')
    if len(pre_bins)!=30 or len(completed_bins)+horizon_s//10>30:
        raise ValueError('Expected 30 pre-stage bins and target within 300 seconds')
    if any(v is not None and (not np.isfinite(v) or v<=0) for v in pre_bins+completed_bins):
        raise ValueError('Positive finite measurements or None required')
    q0,q1=np.asarray(q_before,float),np.asarray(q_after,float)
    if q0.shape!=(2,) or q1.shape!=(2,) or not np.isfinite([q0,q1]).all() or np.any(q0<=0) or np.any(q1<=0):
        raise ValueError('Two positive finite flows required')
    pre=np.array([np.nan if v is None else v for v in pre_bins])
    history=np.array([np.nan if v is None else v for v in completed_bins])
    base=baseline(pre);selected=package['selected'][str(horizon_s)]
    model=selected['model'];name=selected['name']
    valid=history[np.isfinite(history)];anchor=float(valid[-1]) if len(valid) else base
    if name=='last':value=anchor
    elif name=='existing_offset':
        flow=package['flow_model']
        plan=forecast(pre,q0,q1,flow)['flow'] if flow else np.full(30,base)
        value=predict(plan,base,completed_bins,horizon_s,'q2_offset')
    else:
        if model['family'] in ('quality','hierarchical'):
            if pre_quality is None or completed_quality is None or len(completed_quality)!=len(completed_bins):
                raise ValueError('Quality-model inputs must include matched causal quality fractions')
            if any(not np.isfinite(v) or not 0<=v<=1 for v in [pre_quality]+completed_quality):
                raise ValueError('Quality fractions must lie in [0,1]')
        p=dict(pre=pre,base=base,q0=q0,q1=q1,pre_quality=pre_quality if pre_quality is not None else 0.)
        x=features(p,history,completed_quality or [],horizon_s,model['family'])
        value=predict_row(model,dict(x={model['family']:x},base=base,anchor=anchor))
    outside=bool(np.any(np.vstack([q0,q1])<package['flow_min']) or np.any(np.vstack([q0,q1])>package['flow_max']))
    radius=selected['error_radius']*base
    return dict(predicted_length_px=float(value),model=name,
                empirical_error_range_px=[max(.001,value-radius),value+radius],
                outside_training_flow_bounds=outside,
                q1_effect_unmodeled=bool(name=='existing_offset' and abs(q1[0]-q0[0])>1e-6),
                target_interval_s=[(len(completed_bins)+horizon_s//10-1)*10,(len(completed_bins)+horizon_s//10)*10],
                note='Pixel axial length; empirical range not guaranteed; flow rectangle is not dense coverage',
                control_authorized=False)


def run(root: Path, output: Path) -> None:
    if output.exists():raise ValueError('Refusing overwrite')
    pairs,excluded=load_pairs(root);quality=quality_index(root)
    datasets={h:examples(pairs,quality,h) for h in (10,30,60)}
    scores=[];folds={}
    for date in sorted({p['date'] for p in pairs})[1:]:
        flow=fit_past(pairs,date)['q2']
        policy={str(h):select(scores,h) for h in (10,30,60)}
        models={};baseline_plans={}
        for p in [p for p in pairs if p['date']==date]:
            baseline_plans[p['uid']]=forecast(p['pre'],p['q0'],p['q1'],flow)['flow'] if flow else np.full(30,p['base'])
        for h,allrows in datasets.items():
            train=[r for r in allrows if r['date']<date];test=[r for r in allrows if r['date']==date]
            models[str(h)]={}
            for family in FAMILIES:
                for target in TARGETS:
                    for ridge in RIDGES:
                        name=f'{family}/{target}/{ridge:g}'
                        model=fit(train,family,target,ridge)
                        scores+=record(test,[predict_row(model,r) for r in test],name,h)
                        models[str(h)][name]=model
            baseline=[]
            pairmap={p['uid']:p for p in pairs}
            for r in test:
                p=pairmap[r['uid']]
                history=[float(v) if np.isfinite(v) else None for v in p['post'][:r['origin']]]
                baseline.append(predict(baseline_plans[r['uid']],p['base'],history,h,'q2_offset'))
            scores+=record(test,baseline,'existing_offset',h)
            scores+=record(test,[r['anchor'] for r in test],'last',h)
        folds[date]=dict(policy=policy,models=models,flow_model=flow)
        print(date,policy,flush=True)
    output.mkdir(parents=True)
    write(output/'scores.json',scores);write(output/'folds.json',folds);write(output/'excluded_pairs.json',excluded)
    last=folds['20261026'];chosen={}
    for h,name in last['policy'].items():
        errors=[e for r in scores if r['date']<'20261026' and str(r['horizon_s'])==h and r['model']==name for e in r['relative_errors']]
        chosen[h]=dict(name=name,model=last['models'][h].get(name),error_radius=float(np.quantile(np.abs(errors),.9)))
    trainpairs=[p for p in pairs if p['date']<'20261026']
    flows=np.vstack([p[k] for p in trainpairs for k in ('q0','q1')])
    write(output/'package.json',dict(schema='comprehensive-offline-v1',selected=chosen,flow_model=last['flow_model'],
        flow_min=flows.min(axis=0).tolist(),flow_max=flows.max(axis=0).tolist(),trained_before='20261026',control_authorized=False))
    lines=['# 六方向统一模型评估','','比较7个特征族×3个预测目标×3个正则强度，共63个候选；加现有历史Q2偏置及最近值。按日期向前拟合并用更早日期回放按完整块等权选方法。目标日期所有轮均隔离。样本是时间箱，不能当成独立实验数。','','特征族：Q1/Q2分别作用、流量比与总流量、低阶交互、切换前状态、正反向及双时间尺度动态、测量质量、批次随机截距/斜率的惩罚模型。目标分别为相对基线、对数比例、相对最近值增量。所有模型输出相同像素滴长指标。','','质量只使用已有候选检出比例、缺测率及尺寸波动；没有统一的原图对比度/曝光标签，因此不宣称已区分成像异常与物理变化。历史与26日采样口径不同，检出比例也可能受真实液滴数量影响。','','|日期|跨度s|历史选择|平均RMSE px|现有偏置RMSE px|','|---|---:|---|---:|---:|']
    for date,fold in folds.items():
        for h in (10,30,60):
            name=fold['policy'][str(h)]
            a=[r['rmse_px'] for r in scores if r['date']==date and r['horizon_s']==h and r['model']==name]
            b=[r['rmse_px'] for r in scores if r['date']==date and r['horizon_s']==h and r['model']=='existing_offset']
            lines.append(f'|{date}|{h}|{name}|{np.mean(a):.3f}|{np.mean(b):.3f}|')
    lines+=['','批次随机效应在新批次不可直接得知，预测只使用共享参数及当前已观测状态；没有把同日测试数据拿去估计批次标签。训练流量范围只是覆盖外框，不证明整个矩形均已采样。所有结果是已见历史数据上的开发比较，不是新的前瞻验证。']
    (output/'统一评估结果.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();run(a.root,a.output)
