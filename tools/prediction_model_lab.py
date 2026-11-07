"""Fit callable local Q2 models and evaluate causal forecasts without hardware."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

TIMES=np.arange(5.,300.,10.)
TAUS=(5.,10.,20.,40.,80.,160.)
DELAYS=(0.,10.,20.,40.)


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write(path: Path, data) -> None:
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')


def curve(model: dict, base: float, q_before: float, q_after: float) -> np.ndarray:
    """Predict one 300-second isolated Q2 step, Q1 fixed at 70, lengths in pixels."""
    if not np.isfinite(base) or base<=0 or q_before not in (20,25) or q_after not in (20,25):
        raise ValueError('Positive baseline and Q2 states 20/25 required')
    if model['kind']=='directional':
        model=model['up' if q_after>q_before else 'down']
    if model['kind']=='fir':
        knots=np.array(model['knots_s'])
        response=np.clip((TIMES[:,None]-knots[:-1])/np.diff(knots),0,1)@np.array(model['coefficients'])
    else:
        response=model['gain']*(1-np.exp(-np.maximum(TIMES-model.get('delay_s',0),0)/model['tau_s']))
    result=base*np.exp(np.log(q_after/q_before)*response)
    if not np.isfinite(result).all() or np.any(result<=0): raise ValueError('Invalid forecast')
    return result


def fit_dynamic(blocks: list[dict]) -> dict:
    if not blocks or any(b['role']!='training' for b in blocks):
        raise ValueError('Only explicit training blocks may fit model parameters')
    best=None
    for tau in TAUS:
        for delay in DELAYS:
            xx=[];yy=[]
            for b in blocks:
                x=np.log(b['q_after']/b['q_before'])*(1-np.exp(-np.maximum(TIMES-delay,0)/tau))
                y=np.array(b['post'],float);good=np.isfinite(y)&(y>0)
                xx.extend(x[good]);yy.extend(np.log(y[good]/b['base']))
            x=np.asarray(xx);y=np.asarray(yy)
            if x@x<=0: raise ValueError('Training excitation missing')
            gain=float(x@y/(x@x));loss=float(np.mean((x*gain-y)**2))
            if best is None or loss<best['training_log_mse']:
                best=dict(kind='fopdt',gain=gain,tau_s=tau,delay_s=delay,training_log_mse=loss)
    return best


def fit_models(blocks: list[dict], frozen: dict) -> dict:
    train=[b for b in blocks if b['role']=='training']
    groups={key:[b for b in train if (b['q_after']>b['q_before'])==flag] for key,flag in [('up',True),('down',False)]}
    dynamic={key:fit_dynamic(rows) for key,rows in groups.items()}
    plateau={}
    for key,rows in groups.items():
        x=np.array([np.log(b['q_after']/b['q_before']) for b in rows])
        y=np.array([np.log(np.nanmedian(b['post'][6:18])/b['base']) for b in rows])
        plateau[key]=dict(kind='fopdt',gain=float(x@y/(x@x)),tau_s=dynamic[key]['tau_s'],delay_s=dynamic[key]['delay_s'])
    return dict(frozen_fir=frozen['models']['fir'],frozen_first_order=frozen['models']['first_order'],
                fitted_shared=fit_dynamic(train),fitted_directional=dict(kind='directional',**dynamic),
                plateau_directional=dict(kind='directional',**plateau))


def rolling(observed: np.ndarray, planned: np.ndarray, base: float, horizon: int,
            mode: str) -> np.ndarray:
    """At origin t, only bins strictly before t are available; target=t+h-1."""
    if horizon not in (1,3,6) or mode not in ('open','last','residual','clipped_residual'):
        raise ValueError('Unknown rolling forecast settings')
    if len(observed)!=30 or len(planned)!=30: raise ValueError('Expected thirty 10-second bins')
    offset=0.;last=base;out=[]
    for t in range(30):
        target=t+horizon-1
        if target<30:
            value=last if mode=='last' else planned[target]+(offset if mode in ('residual','clipped_residual') else 0)
            out.append(max(float(value),.001))
        if np.isfinite(observed[t]):
            last=float(observed[t]);innovation=observed[t]-planned[t]-offset
            if mode=='clipped_residual': innovation=float(np.clip(innovation,-2.,2.))
            offset+=.25*innovation
    return np.asarray(out)


def rmse(a,b) -> float | None:
    a=np.asarray(a);b=np.asarray(b);good=np.isfinite(a)&np.isfinite(b)
    return float(np.sqrt(np.mean((a[good]-b[good])**2))) if good.any() else None


def forecast_from_history(package: dict, *, model_name: str, base: float,
                          q_before: float, q_after: float, completed_bins: list[float | None],
                          horizon_s: int = 10, mode: str = 'open') -> dict:
    """Predict a future bin using only completed observations supplied by caller.

    Missing bins must be represented by None rather than removed. Bin duration
    is ten seconds; horizon 10 means the next bin, not its midpoint timestamp.
    """
    if package.get('schema')!='local-q2-prediction-candidates-v1' or package.get('q1_fixed')!=70:
        raise ValueError('Unsupported package')
    if isinstance(horizon_s,bool) or horizon_s not in (10,30,60): raise ValueError('Unsupported horizon')
    if any(v is not None and (isinstance(v,bool) or not np.isfinite(v) or v<=0) for v in completed_bins):
        raise ValueError('Observed lengths must be positive finite values or None')
    h=horizon_s//10;t=len(completed_bins);target=t+h-1
    if target>=30: raise ValueError('Target outside registered 300-second step')
    planned=curve(package['models'][model_name],base,q_before,q_after)
    observed=np.full(30,np.nan)
    observed[:t]=[np.nan if v is None else v for v in completed_bins]
    prediction=rolling(observed,planned,base,h,mode)[t]
    return dict(predicted_length_px=float(prediction),origin_s=t*10,
                target_interval_s=[target*10,(target+1)*10],target_midpoint_s=target*10+5,
                observations_available_through_s=t*10,model=model_name,mode=mode,
                missing_completed_bins=sum(v is None for v in completed_bins),control_authorized=False)


def evaluate(block: dict, models: dict) -> list[dict]:
    observed=np.array(block['post'],float);out=[]
    for h in (1,3,6):
        target=observed[h-1:]
        for name,model in models.items():
            planned=curve(model,block['base'],block['q_before'],block['q_after'])
            for mode in ('open','residual','clipped_residual'):
                prediction=rolling(observed,planned,block['base'],h,mode)
                out.append(dict(block=block['block'],role=block['role'],horizon_s=h*10,model=name,mode=mode,
                                rmse=rmse(prediction,target),targets=int(np.isfinite(target).sum()),
                                middle_rmse=rmse(prediction[max(0,6-(h-1)):18-(h-1)],observed[max(6,h-1):18]),
                                predictions=prediction.tolist()))
        pred=rolling(observed,np.zeros(30),block['base'],h,'last')
        out.append(dict(block=block['block'],role=block['role'],horizon_s=h*10,model='last_value',mode='last',
                        rmse=rmse(pred,target),targets=int(np.isfinite(target).sum()),predictions=pred.tolist()))
    return out


def stress(models: dict) -> dict:
    """Assumed plants around fitted dynamics, paired noise across all predictors."""
    aggregate=defaultdict(list);runs=0
    for direction,q0,q1 in [('up',20,25),('down',25,20)]:
        fitted=models['fitted_directional'][direction]
        for gain_factor in (.7,1.,1.3):
            for tau_factor in (.5,1.,2.):
                for extra_delay in (0.,20.):
                    for scenario in ('nominal','drift','physical_step','measurement_spike','missing'):
                        for seed in range(4):
                            plant=dict(fitted,gain=fitted['gain']*gain_factor,tau_s=fitted['tau_s']*tau_factor,delay_s=fitted['delay_s']+extra_delay)
                            truth=curve(plant,70.,q0,q1)
                            if scenario=='drift': truth+=np.arange(30)*(-3./29)
                            if scenario=='physical_step': truth[18:]-=6.
                            obs=truth+np.random.default_rng(seed).normal(0,1.,30)
                            if scenario=='measurement_spike': obs[[8,19,24]]+=np.array([8.,-8.,8.])
                            if scenario=='missing': obs[18:24]=np.nan
                            runs+=1
                            for h in (1,3,6):
                                for name,model in models.items():
                                    planned=curve(model,70.,q0,q1)
                                    for mode in ('open','residual','clipped_residual'):
                                        error=rmse(rolling(obs,planned,70.,h,mode),truth[h-1:])
                                        aggregate[(direction,scenario,h*10,name,mode)].append(error)
                                aggregate[(direction,scenario,h*10,'last_value','last')].append(rmse(rolling(obs,np.zeros(30),70.,h,'last'),truth[h-1:]))
    return dict(simulated_runs=runs,noise_sigma_px=1.,gain_factors=[.7,1.,1.3],tau_factors=[.5,1.,2.],extra_delay_s=[0,20],
                assumptions='Fitted first-order plants plus assumed perturbations, not measured physical ranges or proof of closed-loop performance. Noise and disturbances are shared across compared methods.',
                scores=[dict(direction=k[0],scenario=k[1],horizon_s=k[2],model=k[3],mode=k[4],mean_rmse=float(np.mean(v)),p90_rmse=float(np.percentile(v,90)),runs=len(v)) for k,v in aggregate.items()])


def run(reuse: Path,frozen_path: Path,output: Path) -> None:
    if output.exists(): raise ValueError('Refusing overwrite')
    stats=read(reuse/'today_block_statistics.json');blocks=[]
    for s in stats:
        session=read(reuse.parent/'captures'/s['session']/'session_summary.json')
        blocks.append(dict(block=s['block'],role=s['role'],base=s['pre_tail'],
                           q_before=session['segments'][0]['q2_ul_min'],q_after=session['segments'][1]['q2_ul_min'],
                           post=[b['value'] if b['qualified'] else None for b in s['bins'][1]]))
    frozen=read(frozen_path);models=fit_models(blocks,frozen)
    output.mkdir(parents=True)
    package=dict(schema='local-q2-prediction-candidates-v1',models=models,
                 q1_fixed=70,q2_states=[20,25],length_unit='registered strip pixels',sample_period_s=10,
                 fitted_training_blocks=[b['block'] for b in blocks if b['role']=='training'],
                 rolling=dict(alpha=.25,clipped_innovation_px=2.,horizons_s=[10,30,60]),
                 status='callable offline prediction candidate; not hardware control authorization',
                 source_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [reuse/'today_block_statistics.json',frozen_path,Path(__file__)]},
                 validation_outcomes_previously_seen=True,independent_new_validation=False)
    write(output/'model_package.json',package)
    scores=[r for b in blocks for r in evaluate(b,models)]
    write(output/'recorded_scores.json',scores)
    simulation=stress(models);write(output/'simulation.json',simulation)
    # Explicit future perturbation checks across models, horizons and correction modes.
    checks=0
    for b in blocks:
        obs=np.array(b['post'],float)
        for model in models.values():
            planned=curve(model,b['base'],b['q_before'],b['q_after'])
            for h in (1,3,6):
                for mode in ('open','last','residual','clipped_residual'):
                    original=rolling(obs,planned,b['base'],h,mode)
                    for cut in (0,5,15,25):
                        altered=obs.copy();altered[cut:]+=1000
                        changed=rolling(altered,planned,b['base'],h,mode)
                        assert np.array_equal(original[:cut+1],changed[:cut+1]);checks+=1
    # Poison all non-training outcomes: fitted parameters must be identical.
    poisoned=[dict(b,post=[999.]*30) if b['role']!='training' else b for b in blocks]
    assert fit_models(poisoned,frozen)==models
    write(output/'verification.json',dict(causality_checks=checks,nontraining_poison_invariance=True,hardware_connected=False))
    lines=['# 可调用预测模型与仿真比较','',
           '只用R_train/F_train拟合新参数。验证结果此前已查看，本次属于回顾性模型开发；原冻结评分与原图不改。所有模型可通过tools.prediction_model_lab.curve调用，短期预测用rolling调用。', '',
           '## 完整验证曲线：各预测跨度最低误差组合','',
           '下表是看过验证结果后的描述性排名，不是独立验证选型。每个跨度仅在相同目标箱上比较；修正模型使用此前已完成的观测，open模型不使用切换后观测。', '',
           '|块|跨度秒|最低RMSE模型|方式|RMSE px|上一箱保持px|', '|---|---:|---|---|---:|---:|']
    for block in ('F_val','R_val'):
        for h in (10,30,60):
            rows=[r for r in scores if r['block']==block and r['horizon_s']==h]
            best=min(rows,key=lambda r:r['rmse']);last=next(r for r in rows if r['mode']=='last')
            lines.append(f"|{block}|{h}|{best['model']}|{best['mode']}|{best['rmse']:.3f}|{last['rmse']:.3f}|")
    lines+=['','## 全300秒事前响应模型比较','','|模型|正向RMSE px|反向RMSE px|','|---|---:|---:|']
    for name in models:
        rows=[next(r for r in scores if r['block']==block and r['horizon_s']==10 and r['model']==name and r['mode']=='open') for block in ('F_val','R_val')]
        lines.append(f"|{name}|{rows[0]['rmse']:.3f}|{rows[1]['rmse']:.3f}|")
    lines+=['','## 仿真范围','',f"完成{simulation['simulated_runs']}组仿真：正反方向、增益0.7/1/1.3倍、时间常数0.5/1/2倍、额外延迟0/20秒，叠加正常、缓慢漂移、物理阶跃、测量尖峰和缺测场景。误差相对仿真真值计算。每个方法使用相同噪声和扰动。",'',
            '上述变化范围是压力测试假设，不是由两次训练实验确认的物理范围。模拟被控对象采用拟合的一阶结构，因此有结构偏好；真实记录评分需一起看。此处测试预测鲁棒性，不证明控制器闭环稳定。', '',
            '## 可用范围与调用','',
            '模型包可用于同一成像口径、油70、水20/25、局部基线附近的离线预测。不是跨芯片通用标定。各方向只有一个训练轮，不足以区分方向差异与批次差异；历史不同几何的数据不混入同一长度拟合。', '',
            '```python','from tools.prediction_model_lab import read, curve, rolling','from pathlib import Path',
            "package = read(Path('model_package.json'))","planned = curve(package['models']['fitted_directional'], 73.0, 20, 25)",
            '# planned包含5、15、…、295秒的预测；rolling对完整回放按先预测后更新执行。','```','',
            f'通过{checks}次未来观测扰动检查；污染所有非训练轮结果不会改变拟合参数。全部评分、预测数组、仿真分组结果和参数均保留。']
    (output/'预测模型比较.md').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines[:22]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reuse',type=Path,required=True);p.add_argument('--frozen',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.reuse,a.frozen,a.output)
