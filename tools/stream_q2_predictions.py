"""Stateful device-free Q2 predictions with explicit sequential observation bins."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.prediction_model_lab import curve,read,write,rolling

HORIZONS=(10,30,60)


class OfflineStepPredictor:
    """One step session; forecast before ingesting its target observation.

    Selection is fixed at construction from direction and horizon. It is a
    retrospective development policy, not a newly validated controller.
    """
    def __init__(self, package: dict, *, base: float, q_before: float, q_after: float,
                 q1: float = 70.) -> None:
        if (package.get('schema')!='local-q2-prediction-candidates-v1' or q1!=70
                or package.get('q1_fixed')!=70 or package.get('sample_period_s')!=10):
            raise ValueError('Unsupported prediction scope')
        settings=package.get('rolling',{})
        if settings.get('alpha')!=.25 or settings.get('clipped_innovation_px')!=2.:
            raise ValueError('Unsupported correction settings')
        self.package=deepcopy(package)
        self.base=base
        self.planned={name:curve(model,base,q_before,q_after) for name,model in self.package['models'].items()}
        self.offsets={name:dict(residual=0.,clipped_residual=0.) for name in self.planned}
        self.next_index=0;self.last=base;self.last_valid_index=-1;self.missing=0
        if q_after>q_before:
            self.policy={10:('plateau_directional','clipped_residual'),30:('plateau_directional','residual'),60:('plateau_directional','open')}
        elif q_after<q_before:
            self.policy={10:('frozen_first_order','last'),30:('frozen_first_order','open'),60:('frozen_first_order','open')}
        else:
            self.policy={h:('frozen_first_order','last') for h in HORIZONS}
        if any(name not in self.planned for name,_ in self.policy.values()):
            raise ValueError('Missing policy model')

    def forecasts(self) -> list[dict]:
        rows=[]
        for h in HORIZONS:
            target=self.next_index+h//10-1
            if target>=30:continue
            name,mode=self.policy[h]
            planned=float(self.planned[name][target])
            value=self.last if mode=='last' else planned+(self.offsets[name][mode] if mode!='open' else 0.)
            rows.append(dict(origin_s=self.next_index*10,horizon_s=h,target_bin=target,
                             target_interval_s=[target*10,(target+1)*10],model=name,mode=mode,
                             predicted_length_px=max(float(value),.001),last_value_baseline_px=float(self.last),
                             frozen_fir_px=float(self.planned['frozen_fir'][target]),
                             consecutive_missing_bins=self.missing,
                             last_post_observation_age_s=None if self.last_valid_index<0 else (self.next_index-self.last_valid_index-1)*10,
                             observation_status='missing_recent' if self.missing else 'baseline_only' if self.last_valid_index<0 else 'observed',
                             control_authorized=False))
        return rows

    def observe(self, bin_index: int, value: float | None) -> None:
        if type(bin_index) is not int or bin_index!=self.next_index or bin_index>=30:
            raise ValueError('Expected next sequential bin within 0..29; missing bins require None')
        if value is not None and (isinstance(value,bool) or not np.isfinite(value) or value<=0):
            raise ValueError('Observation must be positive finite or None')
        if value is None:
            self.missing+=1
        else:
            for name,states in self.offsets.items():
                for mode in states:
                    innovation=value-self.planned[name][bin_index]-states[mode]
                    if mode=='clipped_residual':innovation=float(np.clip(innovation,-2.,2.))
                    states[mode]+=.25*innovation
            self.last=float(value);self.last_valid_index=bin_index;self.missing=0
        self.next_index+=1


def run(package_path: Path,reuse: Path,output: Path) -> None:
    if output.exists():raise ValueError('Refusing overwrite')
    package=read(package_path);blocks=read(reuse/'today_block_statistics.json')
    # Verify the exact data used for model development, without pinning callers
    # to the old training-script source hash for inference.
    data_path=reuse/'today_block_statistics.json'
    expected=package['source_hashes'].get(str(data_path))
    if expected!=hashlib.sha256(data_path.read_bytes()).hexdigest():raise ValueError('Development data hash mismatch')
    output.mkdir(parents=True);all_rows=[];summary=[];checked=0
    sessions={}
    for b in blocks:
        path=reuse.parent/'captures'/b['session']/'session_summary.json'
        ss=read(path);sessions[b['block']]=hashlib.sha256(path.read_bytes()).hexdigest()
        q0=ss['segments'][0]['q2_ul_min'];q1=ss['segments'][1]['q2_ul_min']
        engine=OfflineStepPredictor(package,base=b['pre_tail'],q_before=q0,q_after=q1)
        observed=np.array([v['value'] if v['qualified'] else np.nan for v in b['bins'][1]],float)
        issued=[]
        for index in range(30):
            issued.extend(engine.forecasts())
            engine.observe(index,float(observed[index]) if np.isfinite(observed[index]) else None)
        assert engine.forecasts()==[]
        for h in HORIZONS:
            name,mode=engine.policy[h]
            batch=rolling(observed,engine.planned[name],b['pre_tail'],h//10,mode)
            subset=[r for r in issued if r['horizon_s']==h]
            assert np.allclose([r['predicted_length_px'] for r in subset],batch,rtol=0,atol=1e-12)
            checked+=len(subset)
            scored=[]
            for r in subset:
                actual=observed[r['target_bin']]
                row=dict(block=b['block'],role=b['role'],**r,observed_length_px=float(actual) if np.isfinite(actual) else None)
                row['error_px']=r['predicted_length_px']-float(actual) if np.isfinite(actual) else None
                all_rows.append(row)
                if np.isfinite(actual):scored.append(row)
            def error(key):
                return float(np.sqrt(np.mean([(r[key]-r['observed_length_px'])**2 for r in scored]))) if scored else None
            summary.append(dict(block=b['block'],role=b['role'],horizon_s=h,model=name,mode=mode,
                                issued=len(subset),scored=len(scored),rmse=error('predicted_length_px'),
                                last_value_rmse=error('last_value_baseline_px'),frozen_fir_rmse=error('frozen_fir_px')))
    with (output/'predictions.ndjson').open('x',encoding='utf-8') as f:
        for r in all_rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    write(output/'summary.json',dict(policy='direction_horizon_v1',policy_selection='Retrospective selection on already viewed validation results; not new independent validation',
        model_package_sha256=hashlib.sha256(package_path.read_bytes()).hexdigest(),runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_session_hashes=sessions,stream_batch_matches=checked,blocks=summary,hardware_connected=False))
    lines=['# 连续离线预测开发结果','',
           '输入一个已完成的10秒箱即可更新状态，下一次调用返回10/30/60秒目标箱预测。先发预测，后读目标观测；缺测用None保留时间。没有重新拟合模型。', '',
           '方向/跨度策略依据之前已查看的验证结果选定，因此本次是工程复现，不是新的泛化验证。所有八轮都回放，训练、对照和验证用途保留。', '',
           '|块|跨度秒|方法|预测RMSE px|保持RMSE px|原FIR RMSE px|', '|---|---:|---|---:|---:|---:|']
    for r in summary:
        lines.append(f"|{r['block']}|{r['horizon_s']}|{r['model']}/{r['mode']}|{r['rmse']:.3f}|{r['last_value_rmse']:.3f}|{r['frozen_fir_rmse']:.3f}|")
    lines+=['',f'共{len(all_rows)}条预测，全部与既有批量因果回放一致。每条保存发出时刻、目标区间、模型、缺测状态、实际值和误差。', '',
            '模型范围：原成像像素口径，油70、水20/25，单次切换后300秒；不跨芯片外推。缺测时保留预测并明确标记，不把缺测当作零长度。该模块不连接泵或生成控制指令。']
    (output/'离线预测开发结果.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(dict(predictions=len(all_rows),stream_batch_matches=checked,validation=[r for r in summary if r['role']=='prospective_validation']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package',type=Path,required=True);p.add_argument('--reuse',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.package,a.reuse,a.output)
