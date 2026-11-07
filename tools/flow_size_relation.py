"""Explicit fixed-window Q1/Q2-to-length functions, with no recent-length input."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import read,write


def fit(rows: list) -> dict:
    dates=sorted({r['date'] for r in rows})
    q=np.array([[r['q1']-70,r['q2']-20] for r in rows],float)
    indicators=np.array([[float(r['date']==d) for d in dates] for r in rows])
    x=np.column_stack([indicators,q]);y=np.array([r['value'] for r in rows])
    coef=np.linalg.lstsq(x,y,rcond=None)[0]
    within=q.copy()
    for d in dates:
        mask=np.array([r['date']==d for r in rows]);within[mask]-=within[mask].mean(axis=0)
    points=np.array([[r['q1'],r['q2']] for r in rows])
    return dict(intercepts=dict(zip(dates,coef[:len(dates)].tolist())),b1=float(coef[-2]),b2=float(coef[-1]),
                flow_rank=int(np.linalg.matrix_rank(within)),within_flow_vectors=within.tolist(),
                flow_min=points.min(axis=0).tolist(),flow_max=points.max(axis=0).tolist(),
                domain_flow_centers={d:points[np.array([r['date']==d for r in rows])].mean(axis=0).tolist() for d in dates},
                observed_flows=np.unique(points,axis=0).tolist(),training_ids=[r['uid'] for r in rows],
                fit_rmse_px=float(np.sqrt(np.mean((x@coef-y)**2))))


def evaluate(model: dict, date: str, q1: float, q2: float) -> dict:
    if date not in model['intercepts']:raise ValueError('Unknown measurement domain; independent calibration required')
    q=np.array([q1,q2],float)
    if not np.isfinite(q).all() or np.any(q<=0):raise ValueError('Positive finite flows required')
    delta=q-[70.,20.]
    # Identifiability is affine: a measured line need not pass through 70/20.
    center=model.get('domain_flow_centers',{}).get(date)
    if center is None:
        # Old local packages retain their observed points. Shared legacy packages
        # lack domain-specific anchors, so report support as unknown below.
        center=np.mean(model['observed_flows'],axis=0) if len(model['intercepts'])==1 else None
    support_delta=q-np.asarray(center) if center is not None else delta
    space=np.array(model['within_flow_vectors'])
    projection=space.T@np.linalg.lstsq(space.T,support_delta,rcond=None)[0]
    value=model['intercepts'][date]+model['b1']*delta[0]+model['b2']*delta[1]
    return dict(length_px=float(value),unit='candidate_axial_strip_px',
                outside_flow_bounds=bool(np.any(q<model['flow_min']) or np.any(q>model['flow_max'])),
                unidentifiable_flow_direction=None if center is None else bool(np.linalg.norm(support_delta-projection)>1e-5),
                support_anchor_known=center is not None,
                observed_flow=bool(np.any(np.all(np.isclose(np.array(model['observed_flows']),q,atol=.001),axis=1))),
                physical_diameter_um=None,control_authorized=False)


def run(source: Path, output: Path) -> None:
    if output.exists():raise ValueError('Refusing overwrite')
    points=read(source);models={};scores=[]
    for window in ('middle','tail'):
        rows=[r for r in points if r['window']==window and r['value'] is not None and not r['excluded']]
        models[window]=dict(shared=fit(rows),local={d:fit([r for r in rows if r['date']==d]) for d in sorted({r['date'] for r in rows})})
        for d in models[window]['local']:
            for block in sorted({r['block'] for r in rows if r['date']==d}):
                test=[r for r in rows if r['date']==d and r['block']==block]
                train=[r for r in rows if not(r['date']==d and r['block']==block)]
                for kind,training in [('shared',train),('local',[r for r in train if r['date']==d])]:
                    if not training or d not in {r['date'] for r in training}:continue
                    model=fit(training)
                    constant=float(np.mean([r['value'] for r in training if r['date']==d]))
                    for r in test:
                        pred=evaluate(model,d,r['q1'],r['q2'])
                        scores.append(dict(uid=r['uid'],date=d,block=block,window=window,kind=kind,
                            observed=r['value'],predicted=pred['length_px'],error=pred['length_px']-r['value'],
                            constant_error=constant-r['value'],training_ids=model['training_ids'],
                            unsupported=pred['unidentifiable_flow_direction']))
    output.mkdir(parents=True)
    write(output/'relation_package.json',dict(schema='flow-size-relation-v1',models=models,
        formula='L_px=a_domain+b1*(Q1-70)+b2*(Q2-20)',primary_window='tail',
        window_definitions=dict(middle='60–180 seconds',tail='180–300 seconds'),
        time_note='Window-conditioned function, not continuous chip-age dynamics',control_authorized=False))
    write(output/'block_holdout.json',scores)
    lines=['# Q1/Q2—尺寸关系函数 v1','','这是只输入流量和已登记测量域的静态关系，不输入最近液滴尺寸。主窗口固定180–300秒，中窗60–180秒作敏感性分析；不按结果挑窗口。不宣称物理稳态已验收。日期只是测量域标签，不保证同芯片或视野。','','L_px = a_domain + b1·(Q1−70) + b2·(Q2−20)，Q单位μL/min。','','## 共享斜率候选','','|窗口|b1 px/(μL/min)|b2 px/(μL/min)|拟合RMSE px|','|---|---:|---:|---:|']
    for w,m in models.items():
        s=m['shared'];lines.append(f"|{w}|{s['b1']:.6f}|{s['b2']:.6f}|{s['fit_rmse_px']:.3f}|")
    lines+=['','## 主窗口各测量域的局部关系与留出误差','','|日期|a(70/20) px|b1|b2|可辨识输入秩|局部整块留出RMSE|共享整块留出RMSE|常数RMSE|','|---|---:|---:|---:|---:|---:|---:|---:|']
    for d,m in models['tail']['local'].items():
        rr=[r for r in scores if r['window']=='tail' and r['date']==d]
        rm=lambda kind,key:float(np.sqrt(np.mean([r[key]**2 for r in rr if r['kind']==kind])))
        lines.append(f"|{d}|{m['intercepts'][d]:.4f}|{m['b1']:.6f}|{m['b2']:.6f}|{m['flow_rank']}|{rm('local','error'):.3f}|{rm('shared','error'):.3f}|{rm('local','constant_error'):.3f}|")
    lines+=['','输入秩小于2时，未激励方向的数值系数不代表物理效应为零。23、26日只支持Q1=70下的Q2切片。共享斜率利用不同日期拼接信息，是候选假设，不能覆盖局部矛盾。未知芯片/测量域没有截距，接口拒绝无校准预测。','','固定效应截距由该测量域已登记数据拟合。留出评估每次移除整个补液块，重新拟合截距和斜率，不使用留出块均值回正。因此是同域新块评估，不是新芯片验证。','','没有独立验收的标尺、通道深度和直径定义，不生成D_μm公式。模型先交付轴向L_px。若后续定义体积等效直径，需经过长度标定、截面/端帽/液膜体积假设验证后才可换算，不能把轴向长度直接叫直径。']
    (output/'关系函数说明.md').write_text('\n'.join(lines),encoding='utf-8')
    print([(w,m['shared']['b1'],m['shared']['b2']) for w,m in models.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.source,a.output)
