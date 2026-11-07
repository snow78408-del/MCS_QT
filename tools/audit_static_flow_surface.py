"""Independent fixed-window flow-only surface audit; no outcome anchoring."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import read,write


def design(q: np.ndarray, model: str) -> np.ndarray:
    q=np.atleast_2d(q)
    if model=='constant':return np.ones((len(q),1))
    if model=='linear':return np.column_stack([np.ones(len(q)),(q[:,0]-70)/20,(q[:,1]-20)/5])
    return np.column_stack([np.ones(len(q)),np.log(q[:,0]/70),np.log(q[:,1]/20)])


def fit_predict(train: list, test: list, model: str) -> np.ndarray:
    x=design(np.array([[r['q1'],r['q2']] for r in train]),model)
    y=np.array([r['value'] for r in train]);target=np.log(y) if model=='power' else y
    coef=np.linalg.lstsq(x,target,rcond=None)[0]
    pred=design(np.array([[r['q1'],r['q2']] for r in test]),model)@coef
    return np.exp(pred) if model=='power' else pred


def run(root: Path, output: Path) -> None:
    if output.exists():raise ValueError('Refusing overwrite')
    stages=read(root/'cross_domain_project_20261024/offline_completion_20261024/cross_date_1hz_curated.json')['stages']
    recent=root/'next_day_design_20261026'
    for b in read(recent/'offline_reuse_20261026/today_block_statistics.json'):
        session=read(recent/'captures'/b['session']/'session_summary.json')
        for i,s in enumerate(session['segments']):
            stages.append(dict(uid=f"20261026_{b['block']}_{i+1}",date='20261026',block=b['block'],q1=s['q1_ul_min'],q2=s['q2_ul_min'],exclusion=None,
                bins={'main':[dict(value=v['value'] if v['qualified'] else None) for v in b['bins'][i]]}))
    points=[];drift=[]
    for s in stages:
        v=np.array([np.nan if b['value'] is None else b['value'] for b in s['bins']['main']])
        med=[]
        for name,a,b in [('middle',6,18),('tail',18,30)]:
            valid=np.isfinite(v[a:b]);value=float(np.nanmedian(v[a:b])) if valid.sum()>=10 else None
            med.append(value)
            points.append(dict(uid=s['uid'],date=s['date'],block=s['block'],q1=s['q1'],q2=s['q2'],window=name,value=value,
                               excluded=s.get('exclusion'),valid_bins=int(valid.sum())))
        if all(x is not None for x in med):drift.append(dict(uid=s['uid'],date=s['date'],block=s['block'],q1=s['q1'],q2=s['q2'],tail_minus_middle_px=med[1]-med[0],excluded=s.get('exclusion')))
    scores=[]
    for window in ('middle','tail'):
        for date in sorted({s['date'] for s in stages}):
            rows=[r for r in points if r['date']==date and r['window']==window and r['value'] is not None and not r['excluded']]
            for model in ('constant','linear','power'):
                for block in sorted({r['block'] for r in rows}):
                    train=[r for r in rows if r['block']!=block];test=[r for r in rows if r['block']==block]
                    if len(train)<3:continue
                    x=design(np.array([[r['q1'],r['q2']] for r in train]),model)
                    rank=int(np.linalg.matrix_rank(x))
                    pred=fit_predict(train,test,model)
                    for row,y in zip(test,pred):scores.append(dict(**row,model=model,prediction=float(y),error=float(y-row['value']),design_rank=rank,columns=x.shape[1],training_ids=[r['uid'] for r in train]))
    output.mkdir(parents=True);write(output/'points.json',points);write(output/'drift.json',drift);write(output/'holdout_predictions.json',scores)
    lines=['# 独立Q1/Q2固定时窗曲面审核','','先按统一规则提取60–180秒和180–300秒两个窗口，每窗至少10/12个有效10秒箱。两窗均保留，不以符合预期选稳态。窗口统计不是物理稳态证明。所有六日期保留，旧排除标记不解除。','','各日期分别拟合，以整个补液块留出；仅Q1/Q2作为输入，不使用留出块均值或尺寸锚点。日期分组只是测量域近似，不等于固定芯片/视野。秩不足的二维模型不能声称识别两个独立流量效应。','','|日期|窗口|常数RMSE px|线性RMSE px|幂律RMSE px|','|---|---|---:|---:|---:|']
    for date in sorted({r['date'] for r in scores}):
        for window in ('middle','tail'):
            vals=[]
            for model in ('constant','linear','power'):
                rr=[r for r in scores if r['date']==date and r['window']==window and r['model']==model]
                vals.append(float(np.sqrt(np.mean([r['error']**2 for r in rr]))) if rr else None)
            lines.append(f'|{date}|{window}|'+ '|'.join('—' if v is None else f'{v:.3f}' for v in vals)+'|')
    lines+=['','## 同一阶段固定流量下的时间差','','|日期|合格段数|末窗−中窗绝对差中位px|最大绝对差px|','|---|---:|---:|---:|']
    for date in sorted({r['date'] for r in drift}):
        rr=[abs(r['tail_minus_middle_px']) for r in drift if r['date']==date and not r['excluded']]
        if rr:lines.append(f'|{date}|{len(rr)}|{np.median(rr):.3f}|{max(rr):.3f}|')
    lines+=['','时间差只能证明输出/测量随过程发生变化，无法区分润湿、表活吸附、背压、堵塞、温度或检测偏差。段内时间、累计运行时间和界面年龄是不同变量，不能直接用日期或序号代替。当前没有统一芯片累计接触时间记录，不能把f(Q1,Q2,t)拟合系数解释为表面活性动力学。']
    (output/'独立分析.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.root,a.output)
