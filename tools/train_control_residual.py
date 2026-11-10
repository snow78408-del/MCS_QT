"""Train residual forecast candidates on archived causal held-date predictions."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import hashlib,json
from pathlib import Path
import numpy as np

from backend.pid_control.residual_learning import ResidualHistory,fit_residual


def rebuild_formula_nominal(root,records):
    """Refit each static relation on earlier dates; reuse earlier dynamic timing.

    The resulting nominal is exactly a diameter FOPDT, as in the new controller,
    rather than the old exponential-of-log-length transient model.
    """
    from tools.full_vision_replay import read,sha
    from tools.evaluate_response_transfer import build_pairs
    from tools.post_pump_unified_model import fit,steady_rows
    from tools.adapt_historical_model import scale_for
    from backend.pid_control.historical_adapter import MeasurementAnchor,flow_features
    audit_path=root/'mpc_historical_validation_20261107_v2/results.json'
    audit=read(audit_path)
    dataset=next(Path(p) for p in audit['source_sha256'] if p.endswith('dataset.json'))
    if sha(dataset)!=audit['source_sha256'][str(dataset)]:raise ValueError('archived training dataset changed')
    allowed={r['uid'] for r in audit['source_checks']}
    stages=[s for s in read(dataset)['stages'] if s['uid'] in allowed]
    pairs,_=build_pairs(stages,'main');by_pair={p['uid']:p for p in pairs};by_stage={s['uid']:s for s in stages}
    steady,_=steady_rows(stages,'main');forbidden={r['uid'] for r in audit['pair_exclusions']}
    folds={};output=[]
    for old in audit['date_models']:
        date=old['evaluation_date']
        if not all(d<date for d in old['training_dates']):raise ValueError('noncausal timing fold')
        train=[p for p in steady if p['date']<date and p['uid'] not in forbidden]
        model=fit(train,quadratic=True,dynamic=False)
        if any(by_pair[uid]['date']>=date for uid in model['training_ids'] if uid in by_pair):
            raise ValueError('noncausal static training fold')
        folds[date]=dict(static=model,timing=old['model'],training_dates=old['training_dates'])
    for row in records:
        p=by_pair[row['uid']];fold=folds[row['date']]
        after=by_stage[row['uid'].split('->')[1]]
        anchor=MeasurementAnchor(*p['q0'],float(p['base']),scale_for(after['walls']),50.,50.,'historical_conditional',row['uid'])
        delta=flow_features(p['q1'],True)-flow_features(p['q0'],True)
        final_length=anchor.length_px*np.exp(delta@np.asarray(fold['static']['coefficients']))
        base=anchor.diameter(anchor.length_px);endpoint=anchor.diameter(final_length)
        tau=fold['timing']['tau_s'];delay=fold['timing']['delay_s']
        gain=-np.expm1(-max(0.,row['time_s']-delay)/tau)
        output.append(dict(row,old_nominal_conditional_um=row['predicted_conditional_um'],
            predicted_conditional_um=float(base+(endpoint-base)*gain)))
    return output,dict(folds=folds,dataset_sha256=sha(dataset),audit_sha256=sha(audit_path),
        nominal_kind='steady_diameter_fopdt')


def samples(records):
    groups=defaultdict(list)
    for row in records:
        if not all(d<row['date'] for d in row['training_dates']):raise ValueError('noncausal nominal model fold')
        groups[(row['date'],row['uid'])].append(row)
    result=[]
    for (date,uid),rows in sorted(groups.items()):
        rows=sorted(rows,key=lambda r:r['time_s']);history=ResidualHistory()
        by_time={r['time_s']:r for r in rows}
        for row in rows:
            history.add(row['time_s'],row['observed_conditional_um']-row['predicted_conditional_um'])
            if len(history.rows)<3:continue
            for horizon in (10.,30.):
                future=by_time.get(row['time_s']+horizon)
                if future is None:continue
                change=future['predicted_conditional_um']-row['predicted_conditional_um']
                x=history.features(nominal_change=change,horizon_s=horizon)
                target=future['observed_conditional_um']-future['predicted_conditional_um']-history.ema
                result.append(dict(date=date,uid=uid,horizon_s=horizon,time_s=row['time_s'],x=x.tolist(),y=target,
                    baseline_ema=history.ema,baseline_last_residual=history.rows[-1][1],
                    nominal_future=future['predicted_conditional_um'],last_observation=row['observed_conditional_um'],
                    truth=future['observed_conditional_um']))
    return result


def train(rows,config):
    counts=Counter((r['date'],r['uid']) for r in rows)
    dates=Counter(r['date'] for r in {r['uid']:r for r in rows}.values())
    weights=[1/(counts[(r['date'],r['uid'])]*dates[r['date']]) for r in rows]
    return fit_residual([r['x'] for r in rows],[r['y'] for r in rows],weights,**config)


def score(rows,predictions):
    by_group=defaultdict(list)
    for row,pred in zip(rows,predictions):by_group[(row['date'],row['uid'],row['horizon_s'])].append(pred-row['truth'])
    per=[dict(date=k[0],uid=k[1],horizon_s=k[2],mae=float(np.mean(abs(np.array(v)))),
        rmse=float(np.sqrt(np.mean(np.array(v)**2)))) for k,v in by_group.items()]
    dates=sorted({r['date'] for r in per})
    return dict(group_equal_mae=float(np.mean([np.mean([r['mae'] for r in per if r['date']==d]) for d in dates])),
        group_equal_rmse=float(np.mean([np.mean([r['rmse'] for r in per if r['date']==d]) for d in dates])),
        groups=per,queries=len(rows))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--experiments-root',type=Path)
    args=parser.parse_args()
    if args.output.exists():parser.error('refuse overwrite')
    raw=json.loads(args.data.read_text(encoding='utf-8'));records=raw['records'];nominal_evidence=None
    if args.experiments_root:
        records,nominal_evidence=rebuild_formula_nominal(args.experiments_root,records)
    rows=samples(records)
    dates=sorted({r['date'] for r in rows});held=dates[-1];inner_dates=dates[1:-1]
    configs=[dict(ridge=r,width=0) for r in (.1,1.,10.)]+[dict(ridge=1.,width=w,epochs=150,seed=101) for w in (4,8)]
    args.output.mkdir(parents=True)
    protocol=dict(source=str(args.data),sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        training_dates=dates[:-1],recheck_date=held,inner_forward_dates=inner_dates,configs=configs,
        selection_before_recheck=True,recheck_is_new_blind_test=False,physical_accuracy_validated=False,
        target='future output residual relative to causal EMA; supervised dynamics, not claimed RL',
        group_unit='response UID and date, not individual images')
    protocol['nominal_kind']='steady_diameter_fopdt' if args.experiments_root else 'held_date_dynamic_log_length'
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    if nominal_evidence:
        (args.output/'nominal_folds.json').write_text(json.dumps(nominal_evidence,indent=2),encoding='utf-8')
    comparisons=[]
    for config in configs:
        folds=[]
        for date in inner_dates:
            training=[r for r in rows if r['date']<date];validation=[r for r in rows if r['date']==date]
            model=train(training,config)
            pred=[r['nominal_future']+r['baseline_ema']+float(model.predict_increment(r['x'])) for r in validation]
            folds.append(dict(date=date,score=score(validation,pred)))
        comparisons.append(dict(config=config,forward_mae=float(np.mean([r['score']['group_equal_mae'] for r in folds])),folds=folds))
    selected=min(comparisons,key=lambda c:c['forward_mae'])
    ema_forward=float(np.mean([score([r for r in rows if r['date']==date],
        [r['nominal_future']+r['baseline_ema'] for r in rows if r['date']==date])['group_equal_mae'] for date in inner_dates]))
    eligible=selected['forward_mae']<.99*ema_forward
    (args.output/'selection.json').write_text(json.dumps(dict(selected=selected,comparisons=comparisons,
        ema_forward_mae=ema_forward,beats_ema_by_one_percent=eligible),indent=2),encoding='utf-8')
    training=[r for r in rows if r['date']<held];test=[r for r in rows if r['date']==held]
    model=train(training,selected['config'])
    model.nominal_kind=protocol['nominal_kind']
    predictions={
        'nominal':[r['nominal_future'] for r in test],
        'last_measurement':[r['last_observation'] for r in test],
        'last_residual':[r['nominal_future']+r['baseline_last_residual'] for r in test],
        'ema_residual':[r['nominal_future']+r['baseline_ema'] for r in test],
        'trained_residual':[r['nominal_future']+r['baseline_ema']+float(model.predict_increment(r['x'])) for r in test]}
    results={name:score(test,pred) for name,pred in predictions.items()}
    (args.output/'held_date_model.json').write_text(json.dumps(model.to_dict(),indent=2),encoding='utf-8')
    final=train(rows,selected['config'])
    final.nominal_kind=protocol['nominal_kind']
    (args.output/'all_data_research_model.json').write_text(json.dumps(final.to_dict(),indent=2),encoding='utf-8')
    (args.output/'deployment_evidence.json').write_text(json.dumps(dict(
        model_schema='causal-output-residual-v1',model_role='bounded_research_increment',
        selected_by_earlier_dates=True,beats_ema_forward=eligible,not_new_external_blind_test=True,
        cross_session_transfer_validated=False,control_authorized=False),indent=2),encoding='utf-8')
    (args.output/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps({name:{k:v for k,v in value.items() if k!='groups'} for name,value in results.items()},indent=2))


if __name__=='__main__':main()
