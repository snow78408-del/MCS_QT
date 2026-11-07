"""Offline time-window and workpoint review for confined droplets; no device access."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def window_quality(values: list[float | None], *, period_s: float = 10.,
                   minimum_coverage: float = .8, maximum_cv_percent: float = 10.,
                   maximum_drift_percent_min: float = 2.) -> dict:
    """Temporal bin variation is not a per-droplet CV or independent sample error."""
    if not values or not np.isfinite(period_s) or period_s <= 0:
        raise ValueError('Positive period and nonempty time window required')
    if not 0 < minimum_coverage <= 1 or not np.isfinite([maximum_cv_percent,maximum_drift_percent_min]).all() or min(maximum_cv_percent,maximum_drift_percent_min)<0:
        raise ValueError('Invalid quality limits')
    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in values):
        raise ValueError('Values must be positive finite measurements or None')
    good=[(i,float(v)) for i,v in enumerate(values) if v is not None]
    coverage=len(good)/len(values)
    if len(good)<3:
        return dict(accepted=False,reason='insufficient observations',coverage=coverage,center=None)
    x,y=np.array(good).T
    center=float(np.median(y))
    cv=float(np.std(y,ddof=1)/np.mean(y)*100)
    slopes=[(y[j]-y[i])/((x[j]-x[i])*period_s)*60 for i in range(len(y)) for j in range(i+1,len(y))]
    drift=float(np.median(slopes)/center*100)
    reasons=[]
    if coverage<minimum_coverage: reasons.append('coverage')
    if cv>maximum_cv_percent: reasons.append('temporal variation')
    if abs(drift)>maximum_drift_percent_min: reasons.append('drift')
    return dict(accepted=not reasons,reason=', '.join(reasons),coverage=coverage,center=center,
                temporal_cv_percent=cv,drift_percent_min=drift,
                p10_p90=np.percentile(y,[10,90]).tolist(),
                note='Statistics of time-bin centers, not independent droplets or calibrated uncertainty')


def rank_measured_points(points: list[dict], *, target: float, domain: str,
                         unit: str, tolerance_fraction: float = .05) -> dict:
    """Rank existing measured points within one domain; no unmeasured-flow search."""
    if not np.isfinite(target) or target<=0 or not 0<=tolerance_fraction<1:
        raise ValueError('Positive target and valid tolerance required')
    eligible,rejected=[],[]
    for p in points:
        reason=None
        if p['domain']!=domain or p['unit']!=unit: reason='measurement domain or unit differs'
        elif p.get('boundary',False): reason='non-droplet boundary'
        elif not p['quality']['accepted']: reason='window quality: '+p['quality']['reason']
        q=np.asarray(p['flow'],float)
        if q.shape!=(2,) or not np.isfinite(q).all() or q[1]<=0 or q[0]<2*q[1]:
            reason='flow violates Q1>=2Q2'
        if reason:
            rejected.append(dict(id=p['id'],reason=reason));continue
        quality=p['quality'];error=abs(quality['center']-target)/target
        # Stationary objective: past travel distance is not a property of a point.
        loss=max(0.,error-tolerance_fraction)+.02*quality['temporal_cv_percent']/100+(1-quality['coverage'])
        eligible.append(dict(id=p['id'],flow=q.tolist(),center=quality['center'],relative_error=error,score=loss,
                             meets_target_band=bool(error<=tolerance_fraction)))
    eligible.sort(key=lambda p:(p['score'],p['relative_error'],p['id']))
    return dict(ranked=eligible,rejected=rejected,best_measured=eligible[0] if eligible else None,
                confirmed_target=False,control_authorized=False,
                note='Measured-point ranking only; no global optimum, no pump command, no independent confirmation')


def compare_forecasts(stages: list[dict]) -> list[dict]:
    """Common future targets; history ends before origin; no crossing flow stages."""
    errors=defaultdict(lambda:defaultdict(list))
    for s in stages:
        if s.get('exclusion'): continue
        vals=[b['value'] for b in s['bins']['main']]
        for horizon in (1,3,6):
            for origin in range(6,len(vals)-horizon+1):
                history=vals[origin-6:origin]
                good=[v for v in history if v is not None]
                recent=[v for v in history[-3:] if v is not None]
                actual=vals[origin+horizon-1]
                if len(good)<5 or len(recent)<2 or history[-1] is None or actual is None: continue
                predictions=dict(last=history[-1],mean_60s=np.mean(good),median_60s=np.median(good),median_30s=np.median(recent))
                for method,value in predictions.items():
                    errors[(horizon*10,method)][s['date']+'/'+str(s['block'])].append(float(value-actual))
    return [dict(horizon_s=h,method=m,groups=len(groups),targets=sum(map(len,groups.values())),
                 group_equal_rmse_px=float(np.sqrt(np.mean([np.mean(np.square(v)) for v in groups.values()]))))
            for (h,m),groups in sorted(errors.items())]


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    data=json.loads(args.dataset.read_text(encoding='utf-8'))
    stages=data['stages']
    windows=[]
    for s in stages:
        for name,a,b in [('middle',6,18),('tail',18,30)]:
            q=window_quality([v['value'] for v in s['bins']['main'][a:b]])
            windows.append(dict(id=s['uid'],window=name,flow=[s['q1'],s['q2']],date=s['date'],block=s['block'],
                                exclusion=s.get('exclusion'),quality=q))
    args.output.mkdir(exist_ok=False)
    result=dict(source=str(args.dataset),window_quality=windows,forecast_comparison=compare_forecasts(stages),
                quality_limits=dict(minimum_coverage=.8,temporal_cv_percent=10,drift_percent_min=2),
                limits='Development screening, thresholds not independently validated; not new measurement truth or online gate',
                hardware_connected=False,production_changed=False)
    (args.output/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(result['forecast_comparison']))


if __name__=='__main__':
    main()
