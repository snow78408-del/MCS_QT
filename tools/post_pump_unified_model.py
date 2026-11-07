"""Offline registered-image replay and date-isolated ratio/total model development."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.capsule_profile import calibrated_phase_intervals
from backend.vision.rectified_roi import rectify_channel_frame
from tools.evaluate_response_transfer import read, write, build_pairs
from tools.historical_adaptive_prediction import predict


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flow_basis(q: list | np.ndarray, quadratic: bool = False) -> np.ndarray:
    q = np.asarray(q, float)
    if q.shape != (2,) or not np.isfinite(q).all() or np.any(q <= 0):
        raise ValueError('Two finite positive flows required')
    r, s = np.log([q[0]/q[1]/3, q.sum()/90])
    return np.array([r, s, r*r, r*s, s*s] if quadratic else [r, s])


def fit(rows: list[dict], quadratic: bool = False, dynamic: bool = False) -> dict:
    if not rows:
        raise ValueError('No training pairs')
    counts = Counter(p['date'] for p in rows)
    best = None
    for tau in ((10., 30., 90., 240.) if dynamic else (1.,)):
        for delay in ((0., 15., 30.) if dynamic else (0.,)):
            xs, ys, ws = [], [], []
            for p in rows:
                delta = flow_basis(p['q1'], quadratic)-flow_basis(p['q0'], quadratic)
                if dynamic:
                    valid = np.isfinite(p['post'])
                    times = np.arange(5., 300., 10.)
                    k = 1-np.exp(-np.maximum(times-delay, 0)/tau)
                    xs.extend(k[valid, None]*delta)
                    ys.extend(np.log(p['post'][valid]/p['base']))
                    ws.extend([1/(counts[p['date']]*valid.sum())]*valid.sum())
                else:
                    xs.append(delta)
                    ys.append(np.log(p['after']/p['before']))
                    ws.append(1/counts[p['date']])
            x, y, w = np.array(xs), np.array(ys), np.array(ws)
            c = np.linalg.solve(x.T@(w[:, None]*x)+.001*np.eye(x.shape[1]), x.T@(w*y))
            loss = float(np.average((x@c-y)**2, weights=w))
            if best is None or loss < best['training_loss']:
                best = dict(coefficients=c.tolist(), quadratic=quadratic, tau_s=tau, delay_s=delay,
                            training_loss=loss, training_ids=[p['uid'] for p in rows],
                            rank=int(np.linalg.matrix_rank(x)), control_authorized=False,
                            output_unit='candidate_axial_strip_px', measurement_accepted=False)
    points = np.array([q for p in rows for q in (p['q0'],p['q1'])])
    best.update(flow_min=points.min(axis=0).tolist(),flow_max=points.max(axis=0).tolist(),
                input_changes=[(np.array(p['q1'])-p['q0']).tolist() for p in rows])
    return best


def plan(model: dict, p: dict) -> np.ndarray:
    delta = flow_basis(p['q1'], model['quadratic'])-flow_basis(p['q0'], model['quadratic'])
    k = 1-np.exp(-np.maximum(np.arange(5., 300., 10.)-model['delay_s'], 0)/model['tau_s'])
    return p['base']*np.exp(k*(delta@model['coefficients']))


def make_bins(rows: list[dict], scale: str) -> list[dict]:
    bins = []
    for i in range(30):
        chunk = [r for r in rows if int(r['t'])//10 == i]
        vals = [r['values'][scale] for r in chunk if r['values'][scale] is not None]
        bins.append(dict(value=float(np.median(vals)) if len(vals) >= 8 else None,
                         raw=len(chunk), candidates=len(vals)))
    return bins


def forecast_package(package: dict, *, q_before: list, q_after: list, baseline_px: float,
                     completed_bins: list, horizon_s: int) -> dict:
    """Offline prediction API; measurement values remain pixels, never pump commands."""
    if package.get('schema') != 'post-pump-unified-offline-v1':
        raise ValueError('Unsupported package')
    flow_basis(q_before)
    flow_basis(q_after)
    if not np.isfinite(baseline_px) or baseline_px <= 0:
        raise ValueError('Positive measured baseline required')
    if horizon_s not in (10,30,60):
        raise ValueError('Supported horizons: 10,30,60 seconds')
    name = package['policy'][str(horizon_s)]
    model = package['dynamic']['curved_ratio_total' if name.startswith('curved') else 'ratio_total']
    span = np.array(model['input_changes']).T
    delta = np.subtract(q_after,q_before)
    supported = np.linalg.norm(delta-span@np.linalg.lstsq(span,delta,rcond=None)[0]) < 1e-7
    points = np.array([q_before,q_after])
    outside = bool(np.any(points<model['flow_min']) or np.any(points>model['flow_max']))
    p = dict(q0=q_before,q1=q_after,base=baseline_px)
    planned = np.full(30,baseline_px) if name in ('last','smooth') else plan(model,p)
    method = 'last' if name=='last' else 'flow' if name.endswith('_open') else 'offset'
    value = predict(planned,baseline_px,completed_bins,horizon_s,method)
    return dict(predicted_length_px=value if supported and not outside else None,
                method=name,input_direction_supported=bool(supported),outside_flow_bounds=outside,
                flow_box_is_not_joint_coverage=True,requires_same_measurement_definition=True,
                physical_diameter_um=None,control_authorized=False,
                target_interval_s=[(len(completed_bins)+horizon_s//10-1)*10,
                                   (len(completed_bins)+horizon_s//10)*10])


def sources(root: Path) -> tuple[list[dict], list[Path]]:
    manifest = root/'cross_domain_project_20261024/source_manifest.json'
    stages = read(manifest)['stages']
    curated = root/'cross_domain_project_20261024/offline_completion_20261024/cross_date_1hz_curated.json'
    registered = read(curated)['stages']
    if len(registered) != len(stages):
        raise ValueError('Registered stage count mismatch')
    files = [manifest, curated]
    for s, record in zip(stages, registered):
        if any(s[k] != record[k] for k in ('date','block','q1','q2')):
            raise ValueError('Registered stage order mismatch')
        s['uid'] = record['uid']
        s['exclusion'] = record.get('exclusion') or s.get('exclusion')
        s['frames'] = [dict(t=f['t'], image=f['image'], geometry_ok=f.get('geometry_ok', False)) for f in s['frames']]
    old = root/'next_day_design_20261026'
    table = old/'offline_reuse_20261026/today_block_statistics.json'
    replay = old/'offline_reuse_20261026/replay_5hz.ndjson'
    files.extend([table, replay])
    records = [json.loads(line) for line in replay.read_text(encoding='utf-8').splitlines()]
    for b in read(table):
        directory = old/'captures'/b['session']
        ss, geo = directory/'session_summary.json', directory/'registered_geometry.json'
        files.extend([ss, geo])
        for i, segment in enumerate(read(ss)['segments'], 1):
            frames = [dict(t=v['elapsed_s'], image=v['source_image'], expected_sha256=v['image_sha256'], geometry_ok=True)
                      for v in records if v['block']==b['block'] and v['stage']==i and v['slot']%5==0]
            stages.append(dict(uid=f"20261026_{b['block']}_{i}", date='20261026', block=b['block'],
                               q1=segment['q1_ul_min'], q2=segment['q2_ul_min'], exclusion=None,
                               walls=read(geo)['walls'], frames=frames))
    current = root/'experiment_20261030_preparation'
    sessions = {'C0':'C0_restart02', 'X20_up':'X20_up_retry01', 'X25_down':'X25_down_01',
                'X25_up':'X25_up_01', 'X20_down':'X20_down_01', 'C1':'C1_01',
                'V_up_04':'V_up_04', 'V_down_01':'V_down_01'}
    for name in ('six_round_freeze_initial_review_v1', 'validation_scores_v3'):
        rp = current/name/'replay_5hz.ndjson'
        files.append(rp)
        records = [json.loads(line) for line in rp.read_text(encoding='utf-8').splitlines()]
        blocks = list(dict.fromkeys(v.get('block', v.get('session')) for v in records))
        for block in blocks:
            directory = current/sessions[block]
            ss, geo = directory/'session_summary.json', directory/'registered_geometry.json'
            files.extend([ss, geo])
            for i, segment in enumerate(read(ss)['segments'], 1):
                frames = [dict(t=v['elapsed_s'], image=str(directory/v['image']), expected_sha256=v['image_sha256'], geometry_ok=True)
                          for v in records if v.get('block', v.get('session'))==block and v['stage']==i and v['slot']%5==0 and v['raw_available']]
                stages.append(dict(uid=f'20261030_{block}_{i}', date='20261030', block=block,
                                   q1=segment['q1_ul_min'], q2=segment['q2_ul_min'], exclusion=None,
                                   walls=read(geo)['walls'], frames=frames))
    if len({s['uid'] for s in stages}) != len(stages):
        raise ValueError('Duplicate stages')
    return stages, files


def replay(root: Path, output: Path, resume: bool = False) -> None:
    stages, files = sources(root)
    cv2.setNumThreads(1)
    protocol = dict(stage_count=len(stages), sources={str(p):sha(p) for p in files},
          primary_scale=2, sensitivity_scale=1, sampling='first available registered frame per elapsed second, 0..299',
          bins='10 s, at least 8 of 10 frames measured; middle 60..180 s at least 10 of 12 bins',
          source_code={str(p):sha(p) for p in [Path(__file__), Path('backend/vision/capsule_profile.py'), Path('backend/vision/rectified_roi.py')]},
          hardware_connected=False, physical_diameter_accepted=False)
    measured, cached = [], {}
    if resume:
        previous = read(output/'protocol.json')
        if previous['sources'] != protocol['sources']:
            raise ValueError('Sources changed; resume refused')
        measured = read(output/'dataset.json')['stages']
        with (output/'frames.ndjson').open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                cached[(row['uid'],row['t'])] = row
        write(output/'resume_protocol.json',protocol)
    else:
        output.mkdir(exist_ok=False)
        write(output/'protocol.json',protocol)
    with (output/'frames.ndjson').open('a' if resume else 'x', encoding='utf-8') as stream:
        for s in stages:
            if any(m['uid']==s['uid'] for m in measured):
                continue
            chosen = {}
            for frame in sorted(s['frames'], key=lambda f:f['t']):
                if 0 <= frame['t'] < 300:
                    chosen.setdefault(int(frame['t']), frame)
            rows = []
            for frame in chosen.values():
                if (s['uid'],frame['t']) in cached:
                    rows.append(cached[(s['uid'],frame['t'])])
                    continue
                path = Path(frame['image'])
                digest = sha(path)
                if frame.get('expected_sha256', digest) != digest:
                    raise ValueError(f'Image hash mismatch: {path}')
                im = np.load(path,allow_pickle=False) if path.suffix.lower()=='.npy' else cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if im is None:
                    raise ValueError(f'Cannot decode {path}')
                strip = rectify_channel_frame(im, s['walls'])
                row = dict(uid=s['uid'], t=frame['t'], image=str(path), sha256=digest,
                           geometry_ok=frame['geometry_ok'], values={}, intervals={}, states={})
                for scale in ('1','2'):
                    diag = {}
                    intervals = calibrated_phase_intervals(strip, strip.shape[0]-1, intensity_scale=float(scale), diagnostics=diag)
                    lengths = [b-a for a,b in intervals]
                    row['values'][scale] = float(np.median(lengths)) if lengths and frame['geometry_ok'] else None
                    row['intervals'][scale] = intervals
                    row['states'][scale] = diag['status']
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False)+'\n')
            meta = {k:v for k,v in s.items() if k not in ('frames','bins')}
            meta['bins'] = {'main':make_bins(rows,'2'), 'scale1':make_bins(rows,'1')}
            meta['sample_count'] = len(rows)
            meta['physical_diameter_available'] = False
            measured.append(meta)
            write(output/'dataset.json', dict(stages=measured))
            stream.flush()
            print(s['uid'],len(rows),sum(b['value'] is not None for b in meta['bins']['main']),flush=True)


def steady_rows(stages: list[dict], variant: str) -> tuple[list[dict], list[dict]]:
    groups = {}
    for s in stages:
        groups.setdefault(s['date']+'/'+str(s['block']),[]).append(s)
    rows, excluded = [], []
    for group, members in groups.items():
        for a,b in zip(members,members[1:]):
            uid = a['uid']+'->'+b['uid']
            reason = a.get('exclusion') or b.get('exclusion')
            vals = [[v['value'] for v in s['bins'][variant][6:18] if v['value'] is not None] for s in (a,b)]
            if not reason and min(map(len,vals)) < 10:
                reason = 'middle coverage below 10/12'
            if reason:
                excluded.append(dict(uid=uid, reason=reason))
            else:
                rows.append(dict(uid=uid,date=a['date'],group=group,q0=np.array([a['q1'],a['q2']]),
                                 q1=np.array([b['q1'],b['q2']]),before=float(np.median(vals[0])),after=float(np.median(vals[1]))))
    return rows, excluded


def apply_profile(stages: list[dict], profile: str) -> list[dict]:
    """Domain rule comes from previously recorded profiles, never prediction errors."""
    if profile not in ('fixed1','registered'):
        raise ValueError('Unknown profile')
    result=deepcopy(stages)
    for s in result:
        use_one=profile=='fixed1' or s['date']<'20261026'
        s['measurement_intensity_scale']=1 if use_one else 2
        if use_one:
            s['bins']['main']=deepcopy(s['bins']['scale1'])
    return result


def evaluate(output: Path) -> None:
    stages = read(output/'dataset.json')['stages']
    steady, se = steady_rows(stages,'main')
    dynamic, de = build_pairs(stages,'main')
    write(output/'exclusions.json',dict(steady=se,dynamic=de))
    folds = []
    for p in steady:
        train = [v for v in steady if v['group'] != p['group']]
        for name, quad in [('ratio_total',False),('curved_ratio_total',True)]:
            model = fit(train,quad)
            x = flow_basis(p['q1'],quad)-flow_basis(p['q0'],quad)
            value = float(p['before']*np.exp(x@model['coefficients']))
            folds.append(dict(uid=p['uid'],group=p['group'],date=p['date'],method=name,
                              error_px=value-p['after'],relative_error=(value-p['after'])/p['before'],training_ids=model['training_ids']))
        folds.append(dict(uid=p['uid'],group=p['group'],date=p['date'],method='constant',
                          error_px=p['before']-p['after'],relative_error=(p['before']-p['after'])/p['before'],training_ids=[]))
    forecasts = []
    for date in sorted({p['date'] for p in dynamic}):
        train = [p for p in dynamic if p['date'] < date]
        if not train:
            continue
        models = {name:fit(train,quad,True) for name,quad in [('ratio_total',False),('curved_ratio_total',True)]}
        for p in (p for p in dynamic if p['date']==date):
            plans = {name:plan(m,p) for name,m in models.items()}
            for h in (10,30,60):
                for origin in range(6,25):
                    target = origin+h//10-1
                    if target>=30 or not np.isfinite(p['post'][target]):
                        continue
                    history = [float(v) if np.isfinite(v) else None for v in p['post'][:origin]]
                    methods = {'last':(np.full(30,p['base']),'last'), 'smooth':(np.full(30,p['base']),'offset')}
                    for name,values in plans.items():
                        methods[name+'_open']=(values,'flow')
                        methods[name+'_offset']=(values,'offset')
                    for name,(values,method) in methods.items():
                        y = predict(values,p['base'],history,h,method)
                        forecasts.append(dict(uid=p['uid'],group=p['group'],date=date,horizon=h,origin_s=origin*10,
                                              method=name,error_px=y-float(p['post'][target]),
                                              relative_error=(y-float(p['post'][target]))/p['base'],
                                              training_dates=sorted({v['date'] for v in train})))
    def score(rows: list[dict]) -> dict:
        groups = sorted({r['group'] for r in rows})
        return dict(groups=len(groups),targets=len(rows),rmse_px=float(np.sqrt(np.mean([
                    np.mean([r['error_px']**2 for r in rows if r['group']==g]) for g in groups]))),
                    relative_rmse_percent=float(100*np.sqrt(np.mean([
                    np.mean([r['relative_error']**2 for r in rows if r['group']==g]) for g in groups]))))
    steady_scores = {n:score([r for r in folds if r['method']==n]) for n in sorted({r['method'] for r in folds})}
    dynamic_scores = {str(h):{n:score([r for r in forecasts if r['method']==n and r['horizon']==h])
                      for n in sorted({r['method'] for r in forecasts})} for h in (10,30,60)}
    policy = {str(h):min(dynamic_scores[str(h)],key=lambda n:dynamic_scores[str(h)][n]['relative_rmse_percent']) for h in (10,30,60)}
    selected = []
    for date in sorted({r['date'] for r in forecasts}):
        for h in (10,30,60):
            earlier = [r for r in forecasts if r['date']<date and r['horizon']==h]
            methods = sorted({r['method'] for r in earlier})
            choice = min(methods,key=lambda n:score([r for r in earlier if r['method']==n])['relative_rmse_percent']) if earlier else 'last'
            selected.extend([dict(r,selected_method=choice,method='past_only_selected') for r in forecasts
                             if r['date']==date and r['horizon']==h and r['method']==choice])
    for h in (10,30,60):
        dynamic_scores[str(h)]['past_only_selected'] = score([r for r in selected if r['horizon']==h])
    forecasts.extend(selected)
    final = dict(schema='post-pump-unified-offline-v1',policy=policy,
                 steady={n:fit(steady,q) for n,q in [('ratio_total',False),('curved_ratio_total',True)]},
                 dynamic={n:fit(dynamic,q,True) for n,q in [('ratio_total',False),('curved_ratio_total',True)]},
                 unit='candidate_axial_strip_px',control_authorized=False,validated_for_mpc=False,
                 physical_diameter_available=False,
                 note='Retrospective development; forward-date folds use earlier dates only. No observed closed-loop control benefit.')
    sensitivity, sensitivity_excluded = steady_rows(stages,'scale1')
    final['scale1_sensitivity'] = fit(sensitivity)
    write(output/'package.json',final)
    write(output/'steady_folds.json',folds)
    write(output/'forecasts.json',forecasts)
    write(output/'scores.json',dict(steady_pairs=len(steady),dynamic_pairs=len(dynamic),steady=steady_scores,
                                  forward_dynamic=dynamic_scores,scale1_pairs=len(sensitivity),scale1_excluded=sensitivity_excluded))
    print(json.dumps(read(output/'scores.json'),ensure_ascii=False),flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--evaluate-only',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--derive-from',type=Path)
    parser.add_argument('--profile',choices=('fixed1','registered'),default='registered')
    args = parser.parse_args()
    if args.derive_from:
        source=args.derive_from/'dataset.json'
        args.output.mkdir(exist_ok=False)
        write(args.output/'dataset.json',dict(stages=apply_profile(read(source)['stages'],args.profile)))
        write(args.output/'profile_provenance.json',dict(source=str(source),sha256=sha(source),profile=args.profile,
              rule='registered: before 20261026 scale1; 20261026 onward scale2, from previous measurement profiles',
              selection='measurement-domain sensitivity analysis; no per-stage error tuning'))
    elif not args.evaluate_only:
        replay(args.root,args.output,args.resume)
    evaluate(args.output)


if __name__ == '__main__':
    main()
