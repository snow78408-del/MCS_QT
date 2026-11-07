"""Evidence figures, constant-flow replay and offline MPC sensitivity report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.capsule_profile import calibrated_phase_intervals
from backend.vision.rectified_roi import rectify_channel_frame
from tools.post_pump_unified_model import sha, fit, steady_rows, forecast_package
from tools.evaluate_response_transfer import read, write
from tools.historical_adaptive_prediction import predict
from tools.replacement_pump_model_audit import simulate


def constants(root: Path, output: Path) -> None:
    cv2.setNumThreads(1)
    directory=root/'experiment_20261016'
    datasets=[]
    for name,relative in [('H720','replacement_H720_20261016_run01/analysis/monitor.json'),
                          ('short120','replacement_short120_20261016_run01/recognition/results.json')]:
        source=directory/relative
        data=read(source)
        frames=data['rows'] if name=='H720' else data['traces']['0']
        walls=data['wall_lines'] if name=='H720' else data['walls']
        rows=[]
        for frame in frames:
            path=source.parent.parent/frame['image']
            image=np.load(path,allow_pickle=False) if path.suffix=='.npy' else cv2.imread(str(path),0)
            if image is None: raise ValueError(f'Cannot decode {path}')
            strip=rectify_channel_frame(image,walls)
            intervals=calibrated_phase_intervals(strip,strip.shape[0]-1,intensity_scale=2)
            rows.append(dict(t=frame['t'],image=str(path),sha256=sha(path),intervals=intervals,
                             value=float(np.median([b-a for a,b in intervals])) if intervals else None))
        duration=720 if name=='H720' else 120
        bins=[]
        for start in range(0,duration,10):
            vals=[r['value'] for r in rows if start<=r['t']<start+10 and r['value'] is not None]
            bins.append(float(np.median(vals)) if len(vals)>=8 else None)
        scores=[]
        for horizon in (10,30,60):
            for method in ('last','offset','drift'):
                errors=[]
                for origin in range(6,len(bins)-horizon//10+1):
                    begin=max(6,origin-20)
                    previous=[v for v in bins[begin-6:begin] if v is not None]
                    target=bins[origin+horizon//10-1]
                    if len(previous)<4 or target is None: continue
                    baseline=float(np.median(previous))
                    estimate=predict(np.full(30,baseline),baseline,bins[begin:origin],horizon,method)
                    errors.append(estimate-target)
                scores.append(dict(horizon=horizon,method=method,n=len(errors),
                                   rmse_px=float(np.sqrt(np.mean(np.square(errors)))) if errors else None))
        datasets.append(dict(name=name,source=str(source),source_sha256=sha(source),rows=rows,bins=bins,scores=scores,
                             flow_gain_identification=False,measurement_accepted=False))
        print(name,len(rows),flush=True)
    write(output/'constant_flow_remeasured.json',datasets)


def report(root: Path, output: Path) -> None:
    dataset=read(output/'dataset.json')['stages']
    package=read(output/'package.json')
    scores=read(output/'scores.json')
    folds=read(output/'steady_folds.json')
    forecasts=read(output/'forecasts.json')
    for row in folds:
        # Group isolation is also checked against the reconstructed input table.
        inputs,_=steady_rows(dataset,'main')
        lookup={p['uid']:p['group'] for p in inputs}
        assert all(lookup[u]!=row['group'] for u in row['training_ids'])
    assert all(all(d<r['date'] for d in r['training_dates']) for r in forecasts)
    dates=sorted({s['date'] for s in dataset})
    local={}
    inputs,_=steady_rows(dataset,'main')
    for date in dates:
        rows=[p for p in inputs if p['date']==date]
        if rows:local[date]=fit(rows)
    write(output/'date_local_models.json',local)
    # Reuse the existing constrained offline MPC simulator; no online calibration export.
    m=package['dynamic']['ratio_total']
    a,b=m['coefficients']
    gain=-a+b*22.5/92.5
    scenarios=[simulate(gain,m['tau_s'],m['delay_s'],name) for name in
               ('nominal','half_gain','slow_plant','sign_reversal','measurement_outage','unflagged_bias','transaction_failure')]
    write(output/'mpc_simulation.json',dict(reference=[70,22.5],q2_log_gain=gain,scenarios=scenarios,
          note='Synthetic plant, local Q2-only MPC; not empirical closed-loop improvement. Pixel/log model, not diameter calibration.'))
    a14=[s for s in dataset if s['date']=='20261014']
    fig,axes=plt.subplots(7,1,figsize=(11,15),sharex=True)
    for ax,s in zip(axes,a14):
        for key,label in [('main','Fixed intensity 2'),('scale1','Sensitivity: intensity 1')]:
            ax.plot(np.arange(5,300,10),[np.nan if b['value'] is None else b['value'] for b in s['bins'][key]],'.-',label=label)
        ax.axvspan(60,180,color='gray',alpha=.1)
        ax.set_ylabel('Length (px)')
        ax.set_title(f"{s['uid']}  Q1/Q2={s['q1']}/{s['q2']} uL/min"+('  EXCLUDED' if s.get('exclusion') else ''),fontsize=10)
    axes[0].legend(fontsize=8);axes[-1].set_xlabel('Stage elapsed time (s)')
    fig.suptitle('Post-replacement five-flow scan: candidate lengths, NOT calibrated diameters')
    fig.tight_layout(rect=(0,0,1,.97));fig.savefig(output/'five_flow_remeasured.png',dpi=140);plt.close(fig)
    # Fixed times chosen before viewing results. Overlays are algorithm hypotheses, not labels.
    selected=[]
    frame_source=output/'frames.ndjson'
    if not frame_source.exists():
        provenance=read(output/'profile_provenance.json')
        source=Path(provenance['source'])
        if sha(source)!=provenance['sha256']:raise ValueError('Source dataset changed')
        frame_source=source.parent/'frames.ndjson'
    with frame_source.open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line)
            if row['uid'] in ('20261014_A6','20261014_A7') and int(row['t']) in (60,120,180,240,290): selected.append(row)
    walls={s['uid']:s['walls'] for s in a14}
    fig,axes=plt.subplots(len(selected),1,figsize=(13,2*len(selected)))
    for ax,row in zip(np.atleast_1d(axes),selected):
        path=Path(row['image']);im=cv2.imread(str(path),0)
        strip=rectify_channel_frame(im,walls[row['uid']])
        ax.imshow(strip,cmap='gray',vmin=0,vmax=255,aspect='auto')
        for scale,color,style in [('1','cyan','--'),('2','lime','-')]:
            for a,b in row['intervals'][scale]:
                ax.axvline(a,color=color,linewidth=.8,linestyle=style);ax.axvline(b,color=color,linewidth=.8,linestyle=style)
        ax.set_title(f"{row['uid']} t={row['t']:.1f}s | cyan: scale1 / green: scale2 | candidates, NOT truth",fontsize=9)
    fig.tight_layout();fig.savefig(output/'high_flow_endpoint_review.png',dpi=130);plt.close(fig)
    write(output/'high_flow_review_sources.json',selected)
    verification=dict(stages=len(dataset),dates=dates,frame_count=sum(s['sample_count'] for s in dataset),
                      steady_folds_group_isolated=True,forecast_training_dates_strictly_earlier=True,
                      scripts={str(Path(__file__)):sha(Path(__file__)),
                               'tools/post_pump_unified_model.py':sha(Path('tools/post_pump_unified_model.py'))},
                      hardware_connected=False,production_controller_changed=False)
    write(output/'verification.json',verification)
    print(json.dumps(verification),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--constants-only',action='store_true')
    args=parser.parse_args()
    if args.constants_only: constants(args.root,args.output)
    else: report(args.root,args.output)
