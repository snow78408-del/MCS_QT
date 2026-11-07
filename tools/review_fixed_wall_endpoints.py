"""Fixed-wall endpoint support diagnostic; no geometry changes or model fitting."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.capsule_profile import calibrated_phase_intervals
from backend.vision.rectified_roi import rectify_channel_frame
from tools.fixed_measurement_review import endpoint_changes,load_case
from tools.analyze_q2_v2 import read_json,write_json,sha256


def inspect_strip(strip: np.ndarray, scale: float) -> dict:
    """Keep carrier/completeness support fixed; vary only bounded tail tightening."""
    variants={}
    for value in (.02,.03,.04):
        variants[str(value)]=calibrated_phase_intervals(strip,strip.shape[0]-1,
            intensity_scale=scale,support_fraction=.02,endpoint_support_fraction=value)
    main=variants['0.03']
    comparisons={key:endpoint_changes(main,pairs) for key,pairs in variants.items() if key!='0.03'}
    changes=[max(abs(m['left_shift']),abs(m['right_shift'])) for d in comparisons.values() for m in d['matched']]
    return dict(intervals=main,variants=variants,comparisons=comparisons,
                max_matched_shift_px=max(changes,default=None),
                unmatched=sum(len(d['unmatched_reference'])+len(d['unmatched_candidate']) for d in comparisons.values()),
                measurement_accepted=False)


def run(suite_path: Path,baseline_path: Path,output: Path) -> None:
    if output.exists(): raise ValueError('Refusing overwrite')
    suite=read_json(suite_path);baseline=read_json(baseline_path)
    if baseline['suite_sha256']!=sha256(suite_path): raise ValueError('Suite mismatch')
    old={r['id']:r for r in baseline['cases']}
    if len(old)!=len(baseline['cases']) or set(old)!={c['id'] for c in suite['cases']}:
        raise ValueError('Case identity mismatch')
    output.mkdir(parents=True);cv2.setNumThreads(1)
    results=[]
    for case in suite['cases']:
        image=load_case(case)
        if not case['geometry_usable']:
            results.append(dict(id=case['id'],status='geometry_unconfirmed'));continue
        strip=rectify_channel_frame(image,case['walls'])
        if strip is None: raise ValueError('Invalid registered walls')
        result=inspect_strip(strip,case['intensity_scale'])
        if [list(v) for v in result['intervals']]!=old[case['id']]['intervals']:
            raise ValueError('Registered main result differs from baseline')
        results.append(dict(id=case['id'],status='inspected',domain=case['domain'],block=case['block'],**result))
    summaries={}
    for domain in ('today','history'):
        rows=[r for r in results if r.get('domain')==domain]
        summaries[domain]=dict(frames=len(rows),main_candidates=sum(len(r['intervals']) for r in rows),
            frames_no_candidates=sum(not r['intervals'] for r in rows),
            frames_with_unmatched=sum(r['unmatched']>0 for r in rows),
            frames_shift_over_2px=sum(r['max_matched_shift_px'] is not None and r['max_matched_shift_px']>2 for r in rows),
            largest_matched_shift_px=max((r['max_matched_shift_px'] for r in rows if r['max_matched_shift_px'] is not None),default=None))
    write_json(output/'results.json',dict(suite_sha256=sha256(suite_path),runner_sha256=sha256(Path(__file__)),
        profile_sha256=sha256(Path(__file__).resolve().parents[1]/'backend/vision/capsule_profile.py'),
        walls_unchanged=True,carrier_support_unchanged=.02,registered_endpoint_support=.03,
        diagnostic_endpoint_support=[.02,.04],summaries=summaries,cases=results,
        physical_stability_inferred=False,measurement_accepted=False,production_parameters_changed=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected={'today_SB1_2_525','today_F_val_2_525','today_R_val_2_525','today_R_val_2_825','today_R_val_2_875','today_R_val_2_925'}
    fig,axes=plt.subplots(6,1,figsize=(15,10),layout='constrained')
    for ax,case in zip(axes,[c for c in suite['cases'] if c['id'] in selected]):
        strip=rectify_channel_frame(load_case(case),case['walls']);r=next(r for r in results if r['id']==case['id'])
        lo,hi=np.percentile(strip,[2,98]);ax.imshow(strip,cmap='gray',vmin=lo,vmax=hi,aspect='auto',extent=(0,strip.shape[1],0,strip.shape[0]))
        for key,color in [('0.02','#00bfff'),('0.03','#ffdd00'),('0.04','#ff55ff')]:
            for a,b in r['variants'][key]:
                for x in (a,b): ax.axvline(x,color=color,lw=.8,alpha=.8)
        ax.set_title(case['id'],loc='left',fontsize=10);ax.set_ylabel('strip y');ax.set_xlabel('strip x (px)')
    fig.suptitle('Fixed registered walls | endpoint support: .02 cyan, .03 yellow (registered), .04 magenta\nDisplay contrast only. This is algorithm sensitivity, not physical stability or accuracy.')
    fig.savefig(output/'fixed_wall_review.png',dpi=140);plt.close(fig)
    print(summaries,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.suite,a.baseline,a.output)
