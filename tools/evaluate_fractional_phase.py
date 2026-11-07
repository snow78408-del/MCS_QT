"""Compare explicit fractional-band candidate on a fixed offline review suite."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.capsule_profile import calibrated_phase_intervals
from tools.experimental_fractional_phase import calibrated_phase_intervals as fractional_phase_intervals
from backend.vision.rectified_roi import rectify_channel_frame
from tools.fixed_measurement_review import geometry_variants,endpoint_changes,load_case
from tools.analyze_q2_v2 import read_json,write_json,sha256


def sensitive(changes: dict) -> bool:
    return bool(changes['unmatched_reference'] or changes['unmatched_candidate'] or
                any(max(abs(m['left_shift']),abs(m['right_shift']))>2 for m in changes['matched']))


def evaluate(suite_path: Path,output: Path) -> None:
    if output.exists(): raise ValueError('Refusing overwrite')
    suite=read_json(suite_path);output.mkdir(parents=True);cv2.setNumThreads(1)
    results=[]
    for case in suite['cases']:
        image=load_case(case)
        if not case['geometry_usable']:
            results.append(dict(id=case['id'],status='geometry_unconfirmed'));continue
        methods={};started=time.perf_counter()
        for method,enabled in [('registered_integer',False),('candidate_fractional',True)]:
            variants={}
            for name,walls in geometry_variants(case['walls'],image.shape[0]).items():
                if any(not 0<=w[k]<=1 for w in walls for k in ('x1','y1','x2','y2')):
                    variants[name]=[];continue
                strip=rectify_channel_frame(image,walls)
                if strip is None: variants[name]=[];continue
                if enabled:
                    variants[name]=fractional_phase_intervals(strip,strip.shape[0]-1,intensity_scale=case['intensity_scale'],fractional_bands=True)
                else:
                    variants[name]=calibrated_phase_intervals(strip,strip.shape[0]-1,intensity_scale=case['intensity_scale'])
            changes={name:endpoint_changes(variants['main'],v) for name,v in variants.items() if name!='main'}
            methods[method]=dict(variants=variants,geometry_changes=changes,
                                  geometry_sensitive=any(sensitive(v) for v in changes.values()))
        results.append(dict(id=case['id'],status='measured',domain=case['domain'],block=case['block'],
                            methods=methods,method_changes=endpoint_changes(methods['registered_integer']['variants']['main'],methods['candidate_fractional']['variants']['main']),
                            elapsed_ms=(time.perf_counter()-started)*1000))
    rows=[r for r in results if r['status']=='measured']
    summaries={}
    for method in ('registered_integer','candidate_fractional'):
        summaries[method]=dict(frames=len(rows),sensitive_frames=sum(r['methods'][method]['geometry_sensitive'] for r in rows),
                              main_candidates=sum(len(r['methods'][method]['variants']['main']) for r in rows),
                              empty_frames=sum(not r['methods'][method]['variants']['main'] for r in rows))
    comparisons=dict(fewer_sensitive=sum(r['methods']['registered_integer']['geometry_sensitive'] and not r['methods']['candidate_fractional']['geometry_sensitive'] for r in rows),
                     more_sensitive=sum(not r['methods']['registered_integer']['geometry_sensitive'] and r['methods']['candidate_fractional']['geometry_sensitive'] for r in rows),
                     unmatched_original_candidates=sum(len(r['method_changes']['unmatched_reference']) for r in rows),
                     unmatched_new_candidates=sum(len(r['method_changes']['unmatched_candidate']) for r in rows))
    write_json(output/'results.json',dict(suite_sha256=sha256(suite_path),source_sha256=sha256(Path(__file__).resolve().parents[1]/'backend/vision/capsule_profile.py'),
               candidate_source_sha256=sha256(Path(__file__).with_name('experimental_fractional_phase.py')),
               summaries=summaries,comparisons=comparisons,cases=results,measurement_accepted=False,
               production_default_changed=False,hardware_connected=False,
               interpretation='Sensitivity comparison only; candidate losses and additions retained. No independent endpoint accuracy claim.'))
    print(summaries,comparisons,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();evaluate(args.suite,args.output)
