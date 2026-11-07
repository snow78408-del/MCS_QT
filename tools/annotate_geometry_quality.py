"""Attach per-candidate geometry sensitivity to a saved fixed review run."""
from __future__ import annotations

import argparse
from collections import Counter
import html
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.geometry_uncertainty import assess_geometry_variants
from backend.vision.rectified_roi import rectify_channel_frame
from tools.analyze_q2_v2 import read_json,write_json,sha256
from tools.fixed_measurement_review import load_case


def annotate(suite_path: Path, baseline_path: Path, output: Path) -> None:
    if output.exists(): raise ValueError('Refusing overwrite')
    suite=read_json(suite_path);baseline=read_json(baseline_path)
    if baseline['suite_sha256']!=sha256(suite_path): raise ValueError('Suite hash mismatch')
    lookup={c['id']:c for c in suite['cases']}
    ids=[r['id'] for r in baseline['cases']]
    if len(set(ids))!=len(ids) or set(ids)!=set(lookup): raise ValueError('Cases differ')
    output.mkdir(parents=True);(output/'images').mkdir()
    results=[];sections=[];counts=Counter()
    for number,row in enumerate(baseline['cases']):
        case=lookup[row['id']]
        if not case['geometry_usable']:
            results.append(dict(id=row['id'],state='geometry_unconfirmed',candidates=[]));continue
        quality=assess_geometry_variants({k:v['intervals'] for k,v in row['variants'].items()})
        assert [c['original_length'] for c in quality['candidates']]==[b-a for a,b in row['intervals']]
        results.append(dict(id=row['id'],domain=case['domain'],block=case['block'],**quality))
        counts.update(c['status'] for c in quality['candidates'])
        image=load_case(case);strip=rectify_channel_frame(image,case['walls'])
        if strip is None: raise ValueError('Saved valid geometry became unusable')
        low,high=np.percentile(strip,[2,98]);display=np.clip((strip.astype(float)-low)*255/max(high-low,1),0,255).astype(np.uint8)
        display=cv2.cvtColor(cv2.resize(display,None,fx=2,fy=3,interpolation=cv2.INTER_NEAREST),cv2.COLOR_GRAY2BGR)
        marked=display.copy();descriptions=[]
        for c in quality['candidates']:
            color={'consistent':(80,230,80),'sensitive':(0,190,255),'unresolved':(80,80,255)}[c['status']]
            for x in [c['left'],c['right']]: cv2.line(marked,(int(x*2),0),(int(x*2),marked.shape[0]-1),color,1)
            cv2.putText(marked,str(c['index']),(int(c['left']*2)+2,14),cv2.FONT_HERSHEY_SIMPLEX,.4,color,1)
            descriptions.append(f"#{c['index']}: {c['original_length']:g}px; {c['status']}; matched {c['matched_variants']}/7; endpoint spread {c['endpoint_spread_px']:g}px")
        filename=f'{number:03d}.png';cv2.imwrite(str(output/'images'/filename),np.vstack([display,marked]))
        sections.append(f'<article><h2>{html.escape(row["id"])}</h2><img src="images/{filename}" style="max-width:100%"><p>'+html.escape(' | '.join(descriptions))+'</p></article>')
    write_json(output/'results.json',dict(suite_sha256=sha256(suite_path),baseline_sha256=sha256(baseline_path),
               source_sha256=sha256(Path(__file__).resolve().parents[1]/'backend/vision/geometry_uncertainty.py'),
               counts=dict(counts),cases=results,original_lengths_preserved=True,hardware_connected=False,
               physical_accuracy_accepted=False))
    (output/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>Endpoint sensitivity review</title><h1>Hypothetical geometry perturbations: endpoint sensitivity</h1><p>This is NOT a measurement of actual wall-localization error. Original wall coordinates and lengths are retained. Green: algorithmically consistent; orange: endpoint sensitive; red: missing/ambiguous match. No colour confirms physical correctness. Top unmarked; bottom overlay. Display contrast only, x2/y3.</p>'+''.join(sections),encoding='utf-8')
    print(dict(counts),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path,required=True);parser.add_argument('--baseline',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();annotate(args.suite,args.baseline,args.output)
