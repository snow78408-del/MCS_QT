"""Summarize archived real stop/restart responses without opening any device."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def extract(session: Path) -> dict:
    solves_path=session/'mpc_solves.json'
    measurements=session/'online/online_measurements.ndjson'
    solves=json.loads(solves_path.read_text(encoding='utf-8'))['solves']
    committed=[s for s in solves if s.get('transaction_committed')]
    events=[]
    for s in committed:
        window=s.get('source_window')
        if window is None:continue
        values=[p['mean_um'] for p in window['periods']]
        events.append(dict(completed=s['transaction_completed_monotonic'],
            duration_s=s['transaction_completed_monotonic']-s['transaction_started_monotonic'],
            baseline_um=float(np.mean(values)),verified_flows=s['verified_flows_ul_min']))
    bins=defaultdict(list);counts=defaultdict(int);seen=set()
    with measurements.open(encoding='utf-8') as handle:
        for line in handle:
            row=json.loads(line)
            identity=(row['hardware_frame_id'],row['capture_monotonic'])
            if identity in seen:continue
            seen.add(identity)
            for index,event in enumerate(events):
                elapsed=row['capture_monotonic']-event['completed']
                if not -60.<=elapsed<180.:continue
                bucket=int(math.floor(elapsed/10.))
                counts[(index,bucket)]+=1
                values=row.get('conditional_diameters_um',[])
                if row.get('valid') and row.get('geometry_valid') and values:
                    bins[(index,bucket)].append(float(np.mean(values)))
    for index,event in enumerate(events):
        curve=[]
        for bucket in range(-6,18):
            values=bins[(index,bucket)];total=counts[(index,bucket)]
            curve.append(dict(start_s=10*bucket,end_s=10*(bucket+1),frames=total,valid_frames=len(values),
                valid_fraction=len(values)/total if total else None,
                frame_equal_mean_um=float(np.mean(values)) if values else None))
        event['curve']=curve
        early=[b['frame_equal_mean_um'] for b in curve if 0<=b['start_s']<60 and b['valid_frames']>=30]
        tail=[b['frame_equal_mean_um'] for b in curve if 90<=b['start_s']<150 and b['valid_frames']>=30]
        event['early_peak_minus_baseline_um']=max(early)-event['baseline_um'] if early else None
        event['late_mean_minus_baseline_um']=float(np.mean(tail))-event['baseline_um'] if tail else None
    return dict(session=session.name,events=events,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (solves_path,measurements)},
        repeated_frames_are_not_independent_droplets=True,physical_restart_model_identified=False)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session',type=Path,action='append',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=dict(offline_only=True,hardware_accessed=False,sessions=[extract(s) for s in args.session])
    with args.output.open('x',encoding='utf-8') as handle:json.dump(result,handle,indent=2)
    for row in result['sessions']:
        print(json.dumps(dict(session=row['session'],events=[{k:v for k,v in e.items() if k!='curve'} for e in row['events']]),indent=2))


if __name__=='__main__':main()
