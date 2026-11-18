"""Apply image-reviewed uncertain endpoint regions to an immutable archival replay."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.observed_range import SizeFrame, observed_envelope
from tools.remeasure_chip_corpus import read, sha, write


def scoped_candidates(row: dict, ranges: list[list[float]]) -> dict:
    row=dict(row)
    if row['status'] not in ('reviewed_optical_candidates','recognition_unresolved'):
        return row
    prediction=dict(row['prediction'])
    kept=[]
    ratios=[]
    rejected=[]
    for interval,ratio in zip(prediction['intervals'],row.get('length_ratios',[])):
        if any(a<=edge<=b for a,b in ranges for edge in interval):
            rejected.append(dict(interval=interval,length_ratio=ratio,reason='endpoint_inside_reviewed_uncertain_region'))
        else:
            kept.append(interval)
            ratios.append(ratio)
    prediction.update(intervals=kept,endpoint_scope_rejections=rejected,endpoint_uncertain_ranges=ranges,
        parent_intervals=row['prediction']['intervals'])
    row.update(prediction=prediction,length_ratios=ratios,
        mean_length_ratio=sum(ratios)/len(ratios) if ratios else None,
        status='reviewed_optical_candidates' if ratios else 'recognition_unresolved',
        endpoint_scope_changed=bool(rejected))
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--scope',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    parent=read(args.replay/'completion.json')
    scopes=read(args.scope)
    if not parent['all_profiled_phases_processed']:
        raise ValueError('Completed source replay required')
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=dict(parent=str(args.replay/'completion.json'),parent_sha256=sha(args.replay/'completion.json'),
        scope_source=str(args.scope),scope_sha256=sha(args.scope),tool_sha256=sha(Path(__file__)),
        operation='retain original inference trace, remove sizes with an endpoint inside explicitly reviewed uncertain regions')
    write(args.output/'protocol.json',protocol)
    results=[]
    for item in parent['days']:
        day=item['day']
        if day not in scopes:
            results.append(item)
            continue
        source=Path(item['frames_source'])
        if sha(source)!=item['frames_sha256']:
            raise ValueError('Parent optical trace changed')
        scope=scopes[day]
        if any(sha(Path(p))!=expected for p,expected in scope['reference_sha256'].items()):
            raise ValueError('Endpoint scope evidence changed')
        directory=args.output/day
        directory.mkdir()
        output=directory/'frames.ndjson.gz'
        counts=Counter()
        frames=[]
        with gzip.open(source,'rt',encoding='utf-8') as incoming,gzip.open(output,'xt',encoding='utf-8',compresslevel=1) as outgoing:
            for line in incoming:
                original=json.loads(line)
                row=scoped_candidates(original,scope['uncertain_ranges'])
                if row.get('source_sha256'):
                    if sha(Path(row['source']))!=row['source_sha256']:
                        raise ValueError('Original image changed before endpoint review')
                eligible=(row['status'] in ('reviewed_optical_candidates','recognition_unresolved')
                    and not row['source_disposition'] and not row.get('transaction_overlapping')
                    and not row.get('node_quality_excluded') and row.get('flow')
                    and row.get('session_offset_s') is not None and row['session_offset_s']>=0
                    and row.get('source_sha256') not in item.get('source_conflicts',[]))
                row['offline_node_candidate']=bool(eligible and row['status']=='reviewed_optical_candidates')
                if eligible:
                    frames.append(SizeFrame('candidate_daily_chip_'+day,row['session'],row['session_offset_s'],
                        tuple(row['flow']),row['source_sha256'],tuple(row['length_ratios']),
                        'complete-outer-endpoints/source-inner-wall-ratio-v2'))
                counts[row['status']]+=1
                counts['endpoint_scope_changed_frames']+=row.get('endpoint_scope_changed',False)
                counts['endpoint_scope_rejected_candidates']+=len(row.get('prediction',{}).get('endpoint_scope_rejections',[]))
                counts['model_admission_source_excluded']+=bool(row['source_disposition'])
                counts['offline_node_candidate_frames']+=row['offline_node_candidate']
                outgoing.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        write(directory/'envelope.json',dict(envelope=observed_envelope(frames) if frames else None,
            source_conflicts=item.get('source_conflicts',[]),full_frame_corpus_replayed=False,
            physical_size_validated=False,control_authorized=False,endpoint_scope=scope))
        result=dict(item,counts=dict(counts),frames_source=str(output),frames_sha256=sha(output),
            envelope_sha256=sha(directory/'envelope.json'),endpoint_scope=scope,
            source_parent_frames=str(source),source_parent_frames_sha256=item['frames_sha256'])
        write(directory/'completion.json',result)
        results.append(result)
    write(args.output/'completion.json',dict(parent,days=results,endpoint_scope_applied=True))
    print(json.dumps(dict(completed=True,scoped_days=sorted(scopes))))


if __name__=='__main__':
    main()
