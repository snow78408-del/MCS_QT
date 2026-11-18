"""Merge completed optical studies and retain original phase admission rules."""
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--overlay',type=Path,action='append',required=True)
    parser.add_argument('--stages',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    baseline=read(args.base/'completion.json')
    if not baseline['all_profiled_phases_processed']:
        raise ValueError('Complete parent inventory required')
    original={r['day']:r for r in baseline['days']}
    chosen={}
    parents={}
    for directory in args.overlay:
        completed=read(directory/'completion.json')
        if not completed['all_profiled_phases_processed']:
            raise ValueError('Incomplete optical overlay')
        parents[str(directory/'completion.json')]=sha(directory/'completion.json')
        for item in completed['days']:
            if item['day'] not in original or item['phases']!=original[item['day']]['phases']:
                raise ValueError('Overlay phase coverage differs from inventory')
            chosen[item['day']]=item
    if set(chosen)!=set(original):
        raise ValueError('Every inventoried day needs an explicitly reviewed overlay')
    stages={s['uid']:s for s in read(args.stages)}
    args.output.mkdir(parents=True,exist_ok=False)
    write(args.output/'protocol.json',dict(stages_source=str(args.stages),stages_sha256=sha(args.stages),
        parent_completions=parents,base=str(args.base/'completion.json'),base_sha256=sha(args.base/'completion.json'),
        merger_code_sha256=sha(Path(__file__)),hardware_operations=0,
        overlay_order=[str(p) for p in args.overlay],all_original_frames_processed=False))
    output=[]
    checked={}
    for day,item in sorted(chosen.items()):
        source=Path(item['frames_source'])
        if sha(source)!=item['frames_sha256']:
            raise ValueError('Optical frame artifact changed')
        directory=args.output/day
        directory.mkdir()
        target=directory/'frames.ndjson.gz'
        counts=Counter()
        seen_phases=set()
        frame_count=0
        envelope_frames=[]
        conflicts=set(item.get('source_conflicts',[]))
        with gzip.open(source,'rt',encoding='utf-8') as incoming,gzip.open(target,'xt',encoding='utf-8',compresslevel=1) as outgoing:
            for line in incoming:
                row=json.loads(line)
                stage=stages[row['stage_id']]
                if stage['date']!=day:
                    raise ValueError('An optical frame crossed daily chip groups')
                seen_phases.add(stage['uid'])
                row['diagnostic_phase']=bool(stage.get('diagnostic_phase'))
                if row['diagnostic_phase']:
                    row['source_disposition'].append('diagnostic_phase_not_for_model_fit')
                if stage.get('exclusion'):
                    row['source_disposition'].append('existing_training_exclusion')
                row['source_disposition']=sorted(set(row['source_disposition']))
                path=Path(row['source'])
                if row.get('source_sha256'):
                    key=str(path)
                    if key not in checked:
                        checked[key]=sha(path)
                    if checked[key]!=row['source_sha256']:
                        raise ValueError('Original changed before final model construction')
                eligible=(row['status'] in ('reviewed_optical_candidates','recognition_unresolved')
                    and not row['source_disposition'] and not row.get('transaction_overlapping')
                    and not row.get('node_quality_excluded') and row.get('flow')
                    and row.get('session_offset_s') is not None and row['session_offset_s']>=0
                    and row.get('source_sha256') not in conflicts)
                row['offline_node_candidate']=bool(eligible and row['status']=='reviewed_optical_candidates')
                if eligible:
                    envelope_frames.append(SizeFrame('candidate_daily_chip_'+day,row['session'],row['session_offset_s'],
                        tuple(row['flow']),row['source_sha256'],tuple(row.get('length_ratios',[])),
                        'complete-outer-endpoints/source-inner-wall-ratio-v2'))
                counts[row['status']]+=1
                counts['model_admission_source_excluded']+=bool(row['source_disposition'])
                counts['offline_node_candidate_frames']+=row['offline_node_candidate']
                frame_count+=1
                outgoing.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
        expected={s['uid'] for s in stages.values() if s['date']==day}
        if seen_phases!=expected or frame_count!=original[day]['counts']['inventoried_samples']:
            raise ValueError('Final source inventory lost a phase or sampled original')
        write(directory/'envelope.json',dict(envelope=observed_envelope(envelope_frames) if envelope_frames else None,
            source_conflicts=sorted(conflicts),full_frame_corpus_replayed=False,
            sampling='all inventoried phases; selected remeasurement sources plus parent optical traces; diagnostic phases excluded',
            physical_size_validated=False,control_authorized=False))
        result=dict(item,counts=dict(counts),frames_source=str(target),frames_sha256=sha(target),
            envelope_sha256=sha(directory/'envelope.json'),source_parent_frames=str(source),
            source_parent_frames_sha256=item['frames_sha256'],source_frame_entries=frame_count,
            admission_rules_preserved=True)
        write(directory/'completion.json',result)
        output.append(result)
        print(json.dumps(dict(day=day,counts=dict(counts))),flush=True)
    write(args.output/'completion.json',dict(days=output,all_profiled_phases_processed=True,
        inventoried_phases=len(stages),inventoried_frame_entries=sum(r['source_frame_entries'] for r in output),
        all_original_frames_processed=False,hardware_operations=0,physical_control_verified=False))


if __name__=='__main__':
    main()
