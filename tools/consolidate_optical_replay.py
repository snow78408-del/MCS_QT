"""Recheck selected domains while preserving every parent source disposition."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.observed_range import SizeFrame, observed_envelope
from backend.vision.model_bundle import load_reviewed_bundle
from backend.vision.review_coordinates import bounded_channel_view, source_channel_length_ratios
from tools.audit_reviewed_recognition import load_original, sha
from tools.remeasure_chip_corpus import read, write


def selected_keys(rows):
    groups=defaultdict(list)
    for row in rows:
        if row['status'] in ('reviewed_optical_candidates','recognition_unresolved'):
            groups[row['stage_id']].append(row)
    selected=set()
    for stage, group in groups.items():
        times=[r['registered_time_s'] for r in group]
        start,end=min(times),max(times)
        bins=defaultdict(list)
        for row in group:
            stamp=row['registered_time_s']
            bins[math.floor((stamp-start)/20.)].append(row)
            if stamp<=start+10. or stamp>=end-30.:
                selected.add((stage,row['source']))
        for bin_id, block in bins.items():
            row=min(block,key=lambda r:abs(r['registered_time_s']-(start+20*bin_id+10)))
            selected.add((stage,row['source']))
    return selected


def geometry_reference_sources(bindings):
    sources = {}
    for binding in bindings.values():
        reference = Path(binding['reference_image'])
        manifest = Path(binding['reference_manifest'])
        declared = {str(reference):binding['reference_sha256'],
                    str(manifest):binding['reference_manifest_sha256'],
                    **binding.get('context_source_sha256',{})}
        if any(sha(Path(path))!=expected for path,expected in declared.items()):
            raise ValueError('Reviewed geometry reference changed')
        matches = [row for row in read(manifest) if row['source_sha256']==binding['reference_sha256']
                   and Path(row['source']).resolve()==reference.resolve()]
        if len(matches)!=1 or matches[0]['walls']!=binding['walls']:
            raise ValueError('Reviewed geometry must match its reference workflow')
        image = load_original(reference)
        if list(image.shape)!=binding['source_shape']:
            raise ValueError('Reviewed geometry reference dimensions differ')
        bounded_channel_view(image,binding['walls'])
        sources.update(declared)
    return sources


def apply_geometry_binding(row, binding, source_shape):
    if (row['session']!=binding['session'] or list(source_shape)!=binding['source_shape']):
        raise ValueError('Reviewed geometry requires its registered session and source dimensions')
    row['parent_walls'] = row['walls']
    row['parent_geometry'] = row.get('geometry')
    row['walls'] = [dict(wall) for wall in binding['walls']]
    row['geometry'] = dict(source='reviewed_model_reference_geometry',valid=True,
        reference_image=binding['reference_image'],reference_sha256=binding['reference_sha256'],
        reference_manifest=binding['reference_manifest'],
        reference_manifest_sha256=binding['reference_manifest_sha256'],
        review_basis=binding['review_basis'],physical_geometry_independently_validated=False)


def process_day(item, facts, replacement, output):
    import torch
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    day=item['day']
    directory=Path(output)/day
    directory.mkdir(exist_ok=False)
    if sha(Path(item['frames_source']))!=item['frames_sha256']:
        raise ValueError('Parent replay changed')
    with gzip.open(item['frames_source'],'rt',encoding='utf-8') as stream:
        rows=[json.loads(line) for line in stream]
    parent=Path(item['frames_source']).parent
    for session_file in parent.glob('session_*.json'):
        audit=read(session_file)['audit']
        if any(sha(Path(p))!=expected for p,expected in audit.get('source_sha256',{}).items()):
            raise ValueError('Acknowledged input or capture metadata changed')
    models={}
    execution_devices={}
    sources=item['model_sources']
    geometry_bindings = replacement.get('geometry_by_stage',{}) if replacement else {}
    geometry_sources = geometry_reference_sources(geometry_bindings)
    selected=selected_keys(rows) if replacement else set()
    if replacement:
        model,sources=load_reviewed_bundle(Path(replacement['bundle']))
        models[replacement['bundle']]=model
        execution_devices[replacement['bundle']]=dict(cnn=str(model.cnn.device),dino=str(model.classifier.encoder.device))
        torch.set_num_threads(1)
    active={}
    counts=Counter()
    frames=[]
    previews=[]
    path=directory/'frames.ndjson.gz'
    conflicts=set(item.get('source_conflicts',[]))
    with gzip.open(path,'xt',encoding='utf-8',compresslevel=1) as stream:
        for row in rows:
            key=(row['stage_id'],row['source'])
            fact=facts[key]
            row['parent_optical_status']=row['status']
            row['original_geometry_flag']=fact.get('geometry_ok')
            if fact.get('geometry_ok') is False:
                if row.get('geometry',{}).get('fits') and row['geometry']['valid']:
                    row['geometry_recovery']='per_original_paired_wall_refit; still physically unvalidated'
                else:
                    row['source_disposition'].append('original_frame_geometry_unresolved')
            if replacement and row['status'] in ('reviewed_optical_candidates','recognition_unresolved'):
                if key not in selected:
                    row['status']='prior_model_only_not_in_remeasurement_sample'
                elif not row['source_disposition']:
                    source=Path(row['source'])
                    if sha(source)!=row['source_sha256']:
                        raise ValueError('Original changed during domain recheck')
                    image = load_original(source)
                    if geometry_bindings:
                        binding = geometry_bindings.get(row['stage_id'])
                        if binding is None:
                            row['status']='geometry_reference_unavailable'
                            counts[row['status']]+=1
                            row['offline_node_candidate']=False
                            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
                            continue
                        apply_geometry_binding(row,binding,image.shape)
                        counts['new_reviewed_geometry_bindings']+=1
                    view,transform,_=bounded_channel_view(image,row['walls'])
                    bundle=replacement.get('bundle_by_stage',{}).get(row['stage_id'],replacement['bundle'])
                    if bundle not in models:
                        models[bundle],extra=load_reviewed_bundle(Path(bundle))
                        execution_devices[bundle]=dict(cnn=str(models[bundle].cnn.device),
                            dino=str(models[bundle].classifier.encoder.device))
                        sources.update(extra)
                    worker_key=(row['stage_id'],bundle)
                    if worker_key not in active:
                        active[worker_key]=models[bundle].new_session()
                    worker=active[worker_key]
                    prediction=worker.predict(view)
                    ratios=source_channel_length_ratios(prediction['intervals'],transform,view.shape)
                    row.update(prediction=prediction,length_ratios=ratios,
                        mean_length_ratio=float(np.mean(ratios)) if ratios else None,
                        status='reviewed_optical_candidates' if ratios else 'recognition_unresolved',
                        model_domain_status=replacement['domain_status'])
                    row['model_bundle_path']=bundle
                    counts['new_actual_cnn_calls']+=prediction['model_calls']['cnn']
                    counts['new_actual_endpoint_calls']+=prediction['model_calls']['endpoint']
                    counts['new_actual_dino_crops']+=prediction['model_calls']['dino_crops']
                    if len(previews)<6 and ratios:
                        previews.append((row['phase'],view.copy(),prediction['intervals']))
            eligible=(row['status'] in ('reviewed_optical_candidates','recognition_unresolved') and not row['source_disposition']
                and not row.get('transaction_overlapping') and not row.get('node_quality_excluded')
                and row.get('flow') and row.get('session_offset_s') is not None and row['session_offset_s']>=0
                and row.get('source_sha256') not in conflicts)
            row['offline_node_candidate']=bool(eligible and row['status']=='reviewed_optical_candidates')
            if eligible:
                frames.append(SizeFrame('candidate_daily_chip_'+day,row['session'],row['session_offset_s'],
                    tuple(row['flow']),row['source_sha256'],tuple(row['length_ratios']),
                    'complete-outer-endpoints/source-inner-wall-ratio-v2'))
            counts[row['status']]+=1
            if row['source_disposition']:
                counts['source_disposition_excluded']+=1
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    envelope=observed_envelope(frames) if frames else None
    if any(sha(Path(p))!=expected for p,expected in sources.items()):
        raise ValueError('Model weights changed during optical recheck')
    if any(sha(Path(p))!=expected for p,expected in geometry_sources.items()):
        raise ValueError('Reviewed geometry sources changed during optical recheck')
    write(directory/'envelope.json',dict(envelope=envelope,full_frame_corpus_replayed=False,
        source_conflicts=sorted(conflicts),control_authorized=False,physical_size_validated=False,
        sampling='replacement domains: one source per 20s plus all first 10s and last 30s parent samples; other domains: parent samples'))
    panels=[]
    for phase,view,intervals in previews:
        shown=cv2.resize(cv2.cvtColor(cv2.normalize(view,None,0,255,cv2.NORM_MINMAX),cv2.COLOR_GRAY2BGR),(1040,100))
        for a,b in intervals:
            cv2.rectangle(shown,(round(a*1040/view.shape[1]),0),(round(b*1040/view.shape[1]),99),(0,180,255),1)
        panel=np.full((128,1040,3),245,np.uint8)
        cv2.putText(panel,f'{day} {phase} | candidate endpoints; independent measurement validation pending',(3,20),0,.42,(0,0,0),1)
        panel[28:]=shown
        panels.append(panel)
    if panels:
        cv2.imwrite(str(directory/'candidate_gallery.png'),np.vstack(panels))
    result=dict(day=day,phases=item['phases'],counts=dict(counts),completed=True,
        new_inference_devices=execution_devices,torch_version=str(torch.__version__),
        reviewed_geometry_sources=geometry_sources,
        frames_source=str(path),frames_sha256=sha(path),model_sources=sources,source_conflicts=sorted(conflicts),
        parent_frames_sha256=item['frames_sha256'],hardware_operations=0,physical_control_verified=False)
    result['envelope_sha256']=sha(directory/'envelope.json')
    write(directory/'completion.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--stages',type=Path,required=True)
    parser.add_argument('--replacements',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if not 1<=args.workers<=4:
        parser.error('one to four bounded workers required')
    parent=read(args.replay/'completion.json')
    if not parent['all_profiled_phases_processed']:
        raise ValueError('A completed parent inventory replay is required')
    stages=read(args.stages)
    replacements=read(args.replacements)
    by_day=defaultdict(dict)
    for stage in stages:
        for fact in stage['frames']:
            by_day[stage['date']][(stage['uid'],fact['image'])]=fact
    args.output.mkdir(parents=True,exist_ok=False)
    repo=Path(__file__).resolve().parents[1]
    code=[Path(__file__),repo/'tools/audit_reviewed_recognition.py',repo/'tools/remeasure_chip_corpus.py',
          repo/'backend/pid_control/model_library/observed_range.py',*[(repo/'backend/vision'/n) for n in
          ('model_bundle.py','model_review.py','recognition_feedback.py','recognition_preprocess.py',
           'reference_endpoints.py','review_coordinates.py','learned_phase.py')]]
    bindings={str(p):sha(p) for p in [args.stages,args.replacements,args.replay/'completion.json',*code]}
    write(args.output/'protocol.json',dict(source_sha256=bindings,hardware_operations=0,
        model_selection={day:profile['domain_status'] for day,profile in replacements.items()}))
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(process_day,item,by_day[item['day']],replacements.get(item['day']),str(args.output))
              for item in parent['days']]
        for job in as_completed(jobs):
            result=job.result()
            results.append(result)
            print(json.dumps(dict(day=result['day'],counts=result['counts'],completed_days=len(results))),flush=True)
    if any(sha(Path(p))!=expected for p,expected in bindings.items()):
        raise ValueError('Recheck code or inventory changed; completion withheld')
    write(args.output/'completion.json',dict(days=results,all_profiled_phases_processed=True,
        all_original_frames_processed=False,hardware_operations=0,physical_control_verified=False))


if __name__=='__main__':
    main()
