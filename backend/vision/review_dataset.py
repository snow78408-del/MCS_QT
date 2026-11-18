"""Source-checked offline curation and human annotation contracts, without devices."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    value=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):
            value.update(block)
    return value.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_ndjson(path: Path):
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def confined_path(root: Path,name: str) -> Path:
    source=(root/name).resolve()
    if root.resolve() not in source.parents:
        raise ValueError('review image escapes source session')
    return source


def split_for_campaign(campaign: str) -> str:
    if campaign=='live_validation_20261110_round1':
        return 'test'
    if campaign=='live_validation_20261109_round1':
        return 'validation'
    if campaign in {'flow_scan_20261102_preparation','flow_scan_20261105_preparation'}:
        return 'development'
    return 'unassigned'


def review_pool(intake: Path,*,per_campaign: int=80) -> list[dict]:
    if not (intake/'completion.json').is_file() or not 8<=per_campaign<=200:
        raise ValueError('completed immutable intake and bounded review pool required')
    inventory=read_json(intake/'inventory.json')
    audits={r['session_key']:r for r in inventory['sessions']}
    groups=defaultdict(list)
    for item in inventory['reviews']:
        if not item['completed']:
            continue
        audit=audits[item['session_key']]
        campaign=Path(audit['session']).parent.name
        if split_for_campaign(campaign)=='unassigned':
            continue
        path=Path(item['output'])
        review=read_json(path/'review.json')
        if sha256(path/'frames.ndjson')!=review['frames_sha256']:
            raise ValueError('frozen optical review rows changed')
        last={}
        for frame in read_ndjson(path/'frames.ndjson'):
            if not frame.get('image_sha256'):
                continue
            if not frame['geometry_valid']:
                stratum='geometry_uncertain'
            elif bool(frame.get('verified'))!=bool(frame.get('capsule')) or frame.get('verified') and not frame.get('consensus'):
                stratum='method_disagreement'
            elif frame.get('status')!='consensus':
                stratum='phase_uncertain'
            else:
                stratum='agreement_control'
            if frame['capture_monotonic']-last.get(stratum,-math.inf)<2.:
                continue
            last[stratum]=frame['capture_monotonic']
            source=confined_path(Path(audit['session']),frame['image'])
            groups[(campaign,stratum)].append(dict(source=str(source),image_sha256=frame['image_sha256'],
                session=audit['session'],session_key=audit['session_key'],campaign=campaign,
                chip_group=audit['operator_campaign']['chip_group'],capture_monotonic=frame['capture_monotonic'],
                stratum=stratum,split=split_for_campaign(campaign),
                source_excluded=audit['explicitly_excluded_from_model_training'],
                review_source=str(path/'review.json'),review_sha256=sha256(path/'review.json'),
                prior_hypotheses=dict(verified=frame.get('verified',[]),capsule=frame.get('capsule',[]),
                                      consensus=frame.get('consensus',[]))))
    selected=[]
    campaigns=sorted({k[0] for k in groups})
    for campaign in campaigns:
        strata=sorted(k for k in groups if k[0]==campaign)
        quota=max(1,per_campaign//len(strata))
        for key in strata:
            rows=groups[key]
            # Temporal coverage within each challenge stratum, not a new random
            # frame-level training/test split. Predictions remain hidden in UI.
            selected.extend(rows[i] for i in np.linspace(0,len(rows)-1,min(quota,len(rows)),dtype=int))
    seen=set()
    unique=[]
    for row in selected:
        if row['image_sha256'] not in seen:
            seen.add(row['image_sha256'])
            unique.append(row)
    return unique


def farthest_indices(features: np.ndarray,count: int) -> list[int]:
    values=np.asarray(features,float)
    if (values.ndim!=2 or not len(values) or not np.isfinite(values).all()
            or type(count) is not int or not 1<=count<=len(values)):
        raise ValueError('finite bounded embedding matrix required')
    norm=np.linalg.norm(values,axis=1)
    if np.any(norm<=0):
        raise ValueError('nonzero frozen visual features required')
    values=values/norm[:,None]
    selected=[int(np.argmin(values @ values.mean(axis=0)))]
    distance=1-values @ values[selected[0]]
    for _ in range(count-1):
        distance[selected]=-math.inf
        index=int(np.argmax(distance))
        selected.append(index)
        distance=np.minimum(distance,1-values @ values[index])
    return selected


def select_review_items(pool: list[dict],embeddings: np.ndarray,*,per_campaign: int=24) -> list[int]:
    if len(pool)!=len(embeddings) or not 4<=per_campaign<=80:
        raise ValueError('aligned visual pool and bounded review count required')
    groups=defaultdict(list)
    for i,row in enumerate(pool):
        groups[row['campaign']].append(i)
    selected=[]
    for indices in groups.values():
        strata=defaultdict(list)
        for i in indices:
            strata[pool[i]['stratum']].append(i)
        chosen=[]
        quota=max(1,per_campaign//len(strata))
        for ids in strata.values():
            chosen.extend(ids[j] for j in farthest_indices(embeddings[ids],min(quota,len(ids))))
        remaining=[i for i in indices if i not in chosen]
        extra=min(per_campaign-len(chosen),len(remaining))
        if extra>0:
            chosen.extend(remaining[j] for j in farthest_indices(embeddings[remaining],extra))
        # No two review frames from one source are allowed within two seconds,
        # even if their original challenge strata were different.
        accepted=[]
        for i in chosen:
            if not any(pool[j]['session']==pool[i]['session'] and abs(pool[j]['capture_monotonic']-pool[i]['capture_monotonic'])<2.
                       for j in accepted):
                accepted.append(i)
        selected.extend(accepted)
    return selected


def frame_identity(item: dict) -> str:
    return hashlib.sha256((item['source']+'\n'+item['image_sha256']).encode()).hexdigest()


def _simple_polygon(points: np.ndarray) -> bool:
    def cross(a,b,c):
        x,y=b-a,c-a
        return float(x[0]*y[1]-x[1]*y[0])
    n=len(points)
    for i in range(n):
        a,b=points[i],points[(i+1)%n]
        for j in range(i+1,n):
            if j in {i,(i+1)%n} or (j+1)%n==i:
                continue
            c,d=points[j],points[(j+1)%n]
            if cross(a,b,c)*cross(a,b,d)<0 and cross(c,d,a)*cross(c,d,b)<0:
                return False
            for p,x,y in ((c,a,b),(d,a,b),(a,c,d),(b,c,d)):
                if abs(cross(x,y,p))<1e-9 and np.all(p>=np.minimum(x,y)-1e-9) and np.all(p<=np.maximum(x,y)+1e-9):
                    return False
    return True


def validate_annotations(pack: dict,annotations: dict,*,verify_files: bool=True) -> list[dict]:
    if (annotations.get('schema')!='visible-interface-review-v1' or not isinstance(annotations.get('reviewer'),str)
            or not annotations['reviewer'].strip()
            or not isinstance(annotations.get('frames'),list)):
        raise ValueError('named human review and explicit annotation schema required')
    known={r['frame_id']:r for r in pack['items']}
    seen=set()
    accepted=[]
    for frame in annotations['frames']:
        item=known.get(frame.get('frame_id'))
        if item is None or frame['frame_id'] in seen or frame.get('image_sha256')!=item['image_sha256']:
            raise ValueError('unknown, duplicate or changed annotation source')
        seen.add(frame['frame_id'])
        if verify_files and sha256(Path(item['source']))!=item['image_sha256']:
            raise ValueError('raw image changed since review package creation')
        if frame.get('status') not in {'reviewed','no_visible_objects','uncertain','bad_geometry'}:
            raise ValueError('reviewed status or explicit unresolved reason required')
        objects=frame.get('objects',[])
        if not isinstance(objects,list) or frame['status']=='reviewed' and not objects:
            raise ValueError('reviewed objects require visible polygon evidence')
        if frame['status']=='no_visible_objects' and objects:
            raise ValueError('empty-frame and object evidence disagree')
        for obj in objects:
            points=np.asarray(obj.get('polygon'),float)
            if (obj.get('visibility') not in {'apparently_detached','connected_visible','uncertain','truncated'}
                    or points.ndim!=2 or points.shape[1]!=2 or len(points)<3 or not np.isfinite(points).all()
                    or np.any(points<0) or np.any(points[:,0]>=item['width']) or np.any(points[:,1]>=item['height'])
                    or len(np.unique(points,axis=0))!=len(points) or not _simple_polygon(points)):
                raise ValueError('finite nonintersecting source-pixel polygon and visibility required')
            area=abs(float(points[:,0] @ np.roll(points[:,1],-1)-points[:,1] @ np.roll(points[:,0],-1)))/2
            if area<1:
                raise ValueError('degenerate polygon')
        accepted.append(dict(frame=frame,split=item['split'],source_excluded=item['source_excluded'],
            candidate_annotation_eligible=not item['source_excluded'] and item['split']=='development'
                and frame['status'] in {'reviewed','no_visible_objects'},
            physical_disconnection_certified=False,physical_size_validated=False,control_authorized=False))
    return accepted
