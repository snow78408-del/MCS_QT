"""Replay frozen source clips for two-dimensional capsule and motion diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter
import html
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.capsule_2d import OpticalMotionEvidence, capsule_hypotheses, extended_channel_view
from backend.vision.rectified_roi import wall_line_quad
from backend.vision.review_dataset import confined_path, read_json, read_ndjson, sha256
from tools.validate_capsule_outline import score


def write(path: Path, value) -> None:
    with path.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def project(points: list, transform: np.ndarray, shape: tuple) -> dict:
    values=cv2.perspectiveTransform(np.asarray(points,np.float32)[None],transform)[0]
    valid=[float(x) for x,y in values if 0<=x<shape[1] and 0<=y<shape[0]]
    return dict(centres_px=valid, original_centres=points, projected=values.tolist(),outside_view=len(points)-len(valid))


def expert_ledger(shape: dict, legacy: dict) -> dict:
    """Keep incompatible optical hypotheses separate; never select by labels."""
    return dict(dark_rim_capsule_2d=shape['candidates'], frozen_legacy_candidates=legacy,
        routing_status='independent_optical_mode_selection_required',
        merged_measurements=[], control_authorized=False)


def panel(job: dict, raw: np.ndarray, view: np.ndarray, transform: np.ndarray,
          hypothesis: dict, motion: list, clip: list, output: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,axes=plt.subplots(3,1,figsize=(12,10),height_ratios=[4,1,2],layout='constrained')
    low,high=np.percentile(raw,[1,99])
    axes[0].imshow(raw,cmap='gray',vmin=low,vmax=max(high,low+1))
    for candidate in hypothesis['candidates']:
        polygon=cv2.perspectiveTransform(np.asarray(candidate['polygon'],np.float32)[None],np.linalg.inv(transform))[0]
        polygon=np.vstack([polygon,polygon[0]])
        axes[0].plot(polygon[:,0],polygon[:,1],color='lime',lw=1)
    axes[0].set_title(job['id']+' | green: fitted shape hypothesis, not segmentation truth')
    low,high=np.percentile(view,[1,99])
    axes[1].imshow(view,cmap='gray',vmin=low,vmax=max(high,low+1),aspect='auto')
    for index,candidate in enumerate(hypothesis['candidates']):
        a,b=candidate['interval']
        axes[1].axvspan(a,b,color='lime',alpha=.15)
        axes[1].text((a+b)/2,2,str(index+1),color='lime',ha='center')
    axes[1].set_title('Extended registered view; dark end arcs must face the body interior')
    colors={'consistent_apparent_translation':'#078f43','stationary_or_alias':'#cc8500',
            'mixed_or_alias':'#8050bb','history_warmup':'#999999'}
    for frame in clip:
        for candidate,evidence in zip(frame['hypotheses']['candidates'],frame['motion']):
            a,b=candidate['interval']
            time=frame['capture_monotonic']-job['capture_monotonic']
            axes[2].plot([a,b],[time,time],color=colors.get(evidence['status'],'#8050bb'),lw=2)
    axes[2].set(xlim=(0,view.shape[1]),xlabel='Extended-view axial coordinate (px)',ylabel='Time relative to query (s)',
                title='Past-only clip | green: apparent translation; orange: stationary/alias; purple: unresolved')
    fig.suptitle('Offline research only | no independent motion bound, physical identity or size certification')
    fig.savefig(output/f"{job['id']}.png",dpi=120)
    plt.close(fig)


def replay(job: dict, facts: list[dict], walls: list[dict], raw_hashes: dict, geometry_mode: str) -> tuple:
    selected=[f for f in facts if job['capture_monotonic']-.5<=f['host_monotonic_s']<=job['capture_monotonic']
              and f['phase']==job['phase']]
    if not selected or selected[-1]['image']!=job['image']:
        raise ValueError('query is not the last exact source frame in clip')
    observer=OpticalMotionEvidence()
    frames=[]
    last=None
    for fact in selected:
        stamp=fact['host_monotonic_s']
        if last is not None and stamp<=last:
            raise ValueError('nonmonotonic source clip')
        last=stamp
        source=confined_path(Path(job['session']),fact['image'])
        key=str(source)
        hashed=raw_hashes.setdefault(key,sha256(source))
        if fact['image']==job['image'] and hashed!=job['image_sha256']:
            raise ValueError('query raw image changed')
        raw=cv2.imread(str(source),cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise ValueError('missing source image')
        view,channel,transform=extended_channel_view(raw,walls)
        hypothesis=capsule_hypotheses(view,channel)
        motion=observer.observe(view,channel,stamp,hypothesis['candidates'])
        frames.append(dict(image=fact['image'],image_sha256=hashed,capture_monotonic=stamp,
            hardware_frame_id=fact['hardware_frame_id'],hypotheses=hypothesis,motion=motion))
    result=dict(id=job['id'],session=job['session'],split=job['split'],source_excluded=job['source_excluded'],
        query_image=job['image'],query_sha256=job['image_sha256'],query_capture=job['capture_monotonic'],
        geometry_mode=geometry_mode,walls=walls,sensor_to_view=transform.tolist(),channel_width_px=channel,
        clip_frames=len(frames),past_only=all(f['capture_monotonic']<=job['capture_monotonic'] for f in frames),
        hypotheses=frames[-1]['hypotheses'],motion=frames[-1]['motion'],control_authorized=False)
    return result,frames,raw,view,transform


def run(args) -> dict:
    package=read_json(args.package)
    audit=read_json(args.audit/'provenance.json')
    if audit['package_sha256']!=sha256(args.package):
        raise ValueError('failure audit belongs to another package')
    frozen={r['frame_id']:r for r in read_json(args.audit/'frames.json')}
    if set(frozen)!={r['frame_id'] for r in package['items']}:
        raise ValueError('frozen frame set changed')
    items=package['items']
    cache={}
    raw_hashes={}
    jobs=[]
    for item in items:
        session=Path(item['session'])
        manifest=session/'frame_manifest.ndjson'
        if str(session) not in cache:
            if sha256(manifest)!=audit['frozen_input_sha256'][str(manifest)]:
                raise ValueError('archived source manifest changed')
            cache[str(session)]=read_ndjson(manifest)
        name=Path(item['source']).relative_to(session).as_posix()
        fact=next(f for f in cache[str(session)] if f['image']==name)
        if abs(fact['host_monotonic_s']-item['capture_monotonic'])>1e-6:
            raise ValueError('query capture identity mismatch')
        jobs.append(dict(id=item['frame_id'][:8],frame_id=item['frame_id'],session=str(session),
            session_key=item['session_key'],image=name,image_sha256=item['image_sha256'],
            capture_monotonic=item['capture_monotonic'],phase=fact['phase'],split=item['split'],
            source_excluded=item['source_excluded'],walls=frozen[item['frame_id']]['walls'],
            labelled_sensor_points=None))
    if args.centre_checks:
        labels=read_json(args.centre_checks)
        for job in jobs:
            match=next((r for r in labels['observations'] if r['frame_id']==job['frame_id']),None)
            if match:
                job['labelled_sensor_points']=match['checks']['original_geometry']['projection']['original_sensor_centres']
    if args.additional_centres:
        if args.additional_session is None:
            raise ValueError('additional original session required')
        session=args.additional_session.resolve()
        parent=next(j for j in jobs if Path(j['session']).resolve()==session)
        facts=cache[parent['session']]
        lookup={f['hardware_frame_id']:f for f in facts}
        quad,width,height=wall_line_quad(720,540,parent['walls'])
        target=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],np.float32)
        inverse=cv2.getPerspectiveTransform(target,quad)
        for case in read_json(args.additional_centres)['cases']:
            fact=lookup[case['hardware_frame_id']]
            centres=np.array([[x,(height-1)/2] for x in case['centres_px']],np.float32)
            points=cv2.perspectiveTransform(centres[None],inverse)[0].tolist()
            source=confined_path(session,fact['image'])
            jobs.append(dict(parent,id=f"retained_hw{fact['hardware_frame_id']}",frame_id=None,
                image=fact['image'],image_sha256=sha256(source),capture_monotonic=fact['host_monotonic_s'],
                phase=fact['phase'],labelled_sensor_points=points,previous_centre_case=case))
    old_retained={}
    if args.archived_outline_validation:
        old_validation=read_json(args.archived_outline_validation)
        if args.additional_session is None or args.additional_centres is None:
            raise ValueError('archived validation requires the original additional session and centres')
        for name,expected in old_validation['source_hashes'].items():
            source=confined_path(args.additional_session,name)
            if sha256(source)!=expected:
                raise ValueError('archived outline source changed')
        if sha256(args.additional_centres) not in old_validation['sha256'].values():
            raise ValueError('archived centre observations changed')
        old_retained={r['hardware_frame_id']:r for r in old_validation['validation']}
    protected=[args.package.parent.resolve(),args.audit.resolve(),*[Path(j['session']).resolve() for j in jobs]]
    if args.geometry:
        protected.append(args.geometry.resolve())
    if any(args.output.resolve()==p or p in args.output.resolve().parents for p in protected):
        raise ValueError('output must be outside frozen inputs and raw sessions')
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/'panels').mkdir()
    (args.output/'frozen_source').mkdir()
    code=[Path(__file__),Path(__file__).resolve().parents[1]/'backend/vision/capsule_2d.py',
          Path(__file__).resolve().parents[1]/'backend/vision/rectified_roi.py']
    for path in code:
        shutil.copyfile(path,args.output/'frozen_source'/path.name)
    inputs=[args.package,args.audit/'provenance.json',args.audit/'frames.json']
    inputs += [p for p in (args.centre_checks,args.additional_centres) if p is not None]
    if args.archived_outline_validation:
        inputs.append(args.archived_outline_validation)
    write(args.output/'protocol.json',dict(schema='capsule-2d-clip-research-v1',
        source_sha256={str(p):sha256(p) for p in code},input_sha256={str(p):sha256(p) for p in inputs},
        jobs=len(jobs),clip_history_s=.5,uses_future_frames=False,
        geometry_policy='strictly earlier pre-observation proposal if available; otherwise archived geometry',
        ai_checks_are_not_blind_or_independent_labels=True,parameters_not_selected_on_retained_results=True,
        control_authorized=False))
    rows=[]
    for number,job in enumerate(jobs):
        walls,mode=job['walls'],'archived'
        geometry_evidence=dict(source='frozen failure audit geometry',independent_physical_calibration=False)
        if args.geometry:
            recovery=args.geometry/job['session_key']/'recovery.json'
            if recovery.is_file():
                evidence=read_json(recovery)
                earlier=all(s['capture_monotonic']<job['capture_monotonic'] and s['sha256']!=job['image_sha256']
                            for s in evidence['calibration_sources'])
                if earlier:
                    for source in evidence['calibration_sources']:
                        if sha256(Path(source['image']))!=source['sha256']:
                            raise ValueError('geometry calibration image changed')
                    walls,mode=evidence['recovered_walls'],'strictly_prior_proposal'
                    geometry_evidence=dict(source=str(recovery),sha256=sha256(recovery),
                        latest_calibration_capture=max(s['capture_monotonic'] for s in evidence['calibration_sources']),
                        query_capture=job['capture_monotonic'],calibration_sources=evidence['calibration_sources'],
                        strict_query_causality=True,independent_physical_calibration=False)
        try:
            result,clip,raw,view,transform=replay(job,cache[job['session']],walls,raw_hashes,mode)
        except ValueError as error:
            if str(error)!='extended geometry leaves original sensor':
                raise
            rows.append(dict(id=job['id'],status='sensor_margin_unavailable',reason=str(error),control_authorized=False))
            continue
        if job['labelled_sensor_points']:
            projected=project(job['labelled_sensor_points'],transform,view.shape)
            if 'previous_centre_case' in job:
                quad,width,height=wall_line_quad(720,540,job['walls'])
                target=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],np.float32)
                to_sensor=cv2.getPerspectiveTransform(target,quad)
                for limit in ('ignore_centres_below','ignore_centres_above'):
                    if limit in job['previous_centre_case']:
                        point=np.array([[[job['previous_centre_case'][limit],(height-1)/2]]],np.float32)
                        sensor=cv2.perspectiveTransform(point,to_sensor)
                        projected[limit]=float(cv2.perspectiveTransform(sensor,transform)[0,0,0])
            result['ai_centre_projection']=projected
            pairs=[r['interval'] for r in result['hypotheses']['candidates']]
            result['ai_centre_coverage']=score(pairs,projected)
            result['label_origin']='previous AI approximate centres, not independent human truth'
        result['geometry_evidence']=geometry_evidence
        archived_view,archived_channel,_=extended_channel_view(raw,job['walls'])
        result['archived_geometry_hypotheses']=capsule_hypotheses(archived_view,archived_channel)
        if job['frame_id']:
            legacy=frozen[job['frame_id']]['frozen_candidates']
        elif job.get('previous_centre_case',{}).get('hardware_frame_id') in old_retained:
            legacy=dict(archived_outline=old_retained[job['previous_centre_case']['hardware_frame_id']]['intervals'])
            result['archived_outline_centre_coverage']=old_retained[job['previous_centre_case']['hardware_frame_id']]['new']
        else:
            legacy={}
        result['expert_ledger']=expert_ledger(result['hypotheses'],legacy)
        if job['labelled_sensor_points'] or job['id'] in {'5de10e60','5c769e86','04fcd1f5'}:
            panel(job,raw,view,transform,result['hypotheses'],result['motion'],clip,args.output/'panels')
        write(args.output/f"{job['id']}.json",dict(result=result,frames=clip))
        rows.append(result)
        if number%10==0:
            print(f"Replayed {number+1}/{len(jobs)} source clips",flush=True)
    write(args.output/'results.json',rows)
    write(args.output/'raw_source_hashes.json',raw_hashes)
    summary=dict(queries=len(jobs),completed=sum('hypotheses' in r for r in rows),
        unresolved_source_rows=[r for r in rows if 'hypotheses' not in r],unique_raw_frames=len(raw_hashes),
        clip_frames=sum(r.get('clip_frames',0) for r in rows),
        shape_candidates=sum(len(r.get('hypotheses',{}).get('candidates',[])) for r in rows),
        motion_status=dict(Counter(e['status'] for r in rows for e in r.get('motion',[]))),
        ai_centre_cases=[dict(id=r['id'],**r['ai_centre_coverage'],outside_view=r['ai_centre_projection']['outside_view'])
                         for r in rows if 'ai_centre_coverage' in r],
        retained_archived_outline_cases=[dict(id=r['id'],**r['archived_outline_centre_coverage'])
                                         for r in rows if 'archived_outline_centre_coverage' in r],
        detection_accuracy_estimated=False,human_labels_added=0,normal_training_rows_added=0,control_authorized=False)
    write(args.output/'summary.json',summary)
    cards=''.join(f'<section><h2>{html.escape(p.stem)}</h2><img style="max-width:100%" src="panels/{p.name}"></section>'
                  for p in sorted((args.output/'panels').glob('*.png')))
    (args.output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>二维主体离线对照</title>'
        '<body style="font:16px system-ui;max-width:1200px;margin:24px auto"><h1>二维主体与连续帧对照</h1>'
        '<p>绿轮廓是研究形状假设；时序颜色仅表示光学变化，不认证身份、物理断开或尺寸。</p>'+cards+'</body>',encoding='utf-8')
    write(args.output/'completion.json',dict(queries=len(rows),control_authorized=False))
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package',type=Path,required=True)
    parser.add_argument('--audit',type=Path,required=True)
    parser.add_argument('--geometry',type=Path)
    parser.add_argument('--centre-checks',type=Path)
    parser.add_argument('--additional-centres',type=Path)
    parser.add_argument('--additional-session',type=Path)
    parser.add_argument('--archived-outline-validation',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args),ensure_ascii=False),flush=True)
