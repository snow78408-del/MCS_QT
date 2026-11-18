"""Build source-bound offline chip models from the completed archival replay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.orchestrator.private_chip import PrivateChipWorkflow
from backend.pid_control.model_library.models import ChipContext, valid_flows
from backend.pid_control.model_library.steady_specialization import (
    OfflineSteadyMPC, SteadyNode, flow_coordinate, input_values, ordered_records, predict, train_framework,
)
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from tools.report_optical_envelope import conditional_um
from tools.offline_provenance import control_sources, freeze, verify


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def late_nodes(day, rows):
    """Use repeated late observations; no assertion of physical equilibrium."""
    grouped = defaultdict(list)
    excluded = Counter()
    for row in rows:
        if row.get('status') not in ('reviewed_optical_candidates','recognition_unresolved'):
            excluded[row.get('status','missing_status')] += 1
            continue
        if (row.get('source_disposition') or row.get('node_quality_excluded')
                or row.get('transaction_overlapping') or row.get('session_offset_s') is None):
            excluded['source_or_transaction_excluded'] += 1
            continue
        if not row.get('flow') or not valid_flows(tuple(row['flow'])):
            excluded['outside_controller_flow_invariants'] += 1
            continue
        # Three decimals only group repeated quantized device readbacks. The
        # private support retains the median of the actual settings.
        grouped[(row['session'],row['stage_id'],tuple(round(v,3) for v in row['flow']))].append(row)
    conditions = defaultdict(list)
    files = {}
    for (_,_,_), group in grouped.items():
        end = max(r['session_offset_s'] for r in group)
        observations = [r for r in group if end-30. <= r['session_offset_s'] <= end]
        tail = [r for r in observations if r.get('status') == 'reviewed_optical_candidates']
        if len(tail)/len(observations)<.8:
            excluded['insufficient_recognized_fraction'] += len(observations)
            continue
        windows = defaultdict(list)
        for row in tail:
            windows[math.floor(row['session_offset_s']/10.)].append(row)
        if len(tail)<5 or len(windows)<3:
            excluded['insufficient_late_source_support'] += len(tail)
            continue
        q = tuple(float(v) for v in np.median([r['flow'] for r in tail],axis=0))
        values = [float(np.mean([r['mean_length_ratio'] for r in block])) for block in windows.values()]
        for row in tail:
            files[row['source_sha256']] = row['source']
        conditions[tuple(round(v,3) for v in q)].append(dict(flow=q,mean=float(np.mean(values)),
            se=float(np.std(values,ddof=1)/math.sqrt(len(values))),rows=tail))
    slices=defaultdict(list)
    for blocks in conditions.values():
        item=dict(flow=tuple(float(v) for v in np.median([g['flow'] for g in blocks],axis=0)),
            mean=float(np.mean([g['mean'] for g in blocks])),se=max(g['se'] for g in blocks),
            rows=[r for g in blocks for r in g['rows']])
        for axis in (0,1):
            slices[(axis,round(item['flow'][1-axis],3))].append(item)
    tasks = []
    for (axis,_), groups in slices.items():
        nodes = []
        same_input = defaultdict(list)
        for group in groups:
            same_input[round(group['flow'][axis],3)].append(group)
        # The median Q2 is common to this quantization slice. Its tiny readback
        # spread is disclosed with the exported rows, not independent control.
        common_fixed = float(np.median([g['flow'][1-axis] for g in groups]))
        for _, block in same_input.items():
            sources = {r['source_sha256'] for g in block for r in g['rows']}
            flow=[common_fixed,common_fixed]
            flow[axis]=float(np.median([g['flow'][axis] for g in block]))
            if not valid_flows(flow):
                excluded['quantized_slice_outside_flow_invariants']+=1
                continue
            nodes.append(SteadyNode('candidate_daily_chip_'+day,
                'complete-outer-endpoints/source-inner-wall-ratio-v2',
                tuple(flow),
                float(np.mean([g['mean'] for g in block])),max(g['se'] for g in block),
                tuple(sorted(sources)),'unvalidated_optical_candidate'))
        if len(nodes)>=2:
            tasks.append(nodes)
    if not tasks and conditions:
        nodes=[]
        for blocks in conditions.values():
            sources={r['source_sha256'] for g in blocks for r in g['rows']}
            flow=tuple(float(v) for v in np.median([g['flow'] for g in blocks],axis=0))
            nodes.append(SteadyNode('candidate_daily_chip_'+day,
                'complete-outer-endpoints/source-inner-wall-ratio-v2',flow,
                float(np.mean([g['mean'] for g in blocks])),max(g['se'] for g in blocks),
                tuple(sorted(sources)),'unvalidated_optical_candidate'))
        if len(nodes)>=2:
            # A spanning tree covers observed operating points with supported
            # line segments. Each segment retains both measured input channels.
            joined={0}
            while len(joined)<len(nodes):
                _,a,b=min((float(np.linalg.norm(np.array(nodes[i].flow)-nodes[j].flow)),i,j)
                    for i in joined for j in range(len(nodes)) if j not in joined)
                tasks.append([nodes[a],nodes[b]])
                joined.add(b)
        else:
            excluded['fewer_than_two_distinct_private_settings']=len(conditions)
    return sorted(tasks,key=lambda task:(-len(task),task[0].flow)),files,dict(excluded)


def simulated_targets(model, seed, *, plant_records=None, recorded_noise=False, target_scope='interior', duration_s=800):
    if target_scope not in ('interior', 'complete'):
        raise ValueError('Interior or complete model target range required')
    if type(duration_s) is not int or not 60<=duration_s<=7200 or duration_s%5:
        raise ValueError('Simulation duration must be 60 to 7200 seconds in five-second increments')
    rng = np.random.default_rng(seed)
    support=input_values(model)
    axis=model.get('control_axis',0)
    grid = np.linspace(min(support),max(support),161)
    sizes = np.array([predict(model,float(q))[0] for q in grid])
    quantiles = (0.,1.) if target_scope=='complete' else (.15,.85)
    low, high = np.quantile(sizes,quantiles)
    if high-low < .005:
        return dict(status='predicted_size_range_too_narrow',range_ratio=[float(low),float(high)],rounds=[])
    records = []
    nodes = ordered_records(model)
    plant_q = input_values(model) if axis==2 else [n['flow'][axis] for n in nodes]
    plant_y = [n['mean_ratio'] for n in nodes]
    residuals = [0.]
    plant_source = 'piecewise-linear private training-node map; conditional counterfactual'
    planning_bounds=(min(support),max(support))
    if plant_records is not None:
        grouped = defaultdict(list)
        for row in plant_records:
            fixed=model.get('fixed_flow',[None,model['q2']])[1-axis]
            if row['flow'][1-axis]==fixed and min(support)<=row['flow'][axis]<=max(support):
                grouped[row['flow'][axis]].append(row['ratio'])
        if len(grouped)<3:
            return dict(status='insufficient_heldout_plant_support',range_ratio=None,rounds=[])
        plant_q = sorted(grouped)
        plant_y = [float(np.mean(grouped[q])) for q in plant_q]
        planning_bounds=(max(planning_bounds[0],min(plant_q)),min(planning_bounds[1],max(plant_q)))
        grid=np.linspace(*planning_bounds,161)
        sizes=np.array([predict(model,float(q))[0] for q in grid])
        low,high=np.quantile(sizes,quantiles)
        residuals = [v/float(np.mean(grouped[q]))-1. for q in plant_q for v in grouped[q]] if recorded_noise else [0.]
        plant_source = 'piecewise-linear held-out original-image condition means; not used in controller calibration'
    targets = rng.uniform(low,high,5)
    if target_scope=='complete':
        targets = np.r_[low,targets,high]
    for target in targets:
        for tau in (7.,25.,60.):
            controller = OfflineSteadyMPC(model,input_bounds=planning_bounds)
            q = float(rng.uniform(grid.min(),grid.max()))
            # A piecewise-linear plant built from measured nodes differs from
            # the RBF controller; residual dynamics/offset remain assumed.
            offset = float(rng.uniform(-.01,.01))
            y = float(np.interp(q,plant_q,plant_y))*math.exp(offset)
            tail = []
            error = None
            command = {}
            try:
                phase = int(rng.integers(len(residuals)))
                for step in range(duration_s//5):
                    measured = y*(1.+residuals[(phase+step)%len(residuals)])
                    command = controller.plan(float(target),measured,q)
                    q = flow_coordinate(model,command['flow'])
                    steady = float(np.interp(q,plant_q,plant_y))*math.exp(offset)
                    y += (1.-math.exp(-5./tau))*(steady-y)
                    tail.append(abs(y/target-1.))
            except ValueError as failure:
                error = str(failure)
            tail_error = float(np.mean(tail[-12:])) if tail else None
            terminal_window_end = None
            if len(tail)>=12 and error is None and tail_error<.01:
                windows = np.convolve(tail,np.ones(12)/12.,mode='valid')
                unqualified = np.flatnonzero(windows>=.01)
                first_terminal = int(unqualified[-1])+1 if len(unqualified) else 0
                terminal_window_end = 5*(first_terminal+12)
            actual_range=[min(plant_y)*math.exp(offset),max(plant_y)*math.exp(offset)]
            physically_attainable=bool(actual_range[0]<=target<=actual_range[1])
            minimum_error=max(0.,actual_range[0]/target-1.,1.-actual_range[1]/target)
            records.append(dict(target_ratio=float(target),tau_assumed_s=tau,
                conditional_target_diameter_um=float(equivalent_sphere_diameter_px(float(target),1.,1.)*50.),
                tail_mean_relative_error=tail_error,passed=bool(error is None and tail_error<.01),failure=error,
                simulation_duration_s=duration_s,terminal_qualified_window_end_s=terminal_window_end,
                attainable_in_assumed_plant=physically_attainable,minimum_possible_relative_error=float(minimum_error),
                final_control_input=q,final_q1=controller._flow(q)[0],final_q2=controller._flow(q)[1],
                model_update_mode=command.get('model_update_mode'),
                shape_update_fallback=command.get('shape_update_fallback'),
                target_recovery=command.get('target_recovery'),
                online_identification=controller.online.evidence if controller.online else None))
    return dict(status='simulated_counterfactual',range_ratio=[float(sizes.min()),float(sizes.max())],
        target_scope=target_scope,random_seed=seed,simulation_duration_s=duration_s,
        assumptions='piecewise linear measured-node plant, static log offset ±.01, time constant 7/25/60s; no independent recorded plant',
        steady_plant_source=plant_source,recorded_within_condition_residuals_injected=recorded_noise,
        injected_residual_relative_rms=float(np.sqrt(np.mean(np.square(residuals)))),
        controlled_channel=axis+1 if axis<2 else None,controlled_channels=[1,2] if axis==2 else [axis+1],
        planning_input_bounds=list(planning_bounds),
        conditional_diameter_geometry=dict(width_um=50.,depth_um=50.,volume_correction=1.,independently_calibrated=False),
        rounds=records,physical_control_verified=False)


def evaluate_private(result,seed,output,target_scope='interior',duration_s=800):
    result=dict(result,simulation=simulated_targets(result['model'],seed,target_scope=target_scope,duration_s=duration_s))
    write(Path(output)/f"{result['day']}_private_{result['slice']:02d}.json",result)
    print(json.dumps(dict(day=result['day'],slice=result['slice'],
        rounds=len(result['simulation']['rounds']),passed=sum(r['passed'] for r in result['simulation']['rounds']))),flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--target-scope',choices=('interior','complete'),default='interior')
    parser.add_argument('--duration-s',type=int,default=800)
    args = parser.parse_args()
    if not 1<=args.workers<=4:
        parser.error('one to four bounded offline simulation workers required')
    if not 60<=args.duration_s<=7200 or args.duration_s%5:
        parser.error('simulation duration requires 60 to 7200 seconds in five-second increments')
    completion = read(args.replay/'completion.json')
    if not completion['all_profiled_phases_processed']:
        raise ValueError('Resolve explicit replay failures before model construction')
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=freeze(args.output,[Path(__file__),args.replay/'completion.json',*control_sources()])
    tasks, day_data, reports = [], {}, []
    for item in sorted(completion['days'],key=lambda r:r['day']):
        day = item['day']
        if sha(item['frames_source']) != item['frames_sha256']:
            raise ValueError('Replayed optical sources changed')
        with gzip.open(item['frames_source'],'rt',encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream]
        conflicts = set(item.get('source_conflicts',[]))
        candidates, files, excluded = late_nodes(day,[r for r in rows if r.get('source_sha256') not in conflicts])
        day_data[day] = dict(tasks=candidates,files=files)
        if candidates:
            tasks.append(candidates[0])
        envelope_path=Path(item['frames_source']).parent/'envelope.json'
        if item.get('envelope_sha256') and sha(envelope_path)!=item['envelope_sha256']:
            raise ValueError('Observed envelope changed')
        envelope = read(envelope_path)['envelope']
        reports.append(dict(day=day,counts=item['counts'],private_slice_count=len(candidates),
            exclusions=excluded,envelope=envelope,
            conditional_square_50um_diameter=conditional_um(envelope,50.) if envelope else None,
            optical_validated_for_entire_day=False))
    if not tasks:
        raise ValueError('No chip has two source-supported private steady nodes')
    # Each private contributes one task to the shared family. Evolution adds
    # complete source-bound tasks and retains every prior record unchanged.
    framework = None
    generations = []
    for index in range(len(tasks)):
        framework = train_framework(tasks[:index+1],parent=framework)
        write(args.output/f'framework_generation_{index+1:02d}.json',framework)
        generations.append(framework['generation'])
    workflow = PrivateChipWorkflow(args.output/'offline_library.sqlite')
    models = []
    pending = []
    for day, data in day_data.items():
        for index, nodes in enumerate(data['tasks']):
            workflow.create(ChipContext(nodes[0].chip,nodes[0].domain,{'mode':'archival offline candidate'}))
            campaign = args.output/f'{day}_steady_campaign_{index:02d}.json'
            write(campaign,dict(schema='private-chip-steady-campaign-v1',shared=framework,
                nodes=[asdict(n) for n in nodes],source_files=data['files']))
            assessment = workflow.import_dynamic_campaign(campaign)
            archive = assessment['status']['steady_model_archive']
            controller = workflow.offline_steady_controller(archive)
            model = controller.model
            pending.append(dict(day=day,slice=index,model=model,archive_id=archive,campaign=str(campaign)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(evaluate_private,result,20261114+index,str(args.output),args.target_scope,args.duration_s)
            for index,result in enumerate(pending)]
        for job in as_completed(jobs):
            models.append(job.result())
    models.sort(key=lambda r:(r['day'],r['slice']))
    result = dict(schema='remeasured-shared-private-offline-control-v1',
        replay_source=str(args.replay/'completion.json'),replay_sha256=sha(args.replay/'completion.json'),
        framework_generations=generations,private_models=len(models),days=reports,
        simulation_duration_s=args.duration_s,
        model_files=[f"{m['day']}_private_{m['slice']:02d}.json" for m in models],
        trained_quality_scope='unvalidated_optical_candidate',
        physical_control_verified=False,all_original_frames_processed=False,hardware_operations=0)
    verify(protocol)
    write(args.output/'completion.json',result)
    print(json.dumps(dict(private_models=len(models),framework_generations=len(generations),hardware_operations=0)))


if __name__ == '__main__':
    main()
