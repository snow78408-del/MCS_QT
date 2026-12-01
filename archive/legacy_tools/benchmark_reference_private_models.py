"""Reference-only static prediction and offline control, with explicit Q2 context."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.orchestrator.private_chip import PrivateChipWorkflow
from backend.pid_control.model_library.models import ChipContext, valid_flows
from backend.pid_control.model_library.steady_specialization import SteadyNode, predict, train_framework
from backend.vision.review_coordinates import bounded_channel_view, source_channel_length_ratios
from tools.audit_reviewed_recognition import load_original, sha
from tools.build_remeasured_private_models import simulated_targets, write
from tools.offline_provenance import control_sources, freeze, verify


def measurements(path, fixed_q2):
    rows=json.loads(path.read_text(encoding='utf-8'))
    values=[]
    for row in rows:
        source=Path(row['source'])
        if sha(source)!=row['source_sha256']:
            raise ValueError('Reference original changed')
        raw=load_original(source)
        view,transform,_=bounded_channel_view(raw,row['walls'])
        ratios=source_channel_length_ratios(row['references'],transform,view.shape)
        if ratios:
            values.append(dict(flow=(float(row['q1']),float(row.get('q2',fixed_q2))),
                ratio=float(np.mean(ratios)),source=row['source'],sha256=row['source_sha256'],
                target_s=row['target_s']))
    return values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fixed-q2',type=float,required=True,
                        help='Explicit registered fixed water setting; not inferred from an image')
    args=parser.parse_args()
    if not math.isfinite(args.fixed_q2) or args.fixed_q2<=0:
        parser.error('positive recorded Q2 required')
    root=Path('E:/MCS_QT_Data/analysis')
    v5=root/'recognition_feedback_20261114_v5'
    specifications=[('20261105',root/'measurement_control_20261114_v1/nov5_prefix_training.json',
        root/'measurement_control_20261114_v1/nov5_prefix_validation.json','reviewed_optical_candidate'),
        ('20261112',v5/'nov12_training.json',v5/'nov12_supplementary_validation.json','reviewed_optical_candidate'),
        ('20261113',v5/'nov13_training.json',v5/'nov13_supplementary_validation.json','unvalidated_optical_candidate')]
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=freeze(args.output,[Path(__file__),Path(__file__).with_name('build_remeasured_private_models.py'),
        *control_sources(),*[p for _,train,test,_ in specifications for p in (train,test)]])
    data=[]
    for day,calibration,validation,quality in specifications:
        train,test=measurements(calibration,args.fixed_q2),measurements(validation,args.fixed_q2)
        if {r['sha256'] for r in train}&{r['sha256'] for r in test}:
            raise ValueError('Static prediction validation must use different original images')
        grouped=defaultdict(list)
        for row in train:
            if valid_flows(row['flow']):
                grouped[row['flow']].append(row)
        warmup=[]
        for flow,block in grouped.items():
            end=max(r['target_s'] for r in block)
            warmup.extend(r['sha256'] for r in block if r['target_s']<end-30.)
            grouped[flow]=[r for r in block if r['target_s']>=end-30.]
        nodes=[SteadyNode('candidate_daily_chip_'+day,'reference-subset-complete-length/source-inner-width',flow,
            float(np.mean([r['ratio'] for r in block])),
            float(np.std([r['ratio'] for r in block],ddof=1)/math.sqrt(len(block))) if len(block)>1 else .02,
            tuple(r['sha256'] for r in block),quality) for flow,block in sorted(grouped.items())]
        data.append(dict(day=day,nodes=nodes,test=test,files={r['sha256']:r['source'] for r in train},
            warmup_originals_excluded=warmup,
            sources={str(calibration):sha(calibration),str(validation):sha(validation)}))
    outputs=[]
    workflow=PrivateChipWorkflow(args.output/'reference_candidate_library.sqlite')
    for quality in sorted({d['nodes'][0].quality_scope for d in data}):
        cohort=[d for d in data if d['nodes'][0].quality_scope==quality]
        reserved=tuple(r['sha256'] for d in cohort for r in d['test'])
        shared=train_framework([d['nodes'] for d in cohort],reserved_sources=reserved)
        write(args.output/f'{quality}_framework.json',shared)
        for index,d in enumerate(cohort):
            nodes=d['nodes']
            workflow.create(ChipContext(nodes[0].chip,nodes[0].domain,{'source':'registered reference subset offline'}))
            campaign=args.output/f"{d['day']}_campaign.json"
            write(campaign,dict(schema='private-chip-steady-campaign-v1',shared=shared,
                nodes=[asdict(n) for n in nodes],source_files=d['files']))
            assessed=workflow.import_dynamic_campaign(campaign)
            controller=workflow.offline_steady_controller(assessed['status']['steady_model_archive'])
            model=controller.model
            errors=[]
            for row in d['test']:
                q1,q2=row['flow']
                if q2!=model['q2'] or not min(model['q1'])<=q1<=max(model['q1']):
                    errors.append(dict(source=row['source'],status='outside_private_slice'))
                else:
                    value,uncertainty=predict(model,q1)
                    errors.append(dict(source=row['source'],status='predicted',reference_ratio=row['ratio'],
                        predicted_ratio=value,relative_error=value/row['ratio']-1.,uncertainty_log=uncertainty))
            scored=[r['relative_error'] for r in errors if r['status']=='predicted']
            result=dict(day=d['day'],quality_scope=quality,model=model,
                static_holdout=dict(source_originals=len(errors),scored=len(scored),
                    mean_absolute_relative_error=float(np.mean(np.abs(scored))) if scored else None,
                    p95_absolute_relative_error=float(np.percentile(np.abs(scored),95)) if scored else None,
                    records=errors),simulation=simulated_targets(model,20261114+index),source_sha256=d['sources'],
                reference_subset_not_full_population=True,q2_context=args.fixed_q2,
                flow_evidence='registered fixed-Q2 labels; not independent measured physical flow',
                physical_control_verified=False,
                validation_scope='source-disjoint reused development references, not a fresh blind study',
                calibration_scope='last thirty seconds of available calibration originals per flow; not proof of physical equilibrium',
                warmup_originals_excluded=d['warmup_originals_excluded'],
                heldout_plant_simulation=simulated_targets(model,20261114+index,plant_records=d['test']),
                heldout_residual_stress=simulated_targets(model,20261114+index,plant_records=d['test'],recorded_noise=True))
            write(args.output/f"{d['day']}_results.json",result)
            outputs.append(dict(day=d['day'],static_holdout={k:v for k,v in result['static_holdout'].items() if k!='records'},
                simulated_rounds=len(result['simulation']['rounds']),
                simulated_passed=sum(r['passed'] for r in result['simulation']['rounds']),
                heldout_plant_rounds=len(result['heldout_plant_simulation']['rounds']),
                heldout_plant_passed=sum(r['passed'] for r in result['heldout_plant_simulation']['rounds']),
                heldout_residual_rounds=len(result['heldout_residual_stress']['rounds']),
                heldout_residual_passed=sum(r['passed'] for r in result['heldout_residual_stress']['rounds'])))
    verify(protocol)
    write(args.output/'completion.json',dict(results=outputs,hardware_operations=0,physical_control_verified=False))
    print(json.dumps(outputs))


if __name__=='__main__':
    main()
