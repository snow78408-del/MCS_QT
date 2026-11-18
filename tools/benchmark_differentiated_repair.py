"""Paired retrospective v1/v2 evaluation, with actual changed-action eligibility."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library import chip_specialization as old
from backend.pid_control.model_library import differentiated_dynamics as new
from backend.pid_control.model_library.trajectory_learning import RecordedSequence
from tools.benchmark_framework_rounds import private_split


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sequences',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(argv)
    all_rows=[RecordedSequence(**s) for s in json.loads(args.sequences.read_text(encoding='utf-8'))['sequences']]
    hashes=old.verify_sequence_sources(all_rows)
    groups={}
    for s in all_rows:groups.setdefault((s.measurement_domain,s.quality_scope),[]).append(s)
    eligible=[(key,rows) for key,rows in groups.items() if len({s.chip_group for s in rows})>=4
              and all(sum(s.chip_group==c for s in rows)>=4 for c in {s.chip_group for s in rows})]
    if len(eligible)!=1:raise ValueError('select one compatible four-chip cohort')
    cohort,rows=eligible[0];chips=sorted({s.chip_group for s in rows})
    args.output.mkdir(parents=True,exist_ok=False)
    write=lambda name,value:(args.output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    repo=Path(__file__).resolve().parents[1]
    files=[Path(__file__),Path(old.__file__),Path(new.__file__),repo/'backend/pid_control/model_library/controlled_dynamics.py',
           repo/'backend/pid_control/model_library/neural_prior.py',repo/'tools/benchmark_framework_rounds.py']
    code={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    for p in files:
        dest=args.output/'frozen_source'/p.relative_to(repo);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    write('protocol.json',dict(source_sha256=hashes,code_sha256=code,cohort=list(cohort),
        seeds=list(range(20261113,20261125)),shots=[2,3,4,6],prefix_s=300,
        evaluation_scope='retrospective development on previously inspected queries, not a fresh blind test',
        unchanged_validation_thresholds=dict(maximum_log_rmse=.03,maximum_baseline_ratio=.95),
        actual_new_experiments=0,hardware_operations=0))
    records=[]
    for ci,chip in enumerate(chips):
        training=[s for s in rows if s.chip_group!=chip];private=[s for s in rows if s.chip_group==chip]
        parents=dict(v1=old.train_shared_framework(training),v2=new.train_framework(training))
        for seed in range(20261113,20261125):
            split=private_split(private,seed+ci*100003);pool=split['adaptation']+split['unused'];q=split['query']
            for shots in [2,3,4,6]:
                if shots>len(pool):continue
                for family in ['v1','v2']:
                    item=dict(chip=chip,seed=seed,shots=shots,family=family,query_session=q.source_session,
                              validation_session=split['validation'][0].source_session,query_changed=new._changed(q))
                    try:
                        model=(old.specialize_chip if family=='v1' else new.specialize)(parents[family],pool[:shots])
                    except ValueError as error:
                        if str(error) not in ['nonconstant private excitation required','three valid private windows per capture required','no privately identified candidate']:raise
                        records.append(dict(**item,adaptation_failed=True,reason=str(error),changed_validation_passed=False,
                                            eligible_changed_query=False,action_response_identified=False));continue
                    validation=(old.validate_chip if family=='v1' else new.validate)(model,split['validation'])
                    changed_validation=any(new._changed(s) for s in split['validation'])
                    if family=='v1':
                        gate=dict(passed=validation['passed'],validated_directions=[np.log(np.asarray(e['flow'])/s.initial_flow).tolist()
                            for s in split['validation'] for e in s.inputs])
                    else:gate=validation
                    predictions=[]
                    for t,y in zip(q.end_times_s,q.lengths_px):
                        if t<=q.baseline_end_s or y is None:continue
                        p=(old.predict_chip if family=='v1' else new.predict)(model,q,t,known_through_s=t)
                        truth=math.log(y/q.baseline_px)
                        predictions.append(dict(end_s=t,error=p['prediction_log_ratio']-truth,hold_error=-truth,
                            supported=p['model_supported'] and p['prediction_bounded'],details=p.get('support_details',{})))
                    c=model['candidates'][model['selected_index']]
                    feat=(old.trajectory_features(q,q.end_times_s[-1],new.DynamicsSpec(**c['spec']),known_through_s=q.end_times_s[-1])
                          if family=='v1' else new.model_features(q,q.end_times_s[-1],c,known_through_s=q.end_times_s[-1]))
                    response_mean=float(feat @ c['mean']);response_std=math.sqrt(max(0.,float(feat @ np.asarray(c['covariance']) @ feat)))
                    eligible=bool(item['query_changed'] and changed_validation and validation['passed']
                                  and new.validated_input_direction(gate,q) and all(p['supported'] for p in predictions))
                    record=dict(**item,adaptation_failed=False,changed_validation_passed=bool(changed_validation and validation['passed']),
                        validation_log_rmse=validation.get('log_rmse'),validation_baseline_log_rmse=validation.get('baseline_log_rmse'),
                        eligible_changed_query=eligible,action_response_identified=bool(eligible and abs(response_mean)>2*response_std),
                        query_log_mse=float(np.mean([p['error']**2 for p in predictions])),
                        hold_log_mse=float(np.mean([p['hold_error']**2 for p in predictions])),predictions=predictions,
                        model_version=model['version'],selected_spec=c['spec'],basis_taus=c.get('basis_taus',[]))
                    records.append(record)
                    if validation['passed'] and changed_validation:
                        write(f'validated_{family}_{len(records):03d}.json',dict(model=model,validation=validation))
        print(json.dumps(dict(chip=chip,cases=len(records),v2_changed_passes=sum(r['family']=='v2' and r['changed_validation_passed'] for r in records))),flush=True)
    summary=[]
    for family in ['v1','v2']:
        rr=[r for r in records if r['family']==family];fitted=[r for r in rr if not r['adaptation_failed']]
        avg=lambda field:float(np.sqrt(np.mean([np.mean([r[field] for r in fitted if r['chip']==c])
                                              for c in chips if any(r['chip']==c for r in fitted)])))
        summary.append(dict(family=family,cases=len(rr),fitted=len(fitted),changed_validation_passes=sum(r['changed_validation_passed'] for r in rr),
            unique_changed_validation_captures=sorted({r['validation_session'] for r in rr if r['changed_validation_passed']}),
            eligible_changed_queries=sum(r['eligible_changed_query'] for r in rr),
            identified_changed_queries=sum(r['action_response_identified'] for r in rr),query_log_rmse=avg('query_log_mse'),hold_log_rmse=avg('hold_log_mse')))
    write('cases.json',records);write('results.json',dict(summary=summary,control_authorized=False,hardware_operations=0))
    if hashes!=old.verify_sequence_sources(all_rows) or code!={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}:
        raise ValueError('source changed; completion withheld')
    write('completion.json',dict(completed=True,source_unchanged=True,hardware_operations=0))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':main()
