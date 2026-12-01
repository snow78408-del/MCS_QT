"""Offline controlled block models: calibrate on captures, predict another step."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import itertools
import json
import math
from pathlib import Path
import sqlite3
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.controlled_dynamics import (
    calibrate_private,candidate_specs,dynamic_features,fit_dynamic_prior,isolated_step,predict_private,
)
from backend.pid_control.model_library.session_corpus import read_json,sha256
from backend.pid_control.model_library.storage import ModelLibrary
from backend.pid_control.model_library.trajectory_learning import RecordedSequence
from tools.benchmark_library_architecture import source_hashes


def write(path,value):
    with path.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def balanced_rmse(rows):
    curves,chips=defaultdict(list),defaultdict(list)
    for r in rows:
        if r['error'] is not None:
            curves[(r['chip_group'],r['sequence_id'])].append(r['error']**2)
    for (chip,_),errors in curves.items():
        chips[chip].append(float(np.mean(errors)))
    return math.sqrt(float(np.mean([np.mean(v) for v in chips.values()]))) if chips else None


def select_priors(training):
    groups=defaultdict(list)
    for s in training:
        groups[s.chip_group].append(s)
    inner,valid=[],[]
    for chip,members in sorted(groups.items()):
        ordered=sorted(members,key=lambda s:s.source_session)
        if len(ordered)<3:
            raise ValueError('three outer-training captures per chip required for selection')
        inner+=ordered[:-1]
        valid.append(ordered[-1])
    candidates=[]
    for spec in candidate_specs():
        prior=fit_dynamic_prior(inner,spec)
        errors=[]
        for s in valid:
            for end in (30.,60.,120.):
                i=next(j for j,t in enumerate(s.end_times_s) if t==end)
                value=s.lengths_px[i]
                prediction=float(dynamic_features(s,end,spec) @ np.asarray(prior['mean']))
                errors.append(dict(sequence_id=s.sequence_id,chip_group=s.chip_group,
                    error=None if value is None else prediction-math.log(value/s.baseline_px)))
        candidates.append(dict(spec=asdict(spec),score=balanced_rmse(errors)))
    ranked=sorted(candidates,key=lambda x:x['score'])
    selected=[]
    signatures=set()
    for item in ranked:
        signature=(item['spec']['placement'],item['spec']['tau_s'],item['spec']['quadratic'])
        if signature in signatures:
            continue
        signatures.add(signature)
        selected.append(item)
        if len(selected)==3:
            break
    from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
    models=[fit_dynamic_prior(training,DynamicsSpec(**s['spec'])) for s in selected]
    return models,dict(inner_fit_sessions=[s.source_session for s in inner],validation_sessions=[s.source_session for s in valid],
        validation_scope='whole_capture_within_training_chip',ranked_candidates=ranked,selected=selected,
        outer_query_used_for_selection=False)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--database',type=Path)
    parser.add_argument('--register',action='store_true')
    args=parser.parse_args(argv)
    if not (args.training/'completion.json').is_file() or args.register and args.database is None:
        raise ValueError('completed real corpus required; registration requires an existing database')
    source=args.training/'sequences.json'
    all_sequences=[RecordedSequence(**s) for s in read_json(source)['sequences']]
    sequences=[s for s in all_sequences if isolated_step(s)]
    excluded=[dict(sequence_id=s.sequence_id,reason='not_an_isolated_registered_step') for s in all_sequences if not isolated_step(s)]
    repo=Path(__file__).resolve().parents[1]
    hashes=source_hashes()
    hashes[str(Path(__file__).relative_to(repo))]=sha256(Path(__file__))
    args.output.mkdir(parents=True,exist_ok=False)
    for name in hashes:
        dest=args.output/'frozen_source'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes((repo/name).read_bytes())
    write(args.output/'protocol.json',dict(schema='independent-private-action-benchmark-v1',source=str(source),
        source_sha256=sha256(source),code_sha256=hashes,shots=[0,1,2],prefix_s=[60.,300.],
        seeds=[421,422,423],target_windows=[10.,30.,60.,120.,300.],excluded=excluded,
        source_recording_chronology_proven=False,scope='capture_disjoint_retrospective_few_shot',
        query_post_step_observations=0,previously_observed_outer_test=True,synthetic_training_samples=0,control_authorized=False))
    if args.register:
        with sqlite3.connect(args.database.resolve(strict=True).as_uri()+'?mode=ro',uri=True) as db, \
                sqlite3.connect(args.output/'library_before.sqlite3') as backup:
            db.backup(backup)
    cohorts=defaultdict(list)
    for s in sequences:
        cohorts[(s.measurement_domain,s.quality_scope)].append(s)
    rows,folds,final_banks=[],[],[]
    calibration_failures=[]
    for (domain,quality),members in cohorts.items():
        if len({s.chip_group for s in members})<2:
            excluded+= [dict(sequence_id=s.sequence_id,reason='no_other_chip_shared_fit') for s in members]
            continue
        final,selection=select_priors(members)
        final_banks.append(dict(domain=domain,quality_scope=quality,models=final,selection=selection,control_authorized=False))
        for chip in sorted({s.chip_group for s in members}):
            train=[s for s in members if s.chip_group!=chip]
            private=[s for s in members if s.chip_group==chip]
            priors,selection=select_priors(train)
            assert chip not in priors[0]['training_chips']
            for query in private:
                others=[s for s in private if s.source_session!=query.source_session]
                for shots in (0,1,2):
                    for prefix in ((60.,) if shots==0 else (60.,300.)):
                        for seed in ((421,) if shots==0 else (421,422,423)):
                            combos=list(itertools.combinations(others,shots))
                            if not combos:
                                continue
                            key=int(hashlib.sha256(f'{query.sequence_id}/{seed}/{shots}'.encode()).hexdigest()[:12],16)
                            calibration=list(combos[key%len(combos)])
                            assert not {query.source_session}&{s.source_session for s in calibration}
                            calibrated=True
                            try:
                                states=[calibrate_private(m,calibration,seconds=prefix) for m in priors]
                            except ValueError as error:
                                if str(error)!='three completed private windows required':
                                    raise
                                calibrated=False
                                calibration_failures.append(dict(query=query.sequence_id,shots=shots,prefix_s=prefix,seed=seed,
                                    calibration_sessions=[s.source_session for s in calibration],reason=str(error)))
                                states=[calibrate_private(m,[]) for m in priors]
                            ranking=sorted(range(len(states)),key=lambda i:states[i]['calibration_preupdate_rmse'] or 0.)
                            top,second=ranking[:2]
                            score_a=states[top]['calibration_preupdate_rmse']
                            score_b=states[second]['calibration_preupdate_rmse']
                            resolved=shots>0 and calibrated and (score_b-score_a)/max(score_b,1e-12)>=.1
                            evidence=[]
                            for s in calibration if calibrated else []:
                                evidence.extend(math.log(v/s.baseline_px) for t,v in zip(s.end_times_s,s.lengths_px) if t<=prefix and v is not None)
                            constant=float(np.mean(evidence)) if evidence else 0.
                            for end in (10.,30.,60.,120.,300.):
                                index=next(i for i,t in enumerate(query.end_times_s) if t==end)
                                predicted=predict_private(states[0],query,end)
                                shared=predict_private(calibrate_private(priors[0],[]),query,end)
                                gated=predict_private(states[top],query,end)
                                values=dict(zero_change=0.,shared_best=shared['prediction_log_ratio'],
                                    private_best=predicted['prediction_log_ratio'],private_constant=constant,
                                    private_mode_gate=gated['prediction_log_ratio'] if resolved and gated['model_supported'] else 0.)
                                # No query label was consumed by fitting, calibration or expert selection.
                                observed=query.lengths_px[index]
                                truth=math.log(observed/query.baseline_px) if observed is not None else None
                                for method,value in values.items():
                                    supported=(gated if method=='private_mode_gate' else predicted)['model_supported'] if shots else shared['shared_input_supported']
                                    rows.append(dict(domain=domain,quality_scope=quality,chip_group=chip,
                                        sequence_id=query.sequence_id,query_session=query.source_session,method=method,
                                        shots=shots,prefix_s=prefix,seed=seed,horizon_s=end,prediction_log_ratio=value,
                                        observed_log_ratio=truth,error=None if truth is None else value-truth,
                                        model_supported=supported,shared_input_supported=predicted['shared_input_supported'],
                                        private_direction_supported=predicted['private_direction_supported'],
                                        calibration_sessions=[s.source_session for s in calibration],
                                        calibration_sequences=[s.sequence_id for s in calibration],
                                        calibration_succeeded=calibrated,calibration_sessions_used=[s.source_session for s in calibration] if calibrated else [],
                                        training_groups=priors[0]['training_chips'],mode_resolved=resolved,
                                        selected_spec=priors[top]['spec'] if resolved else None,
                                        query_post_step_observations=0,control_authorized=False))
            folds.append(dict(domain=domain,chip=chip,selection=selection,priors=priors))
            print(json.dumps(dict(stage='chip_complete',chip=chip,domain=domain,predictions=len(rows))),flush=True)
    write(args.output/'fold_models.json',folds)
    write(args.output/'final_banks.json',final_banks)
    with (args.output/'predictions.ndjson').open('x',encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
    summary=[]
    for domain in sorted({r['domain'] for r in rows}):
        for shots in (0,1,2):
            for prefix in ((60.,) if shots==0 else (60.,300.)):
                for horizon in (10.,30.,60.,120.,300.):
                    for method in sorted({r['method'] for r in rows}):
                        selected=[r for r in rows if r['domain']==domain and r['shots']==shots and r['prefix_s']==prefix
                            and r['horizon_s']==horizon and r['method']==method]
                        covered=[r for r in selected if r['model_supported']]
                        summary.append(dict(domain=domain,shots=shots,prefix_s=prefix,horizon_s=horizon,method=method,
                            chip_equal_log_rmse=balanced_rmse(selected),supported_chip_equal_log_rmse=balanced_rmse(covered),
                            predictions=sum(r['error'] is not None for r in selected),supported_predictions=sum(r['error'] is not None for r in covered),
                            mode_resolved_predictions=sum(r['mode_resolved'] for r in selected)))
    write(args.output/'summary.json',dict(summary=summary,excluded=excluded,calibration_failures=calibration_failures,query_post_step_observations=0,
        temporal_order_not_proven=True,physical_size_validated=False,control_authorized=False))
    if any(sha256(repo/name)!=h for name,h in hashes.items()) or sha256(source)!=read_json(args.output/'protocol.json')['source_sha256']:
        raise ValueError('source changed during benchmark')
    if args.register:
        library=ModelLibrary(args.database)
        ids=[library.archive(dict(kind='controlled_response_bank',bank=bank,source=str(args.output/'final_banks.json'),
            source_sha256=sha256(args.output/'final_banks.json'),control_authorized=False)) for bank in final_banks]
        write(args.output/'registration.json',dict(archive_ids=ids,default_controller_replaced=False))
    write(args.output/'completion.json',dict(predictions=len(rows),eligible_steps=len(sequences),
        banks=len(final_banks),source_unchanged=True,registered=args.register,control_authorized=False))
    print(json.dumps(dict(steps=len(sequences),predictions=len(rows),banks=len(final_banks))),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
