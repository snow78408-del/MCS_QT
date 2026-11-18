"""Offline capture-disjoint early stopping, regularization and update selection."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.regularized_trajectory import (
    default_candidates, equal_chip_rmse, fit_regularized_prior, persistence_validation_rows,
    split_training_captures, validation_predictions, zero_nominal_reference,
)
from backend.pid_control.model_library.session_corpus import read_json, sha256
from backend.pid_control.model_library.storage import ModelLibrary
from backend.pid_control.model_library.trajectory_learning import (
    KernelPrior, NeuralTrajectoryPrior, RecordedSequence, fit_kernel_prior, replay_sequence,
)
from tools.benchmark_library_architecture import source_hashes


def write(path: Path, value) -> None:
    with path.open('x',encoding='utf-8') as stream:
        stream.write(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def score_validation(rows, members, method):
    return equal_chip_rmse([r for s in members for r in validation_predictions(s,rows,method=method)])


def choose_on_training_captures(training, seed, maximum_iterations):
    inner,valid=split_training_captures(training,seed=seed+17)
    baseline=equal_chip_rmse([r for s in valid for r in persistence_validation_rows(s)])
    kernel=fit_kernel_prior(inner)
    kernel['training_sessions']=sorted({s.source_session for s in inner})
    pure_ema=zero_nominal_reference(inner)
    scores={'persistence':baseline,'pure_ema':score_validation(pure_ema,valid,'residual_ema'),
            'kernel_residual':score_validation(kernel,valid,'residual_ema')}
    modes={'persistence':'persistence','pure_ema':'residual_ema','kernel_residual':'residual_ema'}
    evidence={}
    inner_models={'kernel_residual':kernel,'pure_ema':pure_ema}
    for name,settings in default_candidates(maximum_iterations).items():
        model,trace=fit_regularized_prior(inner,settings=settings,seed=seed,validation=valid)
        inner_models[name]=model
        scores[name]=trace['validation_log_rmse']
        modes[name]=trace['selected_method']
        evidence[name]=trace
    best_neural=min(evidence,key=lambda key:scores[key])
    winner=min(scores,key=scores.get)
    trace=dict(seed=seed,inner_fit_sessions=sorted({s.source_session for s in inner}),
        validation_sessions=sorted({s.source_session for s in valid}),
        outer_training_chips=sorted({s.chip_group for s in training}),
        validation_chip_groups=sorted({s.chip_group for s in valid}),scores=scores,modes=modes,
        selected_neural=best_neural,selected_with_baseline=winner,neural=evidence,
        validation_scope='same_training_chip_whole_capture',outer_test_used_for_selection=False)
    return trace,inner_models


def refit(training, choice, seed, maximum_iterations, names):
    models={}
    settings=default_candidates(maximum_iterations)
    for name in names:
        if name=='persistence':
            continue
        if name=='pure_ema':
            model=zero_nominal_reference(training)
        elif name=='kernel_residual':
            model=fit_kernel_prior(training)
            model['training_sessions']=sorted({s.source_session for s in training})
        else:
            model,_=fit_regularized_prior(training,settings=settings[name],seed=seed,
                iterations=choice['neural'][name]['selected_iterations'])
        models[name]=model
    return models


def fold_job(job):
    import torch
    torch.set_num_threads(1)
    members=[RecordedSequence(**s) for s in job['members']]
    seed,chip=job['seed'],job['chip']
    training=[s for s in members if s.chip_group!=chip] if chip else members
    testing=[s for s in members if s.chip_group==chip] if chip else []
    directory=Path(job['output'])
    directory.mkdir(exist_ok=False)
    choice,inner_models=choose_on_training_captures(training,seed,job['maximum_iterations'])
    assert not set(choice['inner_fit_sessions']) & set(choice['validation_sessions'])
    assert chip not in choice['outer_training_chips']
    if chip:
        names=['pure_ema','kernel_residual',*default_candidates(job['maximum_iterations'])]
    else:
        names=sorted({choice['selected_neural'],choice['selected_with_baseline']}-{'persistence'})
    models=refit(training,choice,seed,job['maximum_iterations'],names)
    rows=[]
    if chip:
        # The reference models are loaded only after inner selection is frozen.
        previous=read_json(Path(job['reference'])/f'updates_120_seed_{seed}'/'models.json')['fold_models']
        original=next(m for m in previous if m['measurement_domain']==members[0].measurement_domain
            and set(m['training_sequences'])=={s.sequence_id for s in training})
        models['neural120']=original
        methods={'persistence':('kernel_residual','persistence'),
            'pure_ema':('pure_ema','residual_ema'),
            'kernel_residual':('kernel_residual','residual_ema'),
            'neural120_bayes':('neural120','bayesian_private'),
            'neural120_residual':('neural120','residual_ema')}
        methods.update({name:(name,choice['modes'][name]) for name in default_candidates(job['maximum_iterations'])})
        neural=choice['selected_neural']
        winner=choice['selected_with_baseline']
        methods['selected_neural']=(neural,choice['modes'][neural])
        methods['selected_with_baseline']=(winner if winner!='persistence' else 'kernel_residual',choice['modes'][winner])
        for sequence in testing:
            for label,(name,mode) in methods.items():
                payload=models[name]
                model=NeuralTrajectoryPrior(payload) if payload['schema']=='recorded-neural-prior-v1' else KernelPrior(payload)
                for row in replay_sequence(sequence,model,method=mode):
                    row.update(model=label,seed=seed,measurement_domain=sequence.measurement_domain,
                        quality_scope=sequence.quality_scope,training_groups=payload['training_chips'])
                    rows.append(row)
    write(directory/'selection.json',choice)
    write(directory/'inner_models.json',inner_models)
    write(directory/'refit_models.json',models)
    with (directory/'predictions.ndjson').open('x',encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row,allow_nan=False)+'\n')
    write(directory/'completion.json',dict(seed=seed,heldout_chip=chip,predictions=len(rows),control_authorized=False))
    print(json.dumps(dict(stage='fold_complete',seed=seed,chip=chip,selected=choice['selected_with_baseline'],
        selected_neural=choice['selected_neural'])),flush=True)
    return dict(directory=str(directory),seed=seed,chip=chip,choice=choice)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training',type=Path,required=True)
    parser.add_argument('--reference-extension',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--maximum-iterations',type=int,default=400)
    parser.add_argument('--seeds',type=int,nargs='+',default=[421,422,423])
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--database',type=Path)
    parser.add_argument('--register',action='store_true')
    args=parser.parse_args(argv)
    if not 20<=args.maximum_iterations<=400 or not 1<=args.workers<=2 or len(set(args.seeds))!=len(args.seeds):
        parser.error('bounded iterations, one/two workers and distinct seeds required')
    if args.register and args.database is None:
        parser.error('--register requires --database')
    if not (args.training/'completion.json').is_file() or not (args.reference_extension/'completion.json').is_file():
        raise ValueError('completed recorded data and training references required')
    source=args.training/'sequences.json'
    reference_protocol=read_json(args.reference_extension/'protocol.json')
    if reference_protocol['source_sha256']!=sha256(source):
        raise ValueError('reference dataset differs from this fixed comparison')
    members=[RecordedSequence(**s) for s in read_json(source)['sequences']]
    cohorts=defaultdict(list)
    for s in members:
        cohorts[(s.measurement_domain,s.quality_scope)].append(s)
    eligible,rejected=[],[]
    for (domain,quality),group in cohorts.items():
        counts=Counter(s.chip_group for s in group)
        if len(counts)<4 or min(counts.values())<3:
            rejected.append(dict(domain=domain,quality_scope=quality,chip_groups=len(counts),
                reason='four_chips_and_three_captures_per_chip_required_for_this_design'))
        else:
            eligible.append(group)
    if not eligible:
        raise ValueError('no cohort supports the unchanged outer and inner identity constraints')
    hashes=source_hashes()
    repo=Path(__file__).resolve().parents[1]
    hashes[str(Path(__file__).relative_to(repo))]=sha256(Path(__file__))
    inputs={str(source):sha256(source)}
    for seed in args.seeds:
        path=args.reference_extension/f'updates_120_seed_{seed}'/'models.json'
        inputs[str(path)]=sha256(path)
    metadata={}
    for s in members:
        metadata.update(s.source_sha256)
    if any(sha256(Path(path))!=h for path,h in metadata.items()):
        raise ValueError('recorded source metadata changed')
    args.output.mkdir(parents=True,exist_ok=False)
    for name in hashes:
        path=args.output/'frozen_source'/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes((repo/name).read_bytes())
    write(args.output/'protocol.json',dict(schema='capture-nested-regularization-v1',source_sha256=hashes,
        input_sha256=inputs,seeds=args.seeds,candidates={k:asdict(v) for k,v in default_candidates(args.maximum_iterations).items()},
        maximum_iterations=args.maximum_iterations,outer_split='whole_chip',inner_split='whole_capture_within_training_chip',
        inner_validation_chip_disjoint=False,outer_test_used_for_selection=False,previously_observed_outer_test=True,
        synthetic_training_samples=0,rejected=rejected,default_model_replaced=False,control_authorized=False))
    if args.register:
        with sqlite3.connect(args.database.resolve(strict=True).as_uri()+'?mode=ro',uri=True) as db, \
                sqlite3.connect(args.output/'library_before.sqlite3') as backup:
            db.backup(backup)
    jobs=[]
    for i,group in enumerate(eligible):
        for seed in args.seeds:
            for j,chip in enumerate([*sorted({s.chip_group for s in group}),None]):
                jobs.append(dict(members=[asdict(s) for s in group],seed=seed,chip=chip,maximum_iterations=args.maximum_iterations,
                    output=str(args.output/f'cohort_{i}_seed_{seed}_fold_{j}'),reference=str(args.reference_extension)))
    runs,failures=[],[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        future_jobs={pool.submit(fold_job,job):job for job in jobs}
        for future in as_completed(future_jobs):
            job=future_jobs[future]
            try:
                runs.append(future.result())
            except Exception as error:
                failures.append(dict(seed=job['seed'],chip=job['chip'],error=repr(error)))
                print(json.dumps(failures[-1]),flush=True)
    write(args.output/'runs.json',dict(runs=runs,failures=failures))
    if failures:
        raise RuntimeError('one or more tuning fits failed; results preserved and no completion granted')
    rows=[]
    for run in runs:
        if run['chip'] is not None:
            with (Path(run['directory'])/'predictions.ndjson').open(encoding='utf-8') as stream:
                rows.extend(json.loads(line) for line in stream)
    summaries=[]
    for domain,quality in sorted({(r['measurement_domain'],r['quality_scope']) for r in rows}):
        for label in sorted({r['model'] for r in rows}):
            for horizon in (10.,30.,60.):
                scores=[]
                for seed in args.seeds:
                    selected=[r for r in rows if r['model']==label and r['horizon_s']==horizon and r['seed']==seed
                        and r['measurement_domain']==domain and r['quality_scope']==quality]
                    scores.append(dict(seed=seed,log_rmse=equal_chip_rmse(selected),
                        predictions=sum(r['error'] is not None for r in selected)))
                summaries.append(dict(model=label,measurement_domain=domain,quality_scope=quality,horizon_s=horizon,
                    mean_seed_log_rmse=float(np.mean([s['log_rmse'] for s in scores])),
                    std_seed_log_rmse=float(np.std([s['log_rmse'] for s in scores])),per_seed=scores))
    if (any(sha256(repo/name)!=h for name,h in hashes.items())
            or any(sha256(Path(name))!=h for name,h in {**inputs,**metadata}.items())):
        raise ValueError('source changed during tuning')
    write(args.output/'summary.json',dict(summary=summaries,rejected=rejected,previously_observed_outer_test=True,
        inner_validation_scope='whole_capture_within_training_chips',control_authorized=False))
    if args.register:
        library=ModelLibrary(args.database)
        registered=[]
        for run in runs:
            if run['chip'] is not None:
                continue
            directory=Path(run['directory'])
            models=read_json(directory/'refit_models.json')
            for name,model in models.items():
                registered.append(library.archive(dict(kind='recorded_research_model',model=model,candidate=name,
                    study='capture-nested-regularization-v1',seed=run['seed'],protocol=str(args.output/'protocol.json'),
                    protocol_sha256=sha256(args.output/'protocol.json'),source_corpus_sha256=sha256(source),control_authorized=False)))
            registered.append(library.archive(dict(kind='recorded_selection_policy',selection=run['choice'],models=list(models),
                source=str(directory/'refit_models.json'),source_sha256=sha256(directory/'refit_models.json'),control_authorized=False)))
        with sqlite3.connect((args.output/'library_before.sqlite3').as_uri()+'?mode=ro',uri=True) as old, \
                sqlite3.connect(args.database.resolve().as_uri()+'?mode=ro',uri=True) as new:
            preserved={t:sorted(old.execute('SELECT * FROM '+t).fetchall())==sorted(new.execute('SELECT * FROM '+t).fetchall())
                for t in ('models','experiments','contexts','snapshots')}
            before=dict(old.execute('SELECT id,payload FROM archives').fetchall())
            after=dict(new.execute('SELECT id,payload FROM archives').fetchall())
            preserved['previous_archives']=all(after.get(k)==v for k,v in before.items())
        if not all(preserved.values()):
            raise ValueError('original library state changed')
        write(args.output/'registration.json',dict(archive_ids=registered,preserved=preserved,default_model_replaced=False))
    write(args.output/'completion.json',dict(jobs=len(runs),failures=0,predictions=len(rows),
        source_unchanged=True,registered=args.register,control_authorized=False))
    print(json.dumps(dict(stage='complete',summary_30s=[s for s in summaries if s['horizon_s']==30.]),indent=2),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
