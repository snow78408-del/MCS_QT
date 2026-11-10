"""Freeze an earlier selected profile; compare complete closed-loop outcomes."""
from __future__ import annotations

import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from backend.pid_control.predictive_feedback import ResidualFeedbackSettings
from tools.optimize_closed_loop_control import Scenario,scenarios,trial


def summarize(rows: list[dict]) -> dict:
    return dict(mean_late_mae_um=float(np.mean([r['late_mae_um'] for r in rows])),
        mean_late_band_fraction=float(np.mean([r['late_band_fraction'] for r in rows])),
        mean_first_hit_s=float(np.mean([r['first_three_window_hit_s'] if r['first_three_window_hit_s'] is not None else 660 for r in rows])),
        hit_cases=sum(r['first_three_window_hit_s'] is not None for r in rows),
        total_transactions=sum(r['transactions'] for r in rows),
        failed_proposals=sum(r['failed_proposals'] for r in rows),
        total_delivery_ul=np.sum([r['delivery_ul'] for r in rows],axis=0).tolist(),cases=rows)


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--historical-model',type=Path)
    parser.add_argument('--group',action='append',choices=['recheck','signed_restart','boundary','historical_formula'])
    args=parser.parse_args()
    if args.output.exists():parser.error('refuse overwrite')
    selected=json.loads(args.selection.read_text(encoding='utf-8'))
    settings=ResidualFeedbackSettings(**selected['settings'])
    profile=dict(schema='closed-loop-control-profile-v1',experimental_only=True,
        physical_performance_validated=False,settings=asdict(settings),
        global_workpoint_search=True,
        selection_sha256=hashlib.sha256(args.selection.read_bytes()).hexdigest(),
        use='baseline approach then tuned tracking; direct tuned tracking after measured workpoint handoff')
    cases=scenarios(True)
    # Additional stress combinations are evaluated, never used to reselect.
    stress=[replace(cases[i],name='signed-restart-'+str(i),restart_um=-.6-.2*(i%3),
        restart_tau_s=(15.,30.,45.)[i%3],noise_phase=2.+i*.3) for i in range(6)]
    boundary=[Scenario('boundary-'+str(i),q,-2.,60.,20.,1.,-.8,25.,.8,5,3.+i*.1)
        for i,q in enumerate(((20.,5.),(40.,20.),(50.,20.),(100.,25.),(150.,10.),(200.,25.)))]
    groups=[('recheck',cases),('signed_restart',stress),('boundary',boundary)]
    model_hash=None
    if args.historical_model:
        package=json.loads(args.historical_model.read_text(encoding='utf-8'))
        coefficients=tuple(package['steady_model']['coefficients'])
        model_hash=hashlib.sha256(args.historical_model.read_bytes()).hexdigest()
        empirical=[Scenario('historical-formula-'+str(i),(50.,20.),target-67.06568188850041,
            tau,delay,1.,-.8,20.,.3,5,4.+i*.1,baseline_um=67.06568188850041,
            nominal_coefficients=coefficients) for i,(target,tau,delay) in enumerate(
                ((65.5,30.,0.),(65.5,90.,30.),(68.5,30.,0.),(72.5,30.,0.),(64.,30.,0.),(63.,60.,20.)))]
        groups.append(('historical_formula',empirical))
    if args.group:groups=[(name,group) for name,group in groups if name in args.group]
    args.output.mkdir(parents=True);(args.output/'sources').mkdir()
    for source in (Path(__file__),Path('tools/optimize_closed_loop_control.py'),
        Path('backend/pid_control/predictive_feedback.py'),Path('backend/pid_control/actuation.py')):
        shutil.copyfile(source,args.output/'sources'/source.name)
    (args.output/'tracking_profile.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
    protocol=dict(synthetic_only=True,hardware_accessed=False,selection_frozen_before_this_evaluation=True,
        profile=profile,artificial_transaction_cap=None,fluid_is_reported_not_used_to_truncate_offline_score=True,
        historical_model_sha256=model_hash,
        cases={name:[asdict(c) for c in group] for name,group in groups},
        limitations=['Artificial dynamics, no physical performance claim',
            'Source dates have been inspected; not an external blind test',
            'Only6flow boundary starts, not a universal range guarantee',
            '660s simulations can exceed a1mL syringe; actual campaigns must use confirmed remaining fluid'])
    (args.output/'protocol.json').write_text(json.dumps(protocol,indent=2),encoding='utf-8')
    results={}
    for name,group in groups:
        a=[trial(c,ResidualFeedbackSettings()) for c in group]
        b=[trial(c,settings,scheduled=True,allocate_encoded=True,global_workpoint_search=True) for c in group]
        results[name]=dict(baseline=summarize(a),optimized=summarize(b))
        print(json.dumps(dict(group=name,**{k:{x:y for x,y in v.items() if x!='cases'} for k,v in results[name].items()})),flush=True)
    (args.output/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')


if __name__=='__main__':main()
