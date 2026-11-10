"""Compare a further offline refinement to the previously selected controller."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import importlib.util
from pathlib import Path
import os
import sys

from backend.pid_control.predictive_feedback import PredictiveFeedbackController
from backend.pump_hardware.service import PumpHardwareService
from tools.offline_fluctuating_control import Case,load_wave,read,simulate,write


def raw_controller(path: Path):
    name='backend.pid_control._refinement_baseline'
    spec=importlib.util.spec_from_file_location(name,path)
    if spec is None or spec.loader is None:raise ValueError('baseline source unavailable')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return module.PredictiveFeedbackController


def run(args) -> None:
    def forbidden(*a,**k):raise AssertionError('hardware construction forbidden')
    PumpHardwareService.__init__=forbidden
    before=raw_controller(args.baseline_source)
    original=read(args.previous/'paired_v2/results.json')['cases']
    waves={name:load_wave(args.data_root/name) for name in {r['after']['wave_source'] for r in original}}
    specs=[dict(name=r['name'],split='previous_development' if i<4 else 'previous_chronological',
        case=r['after']['case'],wave_source=r['after']['wave_source']) for i,r in enumerate(original)]
    stress=[Case('stress-slow-positive',1.5,90.,25.,.85,-2.,90.,.001,41.,.01),
        Case('stress-reversed-positive-target',1.5,50.,15.,1.1,.8,50.,0.,47.,-.01),
        Case('stress-drifting-lower-target',-2.5,40.,10.,.9,-1.2,55.,.003,53.,.01),
        Case('stress-fast-lower-target',-3.,20.,0.,1.2,-.7,25.,-.002,59.,-.02)]
    last_wave=original[-1]['after']['wave_source']
    specs.extend(dict(name=s.name,split='additional_parameter_stress',case=asdict(s),wave_source=last_wave) for s in stress)
    protocol_path=args.output/'protocol.json'
    if not args.output.exists():
        args.output.mkdir(parents=True)
        write(protocol_path,dict(hardware_requested=False,physical_counterfactual_replay=False,
            all_cases_declared_before_run=specs,waves=waves,
            coefficients=read(args.previous/'paired_v2/protocol.json')['coefficients'],
            baseline_source_sha256=hashlib.sha256(args.baseline_source.read_bytes()).hexdigest(),
            source_policy='same valid post-pump sources; outlet-fault episode excluded; no monotonic filtering',
            interpretation='all cases reuse known source waves; new parameter combinations are not independent or blind experiments'))
    protocol=read(protocol_path)
    if protocol['baseline_source_sha256']!=hashlib.sha256(args.baseline_source.read_bytes()).hexdigest():
        raise ValueError('frozen baseline source changed')
    by_name={s['name']:s for s in protocol['all_cases_declared_before_run']}
    selected=args.cases or list(by_name)
    for name in selected:
        spec=by_name[name];path=args.output/(name+'.json')
        if path.exists():raise ValueError('refuse case overwrite')
        case=Case(**spec['case']);wave=protocol['waves'][spec['wave_source']]
        old=simulate(before,case,wave,protocol['coefficients'])
        new=simulate(PredictiveFeedbackController,case,wave,protocol['coefficients'])
        write(path,dict(name=name,split=spec['split'],before=old,after=new,
            candidate_source_sha256=hashlib.sha256(Path('backend/pid_control/predictive_feedback.py').read_bytes()).hexdigest(),
            paired_blas_threads_environment=os.environ.get('OPENBLAS_NUM_THREADS','library default')))
        print(dict(name=name,mae=[old['late_mae_um'],new['late_mae_um']],
            band=[old['late_band_fraction'],new['late_band_fraction']],
            transactions=[old['transactions'],new['transactions']],
            p95_ms=[old['solve_p95_ms'],new['solve_p95_ms']],
            failures=[old['failed_proposals'],new['failed_proposals']]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('previous','data-root','baseline-source','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cases',nargs='+')
    run(p.parse_args())
