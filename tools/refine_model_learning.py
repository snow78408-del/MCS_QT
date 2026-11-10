"""Separate persistent and transient model learning, without operating devices."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

from backend.pump_hardware.service import PumpHardwareService
from tools.benchmark_model_feedback import ModelFeedbackController,forecast_review
from tools.offline_fluctuating_control import Case,read,simulate,write
from tools.refine_fluctuating_control import raw_controller


def frozen_feedback_controller(root: Path):
    name='backend.pid_control._frozen_unconditioned_observer'
    spec=importlib.util.spec_from_file_location(name,root/'before_model_observer.py')
    if spec is None or spec.loader is None:raise ValueError('frozen observer source unavailable')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    before=raw_controller(root/'before_predictive_feedback.py')
    owner=sys.modules[before.__module__]
    owner.OutputModelObserver=module.OutputModelObserver;owner.ModelObserverSettings=module.ModelObserverSettings
    class BeforeFeedback(before):
        def __init__(self,*args,**kwargs):super().__init__(*args,**kwargs,model_feedback=True)
    return BeforeFeedback


def run(args) -> None:
    def forbidden(*a,**k):raise AssertionError('offline refinement cannot construct hardware')
    PumpHardwareService.__init__=forbidden
    before=frozen_feedback_controller(args.archive)
    protocol=read(args.previous/'paired/protocol.json')
    hashes={name:hashlib.sha256((args.archive/name).read_bytes()).hexdigest()
        for name in ('before_predictive_feedback.py','before_model_observer.py')}
    if not args.output.exists():
        args.output.mkdir(parents=True)
        write(args.output/'protocol.json',dict(protocol,baseline_source_hashes=hashes,
            selected_structure='feedback updates augmented model; MPC alone selects flows',
            candidate='actual-command-conditioned model learning; exact allocation recorded by per-case source hashes',
            parameter_search=False,hardware_requested=False))
    frozen=read(args.output/'protocol.json')
    if frozen['baseline_source_hashes']!=hashes:raise ValueError('frozen source changed')
    if args.forecast_review:
        forecast_review(frozen,before,args.output/'recorded_forecast_review.json');return
    specs={s['name']:s for s in frozen['all_cases_declared_before_run']}
    for name in args.cases or list(specs):
        path=args.output/(name+'.json')
        if path.exists():raise ValueError('refuse case overwrite')
        spec=specs[name];case=Case(**spec['case']);wave=frozen['waves'][spec['wave_source']]
        old=(read(args.previous/'paired'/(name+'.json'))['after'] if args.reuse_baseline
            else simulate(before,case,wave,frozen['coefficients']))
        new=simulate(ModelFeedbackController,case,wave,frozen['coefficients'])
        reference=read(args.reference/'paired_final'/(name+'.json'))['after']
        write(path,dict(name=name,split=spec['split'],before=old,after=new,reference_pi=reference,
            baseline_evaluation='frozen deterministic simulation' if args.reuse_baseline else 'repeated in same process',
            source_hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (
                'backend/pid_control/model_observer.py','backend/pid_control/predictive_feedback.py')}))
        print(dict(name=name,mae=[old['late_mae_um'],new['late_mae_um']],
            pi_reference_mae=reference['late_mae_um'],band=[old['late_band_fraction'],new['late_band_fraction']],
            transactions=[old['transactions'],new['transactions']],failures=[old['failed_proposals'],new['failed_proposals']]),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','previous','reference','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cases',nargs='+');p.add_argument('--reuse-baseline',action='store_true')
    p.add_argument('--forecast-review',action='store_true')
    run(p.parse_args())
