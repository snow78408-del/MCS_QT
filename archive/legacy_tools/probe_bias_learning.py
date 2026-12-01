"""Offline ablation of bias learning without extra transient process variance."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

from tools.offline_fluctuating_control import Case,read,simulate,write
from tools.benchmark_model_feedback import ModelFeedbackController
from backend.pump_hardware.service import PumpHardwareService
import backend.pid_control.predictive_feedback as prediction


def run(args):
    def forbidden(*a,**k):raise AssertionError('hardware construction forbidden')
    PumpHardwareService.__init__=forbidden
    # Preserve the original, already-tested observer implementation and alter
    # only its bias-gain allocation for this explicit offline ablation.
    source=(args.archive/'before_model_observer.py').read_text(encoding='utf-8')
    source=source.replace('mean_noise_um: float) -> None:',
        'mean_noise_um: float, *, transient_uncertainty_um: float = 0.) -> None:')
    needle='gain=prior@observation/(float(observation@prior@observation)+variance)'
    source=source.replace(needle,needle+'\n        gain[0]*=variance/(variance+transient_uncertainty_um**2)')
    source=source.replace('gain=gain.tolist())','gain=gain.tolist(),transient_uncertainty_um=transient_uncertainty_um)')
    if not args.output.exists():args.output.mkdir(parents=True)
    frozen=args.output/'bias_only_observer.py';frozen.write_text(source,encoding='utf-8')
    name='backend.pid_control._bias_gain_only_ablation'
    spec=importlib.util.spec_from_file_location(name,frozen)
    if spec is None or spec.loader is None:raise ValueError('ablation source unavailable')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    prediction.OutputModelObserver=module.OutputModelObserver
    protocol=read(args.archive/'paired/protocol.json')
    for row in protocol['all_cases_declared_before_run']:
        if row['name'] not in args.cases:continue
        path=args.output/(row['name']+'.json')
        if path.exists():raise ValueError('refuse case overwrite')
        result=simulate(ModelFeedbackController,Case(**row['case']),protocol['waves'][row['wave_source']],protocol['coefficients'])
        write(path,result);print(dict(name=row['name'],mae=result['late_mae_um'],band=result['late_band_fraction'],
            transactions=result['transactions'],failures=result['failed_proposals']),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cases',nargs='+',required=True);run(p.parse_args())
