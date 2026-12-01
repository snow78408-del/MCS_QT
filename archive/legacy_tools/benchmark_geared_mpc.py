"""Paired device-free comparison against the frozen pre-gear model-feedback MPC."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import numpy as np

from backend.pump_hardware.service import PumpHardwareService
from tools.benchmark_model_feedback import ModelFeedbackController
from tools.offline_fluctuating_control import Case,read,simulate,write
from tools.refine_model_learning import frozen_feedback_controller


def run(args) -> None:
    def forbidden(*a,**k):raise AssertionError('device construction forbidden in offline comparison')
    PumpHardwareService.__init__=forbidden
    before=frozen_feedback_controller(args.archive)
    protocol=read(args.protocol)
    args.output.mkdir(parents=True,exist_ok=False)
    write(args.output/'protocol.json',dict(protocol,hardware_requested=False,
        physical_performance_validated=False,known_development_cases=True,
        baseline_hashes={p:hashlib.sha256((args.archive/p).read_bytes()).hexdigest()
                         for p in ('before_predictive_feedback.py','before_model_observer.py')},
        candidate_hashes={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (
            'backend/pid_control/predictive_feedback.py','backend/pid_control/action_gears.py')}))
    rows=[]
    for spec in protocol['all_cases_declared_before_run']:
        if args.cases and spec['name'] not in args.cases:continue
        case=Case(**spec['case']);wave=protocol['waves'][spec['wave_source']]
        old=simulate(before,case,wave,protocol['coefficients'])
        new=simulate(ModelFeedbackController,case,wave,protocol['coefficients'])
        row=dict(name=spec['name'],split=spec['split'],before=old,after=new);rows.append(row)
        write(args.output/(spec['name']+'.json'),row)
        print(dict(name=spec['name'],mae=[old['late_mae_um'],new['late_mae_um']],
            band=[old['late_band_fraction'],new['late_band_fraction']],
            writes=[old['transactions'],new['transactions']],
            failures=[old['failed_proposals'],new['failed_proposals']]),flush=True)
    summary={mode:{key:float(np.mean([r[mode][key] for r in rows])) for key in
        ('late_mae_um','late_band_fraction','transactions','failed_proposals','solve_p95_ms')}
        for mode in ('before','after')}
    write(args.output/'summary.json',dict(cases=len(rows),**summary))
    print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('archive','protocol','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--cases',nargs='+')
    run(p.parse_args())
