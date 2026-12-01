"""Exercise private steady MPC on independent nonlinear plants and random targets."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.steady_specialization import (
    OfflineSteadyMPC, SteadyNode, specialize, train_framework,
)
from tools.offline_provenance import control_sources, freeze, verify


def plant(q, chip):
    x = (q-65.)/25.
    # The plant is analytic, including a ripple absent from the RBF family.
    return math.exp(.75+.04*chip+(.22+.025*chip)*x*x+.018*math.sin(4*x+chip))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--seeds',type=int,default=12)
    args = parser.parse_args()
    if not 1 <= args.seeds <= 100:
        parser.error('one to one hundred independent random rounds required')
    args.output.mkdir(parents=True,exist_ok=False)
    protocol=freeze(args.output,[Path(__file__),*control_sources()])
    tasks = []
    for chip in range(4):
        tasks.append([SteadyNode(str(chip),'synthetic-normalized-length',(q,20.),plant(q,chip),.004,
            (hashlib.sha256(f'plant{chip}-q{q}'.encode()).hexdigest(),),'synthetic')
            for q in (40.,50.,60.,70.,80.,90.)])
    framework = train_framework(tasks[:3])
    private = specialize(framework,tasks[3])
    rows = []
    for seed in range(args.seeds):
        rng = np.random.default_rng(20261114+seed)
        for tau in (7.,25.,60.):
            for target in rng.uniform(2.52,2.75,3):
                controller = OfflineSteadyMPC(private)
                q = float(rng.uniform(45,85))
                offset = float(rng.uniform(-.025,.025))
                y = plant(q,3)*math.exp(offset)
                trace = []
                failure = None
                for index in range(150):
                    measured = y*math.exp(float(rng.normal(0,.0015)))
                    try:
                        proposal = controller.plan(float(target),measured,q)
                    except ValueError as error:
                        failure = str(error)
                        break
                    q = proposal['flow'][0]
                    y += (1.-math.exp(-5./tau))*(plant(q,3)*math.exp(offset)-y)
                    trace.append(dict(t_s=(index+1)*5,q1=q,actual_ratio=y,measured_ratio=measured))
                error = float(np.mean([abs(r['actual_ratio']/target-1.) for r in trace[-12:]])) if trace else None
                rows.append(dict(seed=20261114+seed,tau_s=tau,target_ratio=float(target),
                    static_offset_log=offset,tail_mean_absolute_relative_error=error,
                    passed=bool(failure is None and error<.01),failure=failure,trace=trace))
    verify(protocol)
    result = dict(schema='independent-analytic-steady-mpc-benchmark-v1',
        rounds=len(rows),passed=sum(r['passed'] for r in rows),
        p95_tail_relative_error=float(np.percentile([r['tail_mean_absolute_relative_error'] for r in rows
            if r['tail_mean_absolute_relative_error'] is not None],95)),
        source='independent analytic simulated plants; private steady nodes only; no recorded closed-loop proof',
        dynamic_identification=False,physical_control_verified=False,
        model=private,framework=framework,results=rows)
    (args.output/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('model','framework','results')}))


if __name__ == '__main__':
    main()
