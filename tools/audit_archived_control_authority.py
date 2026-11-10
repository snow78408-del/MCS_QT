"""Check an archived baseline against static model and transaction authority."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter, MeasurementAnchor
from backend.pid_control.predictive_feedback import PredictiveFeedbackController
from backend.pid_control.workpoint import assess_static_authority


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline',type=Path,required=True)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--scale',type=float,required=True)
    parser.add_argument('--target',type=float,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    baseline=json.loads(args.baseline.read_text(encoding='utf-8'))
    package=json.loads(args.model.read_text(encoding='utf-8'))
    model=dict(package['steady_model'],tau_s=package['model']['tau_s'],delay_s=package['model']['delay_s'])
    adapter=HistoricalResponseAdapter(model,package['steady_support_points'],'archived_conditional_50x50')
    first=baseline['periods'][0]
    flows=(first['q1'],first['q2'])
    anchor=MeasurementAnchor(*flows,baseline['mean_length_px'],args.scale,50.,50.,adapter.domain,
        'archived same-view baseline; no new hardware observation')
    control=PredictiveFeedbackController(PIDConfig(max_flow_change_per_cycle=1.),adapter,anchor,10.,
        experiment_id='archived-authority-audit',model_source=str(args.model),experimental_authorized=True)
    control.initialize_baseline(baseline,flows)
    result=dict(offline_only=True,hardware_accessed=False,target_um=args.target,
        baseline_um=control.baseline_output,
        source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.baseline,args.model)},
        cases=[assess_static_authority(control,args.target,flows,maximum_moves=n) for n in (2,6,None)])
    with args.output.open('x',encoding='utf-8') as handle:
        json.dump(result,handle,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},indent=2))


if __name__=='__main__':main()
