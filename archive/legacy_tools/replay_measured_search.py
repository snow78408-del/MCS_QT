"""Replay one archived settled response into experimental search; no hardware."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter, MeasurementAnchor
from backend.pid_control.measured_search import MeasuredResponseSearchController
from tools.run_live_historical_mpc_trial import settled_control_input


def replay(trial: Path) -> dict:
    read=lambda name:json.loads((trial/name).read_text(encoding='utf-8'))
    solves=read('mpc_solves.json')['solves']
    committed=[r for r in solves if r.get('transaction_committed') is True]
    if len(committed)!=1:
        raise ValueError('one unambiguous verified transaction required')
    step=committed[0];final=read('final_steady_observation.json')
    if not final['qualified']:
        raise ValueError('qualified settled endpoint required')
    plan=read('session_plan.json');definition=plan['measurement_definition']
    source=Path(step['controller']['model_source'])
    if hashlib.sha256(source.read_bytes()).hexdigest()!=plan['historical_model_sha256']:
        raise ValueError('archived model source hash mismatch')
    model=json.loads(source.read_text(encoding='utf-8'))
    adapter=HistoricalResponseAdapter(model['model'],model['support_points'],definition['measurement_domain'])
    before=step['source_window'];p=before['periods'][0];q0=(p['q1'],p['q2']);q1=step['verified_flows_ul_min']
    anchor=MeasurementAnchor(*q0,before['mean_length_px'],definition['scale_um_per_px'],
        definition['width_um'],definition['depth_um'],adapter.domain,'archived verified six-period pre-window')
    controller=MeasuredResponseSearchController(PIDConfig(q1_max=100.,q2_min=19.,q2_max=25.,total_flow_max=125.),
        adapter,anchor,10.,experiment_id='archived-measured-search-replay',model_source=str(source),experimental_authorized=True)
    learning=controller.observe_settled_response(before,final['observation'],q0,q1,
        transaction_started=step['transaction_started_monotonic'],
        transaction_completed=step['transaction_completed_monotonic'],
        not_before=step['transaction_completed_monotonic']+read('response_wait_policy.json')['seconds'])
    candidate,command=controller.propose_input(settled_control_input(plan['target_um'],q1,final['observation'],1))
    files=['mpc_solves.json','final_steady_observation.json','session_plan.json','response_wait_policy.json']
    return dict(source=str(trial),source_sha256={f:hashlib.sha256((trial/f).read_bytes()).hexdigest() for f in files},
        hardware_accessed=False,proposal_was_executed=False,formal_mpc_qualified=False,
        original_controller_command=step.get('original_controller_command'),
        archived_actual_flows=q1,learning=learning,next_proposal=asdict(command),
        proposed_controller=candidate.evidence)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=replay(args.trial)
    with args.output.open('x',encoding='utf-8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False)
    print(json.dumps(dict(hardware_accessed=False,proposal_was_executed=False,
        next_proposal=result['next_proposal']),ensure_ascii=False))


if __name__=='__main__':main()
