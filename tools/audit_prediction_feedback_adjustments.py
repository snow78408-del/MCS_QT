"""Read-only audit/replay of archived live adjustments. Never connects hardware."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter, MeasurementAnchor
from backend.pid_control.prediction_feedback import HistoricalPredictionFeedbackController
from backend.pid_control.settled_response import assess_settled_response
from tools.run_live_historical_mpc_trial import settled_control_input


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(root: Path) -> dict:
    records = []
    for solve_path in sorted(root.glob('*/mpc_solves.json')):
        directory = solve_path.parent
        solves = read(solve_path)['solves']
        final_path = directory/'final_steady_observation.json'
        final = read(final_path) if final_path.exists() else {}
        for index, solve in enumerate(solves):
            record = dict(session=directory.name, solve_index=index,
                source_sha256={str(solve_path):digest(solve_path)}, usable_for_settled_response=False)
            records.append(record)
            if solve.get('transaction_committed') is not True:
                record['reason'] = solve.get('result', 'no verified flow transaction')
                continue
            # A later solve's pre-window is the previous transaction's response;
            # otherwise only a qualified endpoint at that same actual flow counts.
            after = solves[index+1].get('source_window') if index+1 < len(solves) else final.get('observation')
            if after is None:
                record['reason'] = 'no qualified six-period post-transaction response'
                continue
            if index+1 == len(solves):
                if not final.get('qualified'):
                    record['reason'] = 'endpoint not qualified'
                    continue
                record['source_sha256'][str(final_path)] = digest(final_path)
            try:
                before = solve['source_window']
                before_flows = [before['periods'][0][key] for key in ('q1','q2')]
                after_flows = solve['verified_flows_ul_min']
                wait_path = directory/'response_wait_policy.json'
                wait = read(wait_path)['seconds']
                record['source_sha256'][str(wait_path)] = digest(wait_path)
                timing = dict(transaction_started=solve['transaction_started_monotonic'],
                    transaction_completed=solve['transaction_completed_monotonic'],
                    not_before=solve['transaction_completed_monotonic']+wait)
                result = assess_settled_response(before,after,before_flows,after_flows,**timing)
                plan_path = directory/'session_plan.json'
                plan = read(plan_path)
                model_path = Path(solve['controller']['model_source'])
                if digest(model_path) != plan['historical_model_sha256']:
                    raise ValueError('historical model hash no longer matches source record')
                record['source_sha256'].update({str(plan_path):digest(plan_path),str(model_path):digest(model_path)})
                model = read(model_path)
                domain = solve['controller']['measurement_domain']
                adapter = HistoricalResponseAdapter(model['model'],model['support_points'],domain)
                definition=plan.get('measurement_definition')
                if definition is None:
                    wall_path=Path(plan['apparatus']['wall_proposal'])
                    wall=read(wall_path)
                    record['source_sha256'][str(wall_path)]=digest(wall_path)
                    definition=dict(width_um=wall['reference_width_um'],depth_um=wall['reference_depth_um'])
                anchor = MeasurementAnchor(*before_flows,before['mean_length_px'],
                    plan['apparatus']['scale_um_per_px'],definition['width_um'],definition['depth_um'],
                    domain,'archived live pre-window; replay only')
                controller = HistoricalPredictionFeedbackController(
                    PIDConfig(q1_max=100.,q2_min=19.,q2_max=25.,total_flow_max=125.,max_flow_change_per_cycle=1.),
                    adapter,anchor,10.,experiment_id='archived-response-audit',
                    model_source=str(model_path),experimental_authorized=True)
                _, command = controller.propose_input(settled_control_input(
                    plan['target_um'],before_flows,before,1))
                learning = controller.observe_settled_response(before,after,before_flows,after_flows,**timing)
                record.update(usable_for_settled_response=True,reason='verified step and fresh settled windows',
                    response=result,measurement_update=learning,
                    original_requested_flows=[solve['command']['q1'],solve['command']['q2']],
                    revised_proposal_replay=asdict(command), replay_was_executed=False)
            except (KeyError,TypeError,ValueError,OSError) as exc:
                record['reason'] = str(exc)
    usable = [r for r in records if r['usable_for_settled_response']]
    excitations = [r['response']['delta_flows_ul_min'] for r in usable]
    return dict(hardware_accessed=False, raw_records_modified=False,records=records,
        usable_response_count=len(usable),
        observed_input_excitation_rank=int(np.linalg.matrix_rank(excitations)) if excitations else 0,
        gains_fitted=False,timing_fitted=False,formal_mpc_qualified=False,
        replay_does_not_establish_physical_improvement=True)


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('refuse to overwrite an existing audit')
    result=audit(args.root)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},ensure_ascii=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
