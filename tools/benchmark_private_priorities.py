"""Paired target accuracy, correction-count and ratio checks on frozen private models."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import MeasurementAnchor
from backend.pid_control.models import PIDInput
from tools.benchmark_private_chip_control import baseline
from tools.offline_provenance import freeze,verify
from tools.run_live_historical_mpc_trial import load_private_trial_adapter,make_controller


def simulate(adapter, *, label: str, gains, taus, fixed_water: bool, priority: bool, perturbation: bool,
             target_logs=(.04,-.04,.015),seed: int = 202611166,stage_periods: int = 30) -> dict:
    if type(stage_periods) is not int or not 30<=stage_periods<=120:
        raise ValueError('Thirty to120 ten-second periods per target required')
    cfg = PIDConfig(q1_min=90.,q1_max=110.,
        q2_min=20. if fixed_water else 18.,q2_max=20. if fixed_water else 22.,
        total_flow_max=132.,max_flow_change_per_cycle=5.,diameter_deadband=.15)
    anchor = MeasurementAnchor(100.,20.,50.,1.5,50.,50.,adapter.domain,'measured synthetic baseline')
    controller = make_controller('predictive-feedback',cfg,deepcopy(adapter),anchor,10.,
        experiment_id=label,model_source='frozen independently checked private archive',
        experimental_authorized=True,priority_control=priority)
    controller.initialize_baseline(baseline(anchor),[100.,20.])
    rng = np.random.default_rng(seed)
    state = np.zeros(2)
    flows = np.array([100.,20.])
    pending = None
    transactions = 0
    last_committed_at = 60.
    trace = []
    def advance(duration):
        nonlocal state
        steady = np.asarray(gains)*np.log(flows/[100.,20.])
        decay = np.exp(-duration/np.asarray(taus))
        area = float(np.sum(steady*duration+(state-steady)*np.asarray(taus)*(1-decay)))
        state = steady+(state-steady)*decay
        return area
    for step in range(3*stage_periods):
        start,end = 60.+10.*step,70.+10.*step
        if pending:
            stamp,actual = pending
            area = advance(stamp-start)
            flows = actual
            area += advance(end-stamp)
            pending = None
        else:
            area = advance(10.)
        disturbance = .015 if perturbation and step>=stage_periods+10 else 0.
        measured_length = 50.*math.exp(area/10.+disturbance+float(rng.normal(0.,.001)))
        target_length = 50.*math.exp(target_logs[step//stage_periods])
        target_um = anchor.diameter(target_length)
        measured_um = anchor.diameter(measured_length)
        item = PIDInput(target_um,measured_um,*flows,10.,step+1,True,True,droplet_count=100)
        candidate,command = controller.propose_at(item,window_start=start,window_end=end,decision_at=end+.2)
        action = np.array([command.q1,command.q2])
        applied = False
        measurement_valid_for_goal = start>=last_committed_at+5.
        if not command.freeze_feedback:
            if np.max(abs(action-flows))>1e-7:
                candidate.commit_applied(f'{label}-{transactions}',end+1.2,action)
                pending = (end+1.2,action)
                transactions += 1
                applied = True
                last_committed_at = end+1.2
            controller = candidate
        # Truth is available to scoring only, after deciding and committing.
        truth_um = anchor.diameter(50.*math.exp(area/10.+disturbance))
        evidence = controller.evidence.get('priority_control') or {}
        trace.append(dict(time_s=end,stage=step//stage_periods,target_um=target_um,measured_um=measured_um,
            scoring_truth_um=truth_um,scoring_absolute_error_um=abs(truth_um-target_um),
            flows=flows.tolist(),proposed_flow=action.tolist(),transaction_committed=applied,
            freeze=command.freeze_feedback,reason=command.reason,
            measurement_valid_for_goal=measurement_valid_for_goal,
            feedback_corrections=evidence.get('feedback_goal_corrections') if priority else None,
            nominal_target_plans=evidence.get('nominal_target_plans'),
            goal=evidence.get('goal')))
    stages = []
    previous_corrections = 0
    for index in range(3):
        block = trace[index*stage_periods:(index+1)*stage_periods]
        tail = block[-6:]
        corrections = block[-1]['feedback_corrections']
        stages.append(dict(target_um=block[0]['target_um'],stage=index,
            passed=all(r['scoring_absolute_error_um']<=cfg.diameter_deadband for r in tail),
            tail_mae_um=float(np.mean([r['scoring_absolute_error_um'] for r in tail])),
            maximum_tail_error_um=max(r['scoring_absolute_error_um'] for r in tail),
            transactions=sum(r['transaction_committed'] for r in block),
            feedback_goal_corrections=(corrections-previous_corrections if corrections is not None else None),
            final_q1_over_q2=block[-1]['flows'][0]/block[-1]['flows'][1],
            final_flow=block[-1]['flows'],nominal_goal=block[-1]['goal']))
        previous_corrections = corrections if corrections is not None else 0
    history = [np.array([r.q1,r.q2]) for r in controller.history.records]
    bounded = (all(controller.domain.contains(q) and adapter.supports(q) for q in history)
        and all(np.max(abs(b-a))<=5.+1e-7 for a,b in zip(history,history[1:])))
    return dict(label=label,priority_control=priority,perturbation=perturbation,
        private_version=adapter.model['version'],private_chip_id=adapter.model['chip_id'],
        passed_stages=sum(r['passed'] for r in stages),stages=stages,trace=trace,
        tolerance_um=cfg.diameter_deadband,stage_periods=stage_periods,
        constraints_preserved=bounded,controller=controller.evidence,hardware_operations=0)


def run(single_source: Path,two_input_source: Path,output: Path, *, legacy_cache: Path | None = None,
        priority_only: bool = False,seed: int = 202611166,target_logs=(.04,-.04,.015),refine_models: bool = False) -> dict:
    if len(target_logs)!=3 or not all(math.isfinite(v) and abs(v)<=.2 for v in target_logs):
        raise ValueError('Three finite bounded target log lengths required')
    if legacy_cache is not None:
        settings = json.loads((legacy_cache/'settings.json').read_text(encoding='utf-8'))
        if list(target_logs)!=settings['target_log_lengths'] or seed!=202611166:
            raise ValueError('Cached baseline only matches its original targets and noise seed')
    output.mkdir(parents=True,exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    preparations = [single_source/f'case_{i}/preparation.json' for i in range(8)]
    preparations += [two_input_source/name/'preparation.json' for name in ('both_channels','water_only')]
    files = [Path(__file__),*[repo/p for p in (
        'tools/run_live_historical_mpc_trial.py','tools/benchmark_private_chip_control.py',
        'backend/pid_control/model_library/private_goal.py','backend/pid_control/model_library/differentiated_bridge.py',
        'backend/pid_control/model_library/differentiated_dynamics.py','backend/pid_control/historical_adapter.py',
        'backend/pid_control/model_library/private_refinement.py',
        'backend/pid_control/model_library/controlled_dynamics.py','backend/pid_control/control_audit.py')],
        *preparations]
    if legacy_cache is not None:
        files += [legacy_cache/'settings.json',*[legacy_cache/f'chip{i}_disturbance{p}_priority0.json'
            for i in range(10) for p in (0,1)]]
    protocol = freeze(output,files)
    def save(name,value):
        (output/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    save('settings.json',dict(target_log_lengths=list(target_logs),seed=seed,reference_length_px=50.,
        legacy_cache=str(legacy_cache) if legacy_cache is not None else None,priority_only=priority_only,
        refine_models=refine_models,
        tolerance_conditional_um=.15,noise_std_log=.001,perturbation_log_length=.015,
        timing='three 300s target stages; 1.2s acknowledged dispatch; existing 5s restart exclusion',
        evaluation='all six final source windows within conditional diameter tolerance; truth scored after decisions',
        data_source='independent analytic synthetic plants; chip-specific models frozen before these queries',
        physical_geometry='declared 1.5um/px and50x50um only',hardware_operations=0))
    results = []
    for index,path in enumerate(preparations):
        preparation = json.loads(path.read_text(encoding='utf-8'))
        args = SimpleNamespace(controller='predictive-feedback',model_feedback=True,residual_model=None,
            response_path=None,private_context=preparation['context_key'],model_library=Path(preparation['database']),
            width_um=50.,depth_um=50.,private_preparation_payload=preparation)
        adapter = load_private_trial_adapter(args,1.5)
        refinement = None
        if refine_models:
            from backend.orchestrator.private_chip import latest_dynamic_archive
            from backend.pid_control.model_library import ModelLibrary
            from backend.pid_control.model_library.differentiated_bridge import DifferentiatedResponseAdapter
            from backend.pid_control.model_library.private_refinement import refine_private_model
            from backend.pid_control.model_library.trajectory_learning import RecordedSequence
            library = ModelLibrary(Path(preparation['database']))
            archive = latest_dynamic_archive(library,preparation['context_key'],preparation['dynamic_archive_id'])
            refined,refinement = refine_private_model(archive['model'],[
                RecordedSequence(**s) for s in archive['calibration_captures']])
            archive = dict(archive,model=refined)
            adapter = DifferentiatedResponseAdapter(archive,library.context(preparation['context_key']))
            save(f'private_model_inputs_{index}.json',archive)
        save(f'frozen_private_model_{index}.json',dict(model=adapter.model,validation=adapter.validation,
            input_preparation=str(path),query_outputs_used_for_fitting=0,refinement=refinement))
        if index<8:
            gain = [-.6,-1.,.6,1.][index//2]
            tau = [7.,60.][index%2]
            gains,taus,fixed = (gain,0.),(tau,tau),True
        else:
            gains,taus,fixed = (-.7,.4),(7.,60.),index==9
        for perturbed in (False,True):
            for priority in ((True,) if priority_only else (False,True)):
                label = f'chip{index}_disturbance{int(perturbed)}_priority{int(priority)}'
                if not priority and legacy_cache is not None:
                    result = json.loads((legacy_cache/(label+'.json')).read_text(encoding='utf-8'))
                    if result['private_version']!=adapter.model['version']:
                        raise ValueError('Cached comparison uses a different private model')
                    result['cached_baseline_source'] = str(legacy_cache/(label+'.json'))
                    for stage in result['stages']:
                        stage['feedback_goal_corrections'] = None
                else:
                    result = simulate(adapter,label=label,gains=gains,taus=taus,
                        fixed_water=fixed,priority=priority,perturbation=perturbed,seed=seed,target_logs=target_logs)
                save(label+'.json',result)
                results.append({k:v for k,v in result.items() if k not in ('trace','controller')})
                print(json.dumps(dict(label=label,passed=result['passed_stages'],
                    corrections=result['controller'].get('priority_control',{}).get('feedback_goal_corrections'))),flush=True)
    summary = {}
    for priority in (False,True):
        selected = [r for r in results if r['priority_control']==priority]
        if not selected:
            continue
        stages = [s for r in selected for s in r['stages']]
        summary[str(priority)] = dict(runs=len(selected),target_stages=len(stages),
            passed_stages=sum(s['passed'] for s in stages),transactions=sum(s['transactions'] for s in stages),
            mean_tail_mae_um=float(np.mean([s['tail_mae_um'] for s in stages])),
            feedback_goal_corrections=sum(s['feedback_goal_corrections'] or 0 for s in stages) if priority else None,
            constraints_preserved=all(r['constraints_preserved'] for r in selected))
    save('results.json',dict(summary=summary,runs=results))
    verify(protocol)
    completion = dict(completed=True,summary=summary,hardware_operations=0,physical_control_verified=False)
    save('completion.json',completion)
    return completion


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--single-source',type=Path,required=True)
    parser.add_argument('--two-input-source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--legacy-cache',type=Path)
    parser.add_argument('--priority-only',action='store_true')
    parser.add_argument('--refine-models',action='store_true')
    parser.add_argument('--seed',type=int,default=202611166)
    parser.add_argument('--target-log-lengths',type=float,nargs=3,default=[.04,-.04,.015])
    args = parser.parse_args()
    print(json.dumps(run(args.single_source,args.two_input_source,args.output,legacy_cache=args.legacy_cache,
        priority_only=args.priority_only,seed=args.seed,target_logs=args.target_log_lengths,
        refine_models=args.refine_models)),flush=True)


if __name__=='__main__':main()
