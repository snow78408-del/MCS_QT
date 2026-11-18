"""Frozen multi-start, multi-target MPC acceptance on an independent simulator."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.orchestrator.mpc_target import MPCTargetTracker, TargetTrackingSettings
from backend.pid_control.control_audit import control_report
from backend.pid_control.model_library.offline_control import SimulationCase
from tools.benchmark_adaptive_predictive import run_case
from tools.offline_provenance import freeze, verify


PROFILE = dict(
    mpc=dict(horizon=6, minimum_prediction_horizon_s=160., move_weight=.3),
    learning=dict(minimum_windows=6, maximum_relative_step=.1, validation_improvement_fraction=.1),
    measured_baseline_anchor=True,
)
SCHEDULE = [(480., 77.), (900., 73.), (1320., 76.)]
STARTS = [(54., 21.), (66., 24.)]
METHODS = ['fixed_mpc', 'state_feedback_mpc', 'parameter_adaptive_mpc']


def scenarios() -> list[SimulationCase]:
    return [
        SimulationCase('nominal_two_lag', 'verification', restart_um=0.),
        SimulationCase('slow_transport', 'verification', tau_second_s=(40., 55.), transport_delay_s=20., restart_um=0.),
        SimulationCase('restart_drift', 'verification', restart_um=1., restart_tau_s=45., drift_um_per_s=.002),
        SimulationCase('direction_change_dropout', 'verification', switch_at_s=650., switched_q2_gain=-.25,
                       missing_period_ends_s=(140,150,700,710), restart_um=-.5),
    ]


def evaluate_schedule(result: dict, schedule=SCHEDULE) -> list[dict]:
    rows = result['windows']
    evaluations = []
    begin = 60.
    for end, target in schedule:
        group = [r for r in rows if begin < r['end_s'] <= end]
        previous = [r for r in rows if r['end_s'] <= begin]
        baseline = previous[-1]['measurement_um'] if previous else result['baseline_measured_um']
        decisions = [r for r in group if 'proposed_controller' in r]
        counts = control_report(decisions, runtime=result.get('controller_runtime'), periods=group)
        if baseline is None:
            evaluations.append(dict(target_um=target, start_s=begin, end_s=end,
                measured_success=False, accepted=False, reason='target_start_measurement_missing',
                counts=counts['counts'], expected_periods=round((end-begin)/10)))
            begin = end
            continue
        tracker = MPCTargetTracker(target, baseline, begin, TargetTrackingSettings())
        prior_commits = [r['end_s'] for r in previous if r.get('transaction_committed')]
        committed_at = max(prior_commits) if prior_commits else None
        valid_rows = []
        for row in group:
            after_restart = committed_at is None or row['start_s'] >= committed_at+5.
            valid_rows.append(row['measurement_um'] is not None and after_restart)
            if tracker.phase not in ('succeeded', 'timed_out'):
                period = dict(window_start=row['start_s'], window_end=row['end_s'],
                    source_start=row['start_s']+.01, source_end=row['end_s']-.01,
                    mean_um=row['measurement_um'], cv_percent=1.5,
                    invalid_fraction=0. if row['measurement_um'] is not None else 1.,
                    max_source_gap_s=.1, valid_frames=100 if row['measurement_um'] is not None else 0,
                    complete=True, measurement_valid=after_restart,
                    q1=row['current_flows'][0], q2=row['current_flows'][1])
                tracker.observe(period, now=row['end_s'])
                if tracker.phase not in ('succeeded', 'timed_out') and row.get('transaction_committed'):
                    tracker.record_transaction(f"commit-{row['end_s']}", row['end_s'],
                                               row['current_flows'], row['verified_flows_ul_min'])
            if row.get('transaction_committed'):
                committed_at = row['end_s']
        outcome = tracker.advance(min(end, tracker.deadline))
        hold = [r for r in group if outcome['hold_started_at'] is not None
                and outcome['hold_started_at'] < r['end_s'] <= outcome['hold_started_at']+120.]
        true_hold = (sum(r['scoring_abs_error_um'] <= tracker.tolerance_um for r in hold)/12
                     if outcome['hold_started_at'] is not None else None)
        tail = list(zip(group, valid_rows))[-6:]
        tail_ok = len(tail) == 6 and all(valid and abs(r['measurement_um']-target) <= tracker.tolerance_um for r, valid in tail)
        events = counts['events']
        updates = [e for e in events if e['adopted_parameter_updates']]
        expected = round((end-begin)/10)
        measured_success = outcome['phase'] == 'succeeded'
        arrival_evidence = abs(baseline-target) <= tracker.tolerance_um or outcome['active_arrival_proven']
        evaluations.append(dict(target_um=target, start_s=begin, end_s=end,
            baseline_measured_um=baseline, expected_periods=expected, available_periods=len(group),
            measured_success=measured_success,
            accepted=bool(measured_success and arrival_evidence and true_hold is not None and true_hold >= .9 and tail_ok),
            active_arrival_evidence=arrival_evidence,
            reason=outcome['reason'], outcome=outcome,
            first_qualified_after_target_s=(outcome['first_qualified_at']-begin if outcome['first_qualified_at'] is not None else None),
            first_parameter_update_after_target_s=(updates[0]['window_end']-begin if updates else None),
            true_hold_within_band_fraction=true_hold, final_six_measured_in_band=tail_ok,
            stage_valid_fraction=sum(valid_rows)/expected,
            stage_true_within_band_fraction=sum(r['scoring_abs_error_um'] <= tracker.tolerance_um for r in group)/expected,
            counts=counts['counts'], learning_status_counts=counts['learning_status_counts']))
        begin = end
    return evaluations


def run(output: Path, seeds: list[int]) -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or len(seeds) > 5:
        raise ValueError('One to five distinct seeds required')
    output.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), Path(__file__).with_name('benchmark_adaptive_predictive.py'),
        Path(__file__).with_name('offline_provenance.py'), *[repo/p for p in (
        'backend/pid_control/control_audit.py', 'backend/pid_control/adaptive_predictive.py',
        'backend/pid_control/predictive_feedback.py', 'backend/pid_control/model_library/offline_control.py',
        'backend/pid_control/model_observer.py', 'backend/pid_control/historical_adapter.py',
        'backend/orchestrator/mpc_target.py', 'backend/orchestrator/steady_window.py')]]
    protocol = freeze(output, paths)
    worlds = scenarios()
    def write(name, value):
        (output/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    write('settings.json', dict(profile=PROFILE, schedule=SCHEDULE, initial_flows=STARTS,
        methods=METHODS, cases=[asdict(c) for c in worlds], seeds=seeds,
        selection='Frozen existing settings; no fitting or candidate selection on these outcomes',
        acceptance='Existing measured arrival/120s hold, synthetic truth hold>=90%, final six measured periods in band',
        measurement_source='Independent TwoLagPlant synthetic period means; no original camera images',
        physical_geometry='Declared synthetic anchor geometry only', hardware_operations=0))
    records = []
    for case in worlds:
        for seed in seeds:
            for index, start in enumerate(STARTS):
                for method in METHODS:
                    result = run_case(case, seed, method, 1320, PROFILE, target_schedule=SCHEDULE,
                                      initial_flow=start, noise_seed=seed)
                    evaluation = evaluate_schedule(result)
                    name = f'{case.name}_{seed}_start{index}_{method}.json'
                    write(name, dict(simulation=result, evaluation=evaluation))
                    record = dict(case=case.name, seed=seed, initial_flow=start, method=method,
                                  simulation_summary=result['summary'], targets=evaluation, artifact=name)
                    records.append(record)
                    print(json.dumps(dict(completed=len(records), case=case.name, method=method,
                        accepted=sum(r['accepted'] for r in evaluation))), flush=True)
    summary = {}
    for method in METHODS:
        selected = [r for r in records if r['method'] == method]
        stages = [t for r in selected for t in r['targets']]
        summary[method] = dict(runs=len(selected), target_stages=len(stages),
            measured_successes=sum(t['measured_success'] for t in stages),
            accepted_stages=sum(t['accepted'] for t in stages),
            mean_mae_um=float(np.mean([r['simulation_summary']['mae_um'] for r in selected])),
            mean_transactions=float(np.mean([r['simulation_summary']['transactions'] for r in selected])),
            adopted_parameter_updates=sum(t['counts']['adopted_parameter_updates'] for t in stages),
            failed_stages=sum(not t['accepted'] for t in stages))
    write('results.json', dict(summary=summary, runs=records))
    verify(protocol)
    completion = dict(completed=True, summary=summary, hardware_operations=0,
        physical_control_verified=False, scope='Independent synthetic closed loop; no new-chip measurement claim')
    write('completion.json', completion)
    return completion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[202611161, 202611162])
    args = parser.parse_args()
    print(json.dumps(run(args.output, args.seeds)), flush=True)


if __name__ == '__main__':
    main()
