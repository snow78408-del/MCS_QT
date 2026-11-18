from __future__ import annotations

from tools.benchmark_control_acceptance import SCHEDULE, evaluate_schedule


def trace():
    rows = []
    flow = [60., 22.]
    for end in range(70, 1321, 10):
        target = next(value for cutoff, value in SCHEDULE if end <= cutoff)
        transaction = end in (70, 490, 910)
        row = dict(start_s=float(end-10), end_s=float(end), target_um=target,
            current_flows=flow.copy(), measurement_um=target, scoring_abs_error_um=0.,
            transaction_committed=transaction)
        if transaction:
            flow[0] += 1.
            row['verified_flows_ul_min'] = flow.copy()
        rows.append(row)
    return dict(windows=rows, baseline_measured_um=75.)


def test_target_change_starts_a_fresh_arrival_and_hold_evaluation():
    evaluations = evaluate_schedule(trace())
    assert len(evaluations) == 3 and all(t['accepted'] for t in evaluations)
    assert all(t['expected_periods'] == t['available_periods'] == 42 for t in evaluations)
    assert all(t['first_qualified_after_target_s'] >= 60. for t in evaluations)
    assert all(t['true_hold_within_band_fraction'] == 1. for t in evaluations)


def test_missing_feedback_remains_in_the_acceptance_denominator():
    result = trace()
    for row in result['windows']:
        if row['end_s'] <= 480.:
            row['measurement_um'] = None
    evaluation = evaluate_schedule(result)
    assert not evaluation[0]['accepted'] and evaluation[0]['expected_periods'] == 42
    assert evaluation[0]['stage_valid_fraction'] == 0.
    assert evaluation[1]['reason'] == 'target_start_measurement_missing'


def test_biased_measurements_do_not_pass_independent_truth_acceptance():
    result = trace()
    for row in result['windows']:
        row['scoring_abs_error_um'] = 5.
    evaluation = evaluate_schedule(result)
    assert all(t['measured_success'] and not t['accepted'] for t in evaluation)


def test_measurement_arrival_without_an_actual_flow_change_is_not_active_control_proof():
    result = trace()
    for row in result['windows']:
        row['transaction_committed'] = False
    evaluation = evaluate_schedule(result)
    assert all(t['measured_success'] and not t['accepted'] for t in evaluation)
    assert all(not t['active_arrival_evidence'] for t in evaluation)
