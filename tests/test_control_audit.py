from __future__ import annotations

from copy import deepcopy
import json

import pytest

from backend.pid_control.control_audit import audit_decision, control_report, controller_state


def state(version, *, end=20., fitted=True):
    return dict(parameter_learning=dict(version=version, gain_scale=1.+version*.1, tau_s=30.+version,
        last_update=dict(status='updated' if version else 'heldout_no_improvement',
            source_window_end=end, fit_attempted=fitted)))


def decision(*, committed=False, transaction=False):
    return dict(source_period=dict(epoch=1, index=2, window_start=10., window_end=20., q1=60., q2=22.),
        controller=state(0), proposed_controller=state(1), controller_state_committed=committed,
        transaction_committed=transaction,
        committed_controller=state(1 if committed else 0),
        verified_flows_ul_min=[61.,22.] if transaction else None)


def test_rejected_candidate_is_not_counted_as_adopted_parameters():
    row = decision()
    original = deepcopy(row)
    result = control_report([row])
    assert result['counts']['proposed_parameter_updates'] == 1
    assert result['counts']['adopted_parameter_updates'] == 0
    assert result['counts']['uncommitted_candidate_updates'] == 1
    assert row == original


def test_hold_can_adopt_parameters_without_a_pump_transaction():
    result = control_report([decision(committed=True)])['counts']
    assert result['adopted_parameter_updates'] == result['state_commits'] == 1
    assert result['verified_transactions'] == result['verified_flow_changes'] == 0


def test_verified_flow_change_and_parameter_update_are_distinct_counts():
    result = control_report([decision(committed=True, transaction=True)])['counts']
    assert result['adopted_parameter_updates'] == result['verified_flow_changes'] == 1
    assert result['fitting_attempts'] == 1


def test_old_diagnostic_cannot_be_counted_as_another_fitting_attempt():
    row = decision()
    row['proposed_controller'] = state(1, end=10.)
    event = audit_decision(row)
    assert event['fit_attempted'] is None and event['learning_status'] is None


def test_legacy_missing_commits_remain_unknown():
    row = decision()
    row.pop('controller_state_committed')
    row.pop('committed_controller')
    event = audit_decision(row)
    assert event['controller_state_committed'] is None
    assert event['adopted_parameter_updates'] is None


def test_runtime_identity_comes_from_the_constructed_controller():
    from tools.benchmark_adaptive_predictive import controller_for
    fixed = controller_state(controller_for('state_feedback_mpc'))
    adaptive = controller_state(controller_for('parameter_adaptive_mpc'))
    assert not fixed['parameter_learning_enabled'] and adaptive['parameter_learning_enabled']
    assert fixed['actual_class'] != adaptive['actual_class']
    assert fixed['formal_mpc_qualified'] is adaptive['formal_mpc_qualified'] is False


def test_archived_audit_preserves_missing_runtime_identity_and_does_not_touch_source(tmp_path):
    from tools.audit_control_path import audit
    session = tmp_path / 'session'
    session.mkdir()
    source = session / 'mpc_solves.json'
    source.write_text(json.dumps(dict(solves=[decision()])), encoding='utf-8')
    original = source.read_bytes()
    result = audit(session, tmp_path / 'audit')
    assert result['runtime']['actual_class'] is None
    assert source.read_bytes() == original and result['hardware_operations'] == 0
    with pytest.raises(ValueError, match='already exists'):
        audit(session, tmp_path / 'audit')


@pytest.mark.parametrize('destination', ['session', 'session/output', '.'])
def test_audit_refuses_output_overlapping_originals(tmp_path, destination):
    from tools.audit_control_path import audit
    with pytest.raises(ValueError, match='separate'):
        audit(tmp_path / 'session', tmp_path / destination)
