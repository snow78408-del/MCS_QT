"""Read-only controller identity and adopted-state accounting, without devices."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, is_dataclass
import math


def controller_state(controller) -> dict:
    """Capture actual runtime state, rather than infer it from requested flags."""
    evidence = getattr(controller, 'evidence', {})
    learning = evidence.get('parameter_learning')
    settings = getattr(controller, 'settings', None)
    adapter = getattr(controller, 'adapter', None)
    record = getattr(controller, 'record', None)
    return dict(
        actual_class=type(controller).__module__ + '.' + type(controller).__qualname__,
        controller=evidence.get('controller'), feedback_mode=evidence.get('feedback_mode'),
        parameter_learning_enabled=isinstance(learning, dict),
        parameter_learning=({key: learning.get(key) for key in
            ('version', 'gain_scale', 'tau_s', 'delay_s', 'last_update', 'settings', 'coefficient_learning')}
            if isinstance(learning, dict) else None),
        active_control_settings=asdict(settings) if is_dataclass(settings) else None,
        tau_s=getattr(adapter, 'tau', None), delay_s=getattr(adapter, 'delay', None),
        model_source=evidence.get('model_source'),
        private_model_lineage=evidence.get('model_library'),
        private_model_version=(getattr(adapter, 'model', {}) or {}).get('version'),
        priority_control=evidence.get('priority_control'),
        formal_mpc_qualified=bool(getattr(record, 'authorized_for_mpc', False)),
    )


def _version(state: dict | None) -> int | None:
    learning = (state or {}).get('parameter_learning') or {}
    version = learning.get('version')
    return version if type(version) is int and version >= 0 else None


def _flow(value) -> list[float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    if not all(isinstance(q, (int, float)) and not isinstance(q, bool) and math.isfinite(q) for q in value):
        return None
    return list(map(float, value))


def audit_decision(row: dict) -> dict:
    """Do not count speculative parameter changes as adopted controller state."""
    before, candidate = row.get('controller') or {}, row.get('proposed_controller') or {}
    period = row.get('source_period') or row.get('feedback_window') or {}
    committed = row.get('controller_state_committed')
    if type(committed) is bool:
        basis = 'explicit_state_commit'
    elif row.get('transaction_committed') is True or row.get('result') == 'prediction_feedback_updated_without_flow_change':
        committed, basis = True, 'legacy_verified_transaction_or_hold_result'
    else:
        committed, basis = None, 'commit_not_recorded'
    after = row.get('committed_controller')
    if after is None and committed is True:
        after = candidate
    if after is None and committed is False:
        after = before
    vb, vp, va = _version(before), _version(candidate), _version(after)
    proposed_updates = max(0, vp - vb) if vb is not None and vp is not None else None
    adopted_updates = (max(0, va - vb) if committed is True and vb is not None and va is not None
                       else 0 if committed is False else None)
    diagnostic = (candidate.get('parameter_learning') or {}).get('last_update') or {}
    diagnostic_end = diagnostic.get('source_window_end', diagnostic.get('window_end'))
    fresh = diagnostic_end is not None and diagnostic_end == period.get('window_end')
    attempted = diagnostic.get('fit_attempted') if fresh else None
    before_flow = _flow([period.get('q1'), period.get('q2')])
    actual_flow = _flow(row.get('verified_flows_ul_min'))
    transaction = row.get('transaction_committed') is True
    changed = (max(abs(a-b) for a, b in zip(before_flow, actual_flow)) > 1e-6
               if transaction and before_flow is not None and actual_flow is not None else None)
    def adopted_private_count(key):
        old = (before.get('priority_control') or {}).get(key)
        new = ((after or {}).get('priority_control') or {}).get(key)
        return (max(0,new-old) if committed is True and type(old) is int and type(new) is int
                else 0 if committed is False else None)
    return dict(
        epoch=period.get('epoch'), index=period.get('index'),
        window_start=period.get('window_start'), window_end=period.get('window_end'),
        actual_class=before.get('actual_class'), result=row.get('result'),
        controller_state_committed=committed, state_commit_evidence=basis,
        transaction_committed=transaction, verified_flow_change=changed,
        parameter_version_before=vb, parameter_version_proposed=vp, parameter_version_after=va,
        proposed_parameter_updates=proposed_updates, adopted_parameter_updates=adopted_updates,
        fit_attempted=attempted if type(attempted) is bool else None,
        learning_status=diagnostic.get('status') if fresh else None,
        proposed_gain_scale=(candidate.get('parameter_learning') or {}).get('gain_scale'),
        proposed_tau_s=(candidate.get('parameter_learning') or {}).get('tau_s'),
        committed_gain_scale=((after or {}).get('parameter_learning') or {}).get('gain_scale'),
        committed_tau_s=((after or {}).get('parameter_learning') or {}).get('tau_s'),
        before_flow=before_flow, verified_flow=actual_flow,
        nominal_target_plans=adopted_private_count('nominal_target_plans'),
        private_feedback_corrections=adopted_private_count('feedback_goal_corrections'),
    )


def control_report(solves: list[dict], *, runtime: dict | None = None,
                   periods: list[dict] | None = None, outcome: dict | None = None) -> dict:
    events = [audit_decision(row) for row in solves]
    statuses = Counter(e['learning_status'] for e in events if e['learning_status'] is not None)
    return dict(
        schema='control-path-audit-v1', runtime=runtime,
        counts=dict(
            observed_periods=len(periods) if periods is not None else None,
            solve_proposals=len(events),
            state_commits=sum(e['controller_state_committed'] is True for e in events),
            state_commit_unknown=sum(e['controller_state_committed'] is None for e in events),
            verified_transactions=sum(e['transaction_committed'] for e in events),
            verified_flow_changes=sum(e['verified_flow_change'] is True for e in events),
            transaction_flow_change_unknown=sum(e['transaction_committed'] and e['verified_flow_change'] is None for e in events),
            fitting_attempts=sum(e['fit_attempted'] is True for e in events),
            fitting_attempt_unknown=sum(e['parameter_version_before'] is not None and e['fit_attempted'] is None for e in events),
            proposed_parameter_updates=sum(e['proposed_parameter_updates'] or 0 for e in events),
            adopted_parameter_updates=sum(e['adopted_parameter_updates'] or 0 for e in events),
            nominal_target_plans=sum(e['nominal_target_plans'] or 0 for e in events),
            private_feedback_corrections=sum(e['private_feedback_corrections'] or 0 for e in events),
            uncommitted_candidate_updates=sum((e['proposed_parameter_updates'] or 0)
                for e in events if e['controller_state_committed'] is False),
        ),
        learning_status_counts=dict(statuses), events=events, target_outcome=outcome,
        scope='Read-only accounting; no hardware command or model promotion',
    )
