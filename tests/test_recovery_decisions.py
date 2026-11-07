from __future__ import annotations

from backend.orchestrator.recovery import RecoveryEvidence, recovery_decision
import pytest


def test_operator_stop_and_actuator_fault_take_priority_over_research():
    for evidence, action in [(RecoveryEvidence(operator_stopped=True, mismatch_windows=4), "verify_stop"),
        (RecoveryEvidence(operator_stopped=True, stop_verified=True), "remain_stopped"),
        (RecoveryEvidence(actuator_fault=True, mismatch_windows=4), "stop_and_verify")]:
        result = recovery_decision(evidence)
        assert result["next_action"] == action
        assert result["freeze_feedback"] and not result["automatic_restart"] and not result["hardware_started"]


def test_bad_measurement_never_triggers_a_physical_unreachability_or_bo_decision():
    result = recovery_decision(RecoveryEvidence(measurement_valid=False, invalid_windows=4, mismatch_windows=4))
    assert result["next_action"] == "inspect_measurement"


def test_changed_view_or_model_coverage_requires_requalification():
    for evidence, action in [(RecoveryEvidence(geometry_valid=False), "revalidate_geometry"),
                             (RecoveryEvidence(model_covers_point=False), "identify_local_model")]:
        result = recovery_decision(evidence)
        assert result["next_action"] == action and result["invalidate_local_model"]


def test_persistent_mismatch_prepares_bounded_search_without_automatic_restart():
    result = recovery_decision(RecoveryEvidence(mismatch_windows=4))
    assert result["next_action"] == "prepare_bo" and not result["automatic_restart"]
    assert recovery_decision(RecoveryEvidence(mismatch_windows=4, search_budget_remaining=False))["next_action"] == "review_budget"
    assert recovery_decision(RecoveryEvidence())["next_action"] == "continue_monitoring"


def test_unknown_geometry_boolean_cannot_be_treated_as_valid():
    with pytest.raises(ValueError):
        recovery_decision(RecoveryEvidence(geometry_valid="false"))
