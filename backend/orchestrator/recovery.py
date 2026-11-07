"""Read-only recovery decisions; never starts BO, pumps or a controller."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RecoveryEvidence:
    operator_stopped: bool = False
    actuator_fault: bool = False
    stop_verified: bool = False
    geometry_valid: bool = True
    measurement_valid: bool = True
    invalid_windows: int = 0
    mismatch_windows: int = 0
    model_covers_point: bool = True
    search_budget_remaining: bool = True


def recovery_decision(evidence: RecoveryEvidence, *, persistence: int = 3) -> dict:
    if (type(persistence) is not int or persistence < 2
            or any(type(v) is not bool for v in (evidence.operator_stopped, evidence.actuator_fault,
                evidence.stop_verified, evidence.geometry_valid, evidence.measurement_valid,
                evidence.model_covers_point, evidence.search_budget_remaining))
            or any(type(v) is not int or v < 0 for v in (evidence.invalid_windows, evidence.mismatch_windows))):
        raise ValueError("Invalid recovery persistence evidence")
    def result(action, reason, *, freeze=True, invalidate=False):
        return dict(next_action=action, reason=reason, freeze_feedback=freeze,
                    invalidate_local_model=invalidate, hardware_started=False, automatic_restart=False)
    if evidence.operator_stopped:
        return result("remain_stopped" if evidence.stop_verified else "verify_stop", "Operator stop has priority")
    if evidence.actuator_fault:
        return result("inspect_after_stop" if evidence.stop_verified else "stop_and_verify", "Actuator fault blocks search")
    if not evidence.geometry_valid:
        return result("revalidate_geometry", "A changed view invalidates measurement/model correspondence", invalidate=True)
    if not evidence.measurement_valid or evidence.invalid_windows:
        return result("inspect_measurement" if evidence.invalid_windows >= persistence else "await_valid_window",
                      "Missing measurements are not evidence of physical unreachability")
    if not evidence.model_covers_point:
        return result("identify_local_model", "Current point is outside the qualified local model", invalidate=True)
    if evidence.mismatch_windows >= persistence:
        if not evidence.search_budget_remaining:
            return result("review_budget", "No remaining search budget; do not extend the experiment")
        return result("prepare_bo", "Persistent valid mismatch: prepare BO after current lifecycle checks", invalidate=True)
    return result("continue_monitoring", "No persistent mismatch", freeze=False)
