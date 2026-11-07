"""Read-only decisions for BO -> independent identification -> qualified MPC."""
from __future__ import annotations

from typing import Any
import math

from ..pid_control.calibration import PlantCalibrationRecord
from ..pump_hardware.invariants import q1_is_strictly_above_q2


def target_workflow_status(
    target_um: float, optimization: dict[str, Any] | None,
    calibration: PlantCalibrationRecord | None, controller: str,
) -> dict[str, Any]:
    optimization = optimization or {}
    point = optimization.get("confirmed_operating_point")
    target_matches = optimization.get("target_diameter_um") == target_um
    confirmed = bool(point and optimization.get("completed") and target_matches)
    covered = True
    if confirmed and calibration is not None:
        q1, q2 = float(point["q1"]), float(point["q2"])
        covered = (math.isfinite(q1) and math.isfinite(q2)
                   and calibration.q1_min <= q1 <= calibration.q1_max
                   and calibration.q2_min <= q2 <= calibration.q2_max
                   and q1 + q2 <= calibration.total_flow_max
                   and q1_is_strictly_above_q2(q1, q2, calibration.min_q1_q2_gap))
    if calibration is not None and calibration.authorized_for_mpc and covered:
        return dict(stage="mpc_configured" if controller == "MPC" else "mpc_model_ready",
                    next_action="initialize_and_verify" if controller == "MPC" else "select_mpc",
                    reason="独立MPC模型验证通过；目标可达性和现场跟踪仍需验证", hardware_started=False)
    if not confirmed:
        return dict(stage="search_required", next_action="run_bo",
                    reason="需要当前目标的已确认工作点；最佳已观测点不能代替确认", hardware_started=False)
    return dict(stage="identification_required", next_action="stop_and_identify",
                reason=("现有MPC模型范围不覆盖确认工作点，需在该点重新辨识"
                        if not covered else "已确认流量工作点，下一步在该点独立辨识Q1/Q2动态并验证MPC模型"),
                baseline_q1=float(point["q1"]), baseline_q2=float(point["q2"]),
                target_diameter_um=target_um, require_mpc_validation=True,
                hardware_started=False)
