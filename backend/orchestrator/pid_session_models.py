from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class PIDFlowSample:
    sequence_no: int
    timestamp: float
    frame_id: int
    control_period_id: int
    q1_command_ul_min: float
    q2_command_ul_min: float
    q1_actual_ul_min: float | None
    q2_actual_ul_min: float | None
    target_diameter_um: float | None
    measured_diameter_um: float | None
    diameter_error_um: float
    droplet_speed_um_s: float | None
    adjustment: float
    pid_output: float
    kp: float
    ki: float
    kd: float
    adaptive_enabled: bool
    adaptive_active: bool
    feedback_frozen: bool
    reason: str


@dataclass(frozen=True, slots=True)
class PIDReplaySample:
    sequence_no: int
    timestamp: float
    elapsed_s: float
    q1_flow_ul_min: float | None
    q2_flow_ul_min: float | None
    target_diameter_um: float | None
    measured_diameter_um: float | None
    droplet_speed_um_s: float | None


@dataclass(frozen=True, slots=True)
class PIDReplayData:
    database_path: str
    session_id: str
    started_at_iso: str
    stopped_at_iso: str
    metadata: dict[str, Any]
    q1_flow_source: str
    q2_flow_source: str
    samples: tuple[PIDReplaySample, ...]

    @property
    def duration_s(self) -> float:
        return float(self.samples[-1].elapsed_s) if self.samples else 0.0
