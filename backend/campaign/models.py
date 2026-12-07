"""Core immutable data models and protocol definitions for unified bench campaigns."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

from backend.pump_hardware.invariants import (
    STRICT_Q1_Q2_GAP_UL_MIN,
    q1_is_strictly_above_q2,
)

VALID_PAPER_TRACKS = frozenset({"sjr1", "sjr2", "sjr3", "shared"})
VALID_CAMPAIGN_MODES = frozenset(
    {"sealed_scan", "isolated_restart", "paired_closed_loop", "multi_arm_closed_loop", "long_horizon_watch"}
)
VALID_REGIME_LABELS = frozenset(
    {"complete_droplet", "unbroken_filament", "half_droplet", "occluded", "no_droplets", "undetermined"}
)
VALID_TRANSACTION_KINDS = frozenset(
    {
        "calibration_explore",
        "nominal_step",
        "feedback_correction",
        "baseline_reset",
        "isolated_restart",
    }
)


@dataclass(frozen=True, slots=True)
class FlowPair:
    """Oil (Q1) and water (Q2) flow pair in uL/min enforcing Q1 - Q2 >= 0.2."""

    q1_ul_min: float
    q2_ul_min: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.q1_ul_min) and math.isfinite(self.q2_ul_min)):
            raise ValueError("Flow rates must be finite")
        if self.q1_ul_min <= 0.0 or self.q2_ul_min <= 0.0:
            raise ValueError("Flow rates must be positive")
        if not q1_is_strictly_above_q2(self.q1_ul_min, self.q2_ul_min):
            raise ValueError(
                f"Flow pair ({self.q1_ul_min}, {self.q2_ul_min}) violates "
                f"Q1 - Q2 >= {STRICT_Q1_Q2_GAP_UL_MIN} uL/min"
            )

    @property
    def ratio(self) -> float:
        return self.q1_ul_min / self.q2_ul_min

    @property
    def total(self) -> float:
        return self.q1_ul_min + self.q2_ul_min

    def matches(self, other: "FlowPair", *, tol_ul_min: float = 0.05) -> bool:
        return (
            abs(self.q1_ul_min - other.q1_ul_min) <= tol_ul_min
            and abs(self.q2_ul_min - other.q2_ul_min) <= tol_ul_min
        )

    def as_tuple(self) -> tuple[float, float]:
        return (self.q1_ul_min, self.q2_ul_min)

    def to_dict(self) -> dict[str, float]:
        return {
            "q1_ul_min": self.q1_ul_min,
            "q2_ul_min": self.q2_ul_min,
            "ratio": self.ratio,
            "total_ul_min": self.total,
        }


@dataclass(frozen=True, slots=True)
class WindowObservation:
    """One periodic control/measurement window (typically 10 s)."""

    epoch: int
    window_index: int
    source_start_s: float
    source_end_s: float
    valid_frames: int
    expected_frames: int
    mean_um: float | None
    median_um: float | None
    cv_percent: float | None = None
    regime_label: str = "complete_droplet"
    measurement_quality: str = "accepted"
    flow_readback: FlowPair | None = None
    effective_droplet_count: int | None = None
    conformal_p_median: float | None = None
    filament_frame_fraction: float | None = None
    metrology: dict[str, Any] | None = None
    latency_ms: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.expected_frames <= 0:
            raise ValueError("expected_frames must be positive")
        if not 0 <= self.valid_frames <= self.expected_frames:
            raise ValueError("valid_frames must be within [0, expected_frames]")
        if not (math.isfinite(self.source_start_s) and math.isfinite(self.source_end_s)):
            raise ValueError("Window source timestamps must be finite")
        if self.source_end_s < self.source_start_s:
            raise ValueError("source_end_s must be >= source_start_s")
        if self.regime_label not in VALID_REGIME_LABELS:
            raise ValueError(f"Unsupported regime_label: {self.regime_label!r}")

    @property
    def coverage(self) -> float:
        return self.valid_frames / self.expected_frames

    @property
    def center_um(self) -> float | None:
        return self.median_um if self.median_um is not None else self.mean_um

    def is_valid(self, min_coverage: float = 0.9) -> bool:
        return (
            self.measurement_quality == "accepted"
            and self.regime_label == "complete_droplet"
            and self.center_um is not None
            and math.isfinite(self.center_um)
            and self.coverage >= min_coverage
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["coverage"] = self.coverage
        if self.flow_readback is not None:
            payload["flow_readback"] = self.flow_readback.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class PumpTransactionRecord:
    """Verified stop-write-restart transaction aligned with 5 monotonic timestamps."""

    transaction_id: str
    kind: str
    requested: FlowPair
    encoded: FlowPair
    readback: FlowPair
    ok: bool
    stop_started_s: float | None = None
    stop_verified_s: float | None = None
    params_verified_s: float | None = None
    start_called_s: float | None = None
    run_verified_s: float | None = None
    error: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_TRANSACTION_KINDS:
            raise ValueError(f"Unsupported transaction kind: {self.kind!r}")
        raw_stamps = (
            self.stop_started_s,
            self.stop_verified_s,
            self.params_verified_s,
            self.start_called_s,
            self.run_verified_s,
        )
        for t in raw_stamps:
            if t is not None and not math.isfinite(t):
                raise ValueError("Pump transaction timestamps must be finite")
        if self.ok and any(t is None for t in raw_stamps):
            raise ValueError("Successful pump transaction (ok=True) requires all 5 monotonic event timestamps")
        stamps = [t for t in raw_stamps if t is not None]
        if any(b < a for a, b in zip(stamps, stamps[1:])):
            raise ValueError("Pump transaction timestamps must be monotonically non-decreasing")

    @property
    def duration_s(self) -> float | None:
        if self.stop_started_s is None or self.run_verified_s is None:
            return None
        return self.run_verified_s - self.stop_started_s

    def to_dict(self) -> dict[str, Any]:
        return {
            "transaction_id": self.transaction_id,
            "kind": self.kind,
            "requested": self.requested.to_dict(),
            "encoded": self.encoded.to_dict(),
            "readback": self.readback.to_dict(),
            "ok": self.ok,
            "stop_started_s": self.stop_started_s,
            "stop_verified_s": self.stop_verified_s,
            "params_verified_s": self.params_verified_s,
            "start_called_s": self.start_called_s,
            "run_verified_s": self.run_verified_s,
            "duration_s": self.duration_s,
            "error": self.error,
        }


@dataclass(frozen=True, slots=True)
class CampaignProtocol:
    """Pre-registered, immutable protocol specification shared by all 3 paper tracks."""

    protocol_id: str
    paper_track: str
    mode: str
    chip_id: str
    fluid_system: str
    baseline_flow: FlowPair
    target_diameter_um: float
    tolerance_um: float
    hold_windows: int = 6
    window_period_s: float = 10.0
    max_acquisition_s: float = 300.0
    min_window_coverage: float = 0.9
    max_baseline_drift_um: float = 0.30
    max_steady_spread_um: float = 1.50
    max_steady_trend_um: float = 1.00
    max_window_gap_s: float = 1.0
    fixed_q2_ul_min: float | None = None
    allow_q2_control: bool = False
    min_oil_reserve_ul: float = 150.0
    min_water_reserve_ul: float = 150.0
    calibration_sha256: str = ""
    model_bundle_sha256: str = ""
    physical_scale_verified: bool = False
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.protocol_id.strip():
            raise ValueError("protocol_id is required")
        if self.paper_track not in VALID_PAPER_TRACKS:
            raise ValueError(f"paper_track must be one of {sorted(VALID_PAPER_TRACKS)}")
        if self.mode not in VALID_CAMPAIGN_MODES:
            raise ValueError(f"mode must be one of {sorted(VALID_CAMPAIGN_MODES)}")
        if not self.chip_id.strip():
            raise ValueError("chip_id is required")
        if self.target_diameter_um <= 0.0 or not math.isfinite(self.target_diameter_um):
            raise ValueError("target_diameter_um must be finite and positive")
        if self.tolerance_um <= 0.0 or not math.isfinite(self.tolerance_um):
            raise ValueError("tolerance_um must be finite and positive")
        if self.hold_windows < 1:
            raise ValueError("hold_windows must be >= 1")
        if self.window_period_s <= 0.0 or self.max_acquisition_s <= 0.0:
            raise ValueError("window_period_s and max_acquisition_s must be positive")
        if not 0.0 < self.min_window_coverage <= 1.0:
            raise ValueError("min_window_coverage must be in (0, 1]")
        if self.max_steady_spread_um <= 0.0 or not math.isfinite(self.max_steady_spread_um):
            raise ValueError("max_steady_spread_um must be finite and positive")
        if self.max_steady_trend_um <= 0.0 or not math.isfinite(self.max_steady_trend_um):
            raise ValueError("max_steady_trend_um must be finite and positive")
        if self.max_window_gap_s < 0.0 or not math.isfinite(self.max_window_gap_s):
            raise ValueError("max_window_gap_s must be finite and non-negative")
        if not self.allow_q2_control and self.fixed_q2_ul_min is not None:
            if not math.isclose(self.baseline_flow.q2_ul_min, self.fixed_q2_ul_min, abs_tol=1e-6):
                raise ValueError("baseline_flow.q2_ul_min must match fixed_q2_ul_min when Q2 is fixed")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["baseline_flow"] = self.baseline_flow.to_dict()
        return payload

    def protocol_sha256(self) -> str:
        encoded = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
