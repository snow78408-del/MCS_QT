"""Control Tier 1 metrology and fail-closed supervision."""
from __future__ import annotations

from dataclasses import dataclass
import math

from ..vision.plug_geometry import (
    conditional_plug_metrology,
    equivalent_sphere_diameter_px,
    motion_blur_compensated_plug_length_um,
)
from .models import FlowPair, WindowObservation


@dataclass(frozen=True, slots=True)
class Tier1Metrology:
    width_um: float = 50.0
    height_um: float = 50.0
    volume_correction_factor: float = 1.0
    exposure_s: float = 80e-6
    slip_ratio_kappa: float = 1.0
    physical_diameter_validated: bool = False

    def __post_init__(self) -> None:
        conditional_plug_metrology(self.width_um, self.height_um, self.volume_correction_factor)
        if not (math.isfinite(self.exposure_s) and self.exposure_s >= 0
                and math.isfinite(self.slip_ratio_kappa) and self.slip_ratio_kappa > 0
                and type(self.physical_diameter_validated) is bool):
            raise ValueError("Valid exposure, slip factor and explicit validation status required")

    def diameter_um(self, apparent_um: float, flow: FlowPair) -> float:
        length = motion_blur_compensated_plug_length_um(
            apparent_um, flow.total, self.width_um, self.height_um, self.exposure_s, self.slip_ratio_kappa,
        )
        return equivalent_sphere_diameter_px(length, self.height_um, self.width_um, self.volume_correction_factor)

    def evidence(self, *, wall_status: str, static_artifact: bool = False,
                 optical_fault: bool = False, source_frames: tuple[str, ...] = ()) -> dict:
        return dict(
            conditional_plug_metrology(self.width_um, self.height_um, self.volume_correction_factor),
            version="tier1_blur_rounded_duct_plug_v1", exposure_s=self.exposure_s,
            slip_ratio_kappa=self.slip_ratio_kappa, physical_diameter_validated=self.physical_diameter_validated,
            metrology_scope="calibrated" if self.physical_diameter_validated else "provisional_blur_physics",
            wall_status=wall_status, static_artifact=static_artifact, optical_fault=optical_fault,
            source_frames=source_frames,
        )


@dataclass(frozen=True, slots=True)
class GateDecision:
    state: str
    allow_measurement: bool = False
    fallback: FlowPair | None = None
    failed_flow: FlowPair | None = None
    filament_windows: int = 0


class FaultTolerantSupervisoryGate:
    """One uninterrupted confirmation run per flow and one fallback per reset."""

    def __init__(self, *, min_coverage: float = .9, filament_windows: int = 2) -> None:
        if not 0 < min_coverage <= 1 or type(filament_windows) is not int or filament_windows < 1:
            raise ValueError("Valid window coverage and filament confirmation count required")
        self.min_coverage = min_coverage
        self.filament_windows = filament_windows
        self.reset()

    def reset(self) -> None:
        self._last_film: tuple[int, int, FlowPair] | None = None
        self._film_count = 0
        self._fallback_used = False
        self._stop_required = False

    def evaluate(self, window: WindowObservation, *, restarting: bool, exploring: bool,
                 safe_anchor: FlowPair | None) -> GateDecision:
        if self._stop_required:
            return GateDecision("safe_stop_required")
        metadata = window.metrology or {}
        if metadata.get("wall_status") != "centered":
            state = "wall_evidence_blocked"
        elif metadata.get("static_artifact") is not False:
            state = "static_artifact_blocked"
        elif window.regime_label == "occluded" or metadata.get("optical_fault") is not False:
            state = "occlusion_hold"
        elif window.flow_readback is None:
            state = "readback_unconfirmed"
        elif restarting:
            state = "restart_transient_hold"
        elif (window.regime_label == "unbroken_filament"
              or (window.filament_frame_fraction is not None and window.filament_frame_fraction > 0)):
            return self._filament(window, window.flow_readback, exploring, safe_anchor)
        elif (window.filament_frame_fraction is not None
              and (not math.isfinite(window.filament_frame_fraction) or window.filament_frame_fraction < 0)):
            state = "filament_evidence_unresolved"
        elif not window.is_valid(self.min_coverage) or window.center_um <= 0:
            state = "measurement_hold"
        else:
            state = "accepted"
        self._last_film = None
        self._film_count = 0
        return GateDecision(state, allow_measurement=state == "accepted")

    def _filament(self, window: WindowObservation, flow: FlowPair, exploring: bool,
                  safe_anchor: FlowPair | None) -> GateDecision:
        previous = self._last_film
        adjacent = (previous is not None and previous[0] == window.epoch
                    and previous[1] + 1 == window.window_index and previous[2].matches(flow))
        self._film_count = self._film_count + 1 if adjacent else 1
        self._last_film = (window.epoch, window.window_index, flow)
        fields = dict(filament_windows=self._film_count)
        if self._film_count < self.filament_windows:
            return GateDecision("filament_confirmation_hold", **fields)
        if exploring:
            return GateDecision("exploration_filament_boundary", failed_flow=flow, **fields)
        if not self._fallback_used and safe_anchor is not None and not safe_anchor.matches(flow):
            self._fallback_used = True
            return GateDecision("filament_safe_anchor_probe", fallback=safe_anchor, failed_flow=flow, **fields)
        self._stop_required = True
        return GateDecision("safe_stop_required", failed_flow=flow, **fields)
