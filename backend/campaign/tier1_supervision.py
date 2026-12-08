"""Control Tier 1 metrology and fail-closed supervision."""
from __future__ import annotations

from dataclasses import dataclass
import json
from hashlib import sha256
import math
from pathlib import Path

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
    scale_um_per_px: float | None = None
    q1_range: tuple[float, float] | None = None
    fixed_q2_ul_min: float | None = None
    acceptance_status: str | None = None
    endpoint_offset_um: float = 0.0
    observation_geometry: str = "confined_pancake_50um"
    model_name: str | None = None

    def __post_init__(self) -> None:
        conditional_plug_metrology(self.width_um, self.height_um, self.volume_correction_factor)
        if not (math.isfinite(self.exposure_s) and self.exposure_s >= 0
                and math.isfinite(self.slip_ratio_kappa) and self.slip_ratio_kappa > 0
                and math.isfinite(self.endpoint_offset_um)
                and type(self.physical_diameter_validated) is bool):
            raise ValueError("Valid exposure, slip factor and explicit validation status required")

    @classmethod
    def from_calibration_file(
        cls,
        path: str | Path,
        *,
        allow_unaccepted: bool = False,
        allow_in_chip_bias_observed: bool = False,
    ) -> Tier1Metrology:
        """Read the versioned nominal-duct calibration without promoting a candidate."""
        with Path(path).open(encoding="utf-8-sig") as stream:
            payload = json.load(stream)

        def number(value: object) -> float:
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Expected a finite positive calibration number")
            return float(value)

        try:
            version = payload["schema_version"]
            if type(version) is not int or version not in (1, 2):
                raise ValueError("Unsupported Tier 1 calibration version")
            status = payload["acceptance_status"]
            validated = payload["physical_diameter_validated"]
            if status not in {"pending_architect_review", "accepted", "accepted_in_chip_bias_observed"} or type(validated) is not bool:
                raise ValueError("Invalid calibration acceptance declaration")
            if validated is not (status == "accepted"):
                raise ValueError("Inconsistent calibration acceptance and physical validation")
            domain = payload["applicability"]
            width, height = map(number, domain["channel_um"])
            q1_min, q1_max = map(number, domain["q1_range"])
            exposure = number(domain["exposure_us"])
            q2 = number(domain["q2_ul_min"])
            scale = number(payload["scale_um_per_px"])
            parameters = payload["recommended_model"]
            model = parameters["name"]
            film = number(parameters["c_film"])
            slip = number(parameters["kappa"])
            offset = parameters.get("endpoint_offset_um", 0.)
            geometry = payload.get("observation_geometry", "confined_pancake_50um")
            if (version == 2 and (payload["observation_geometry"] != "confined_pancake_50um"
                                 or "manifest_sha256" not in payload)):
                raise ValueError("Version 2 requires pancake geometry and a manifest pointer")
        except (AttributeError, KeyError, TypeError) as exc:
            raise ValueError("Incomplete Tier 1 calibration") from exc
        anchored = model == "M4_exposure_anchored_offset"
        if (model not in ("M1_mean_velocity", "M2_joint_blur_film", "M4_exposure_anchored_offset")
                or type(offset) not in (int, float) or not math.isfinite(offset)
                or (anchored and (version != 2 or not -10. <= offset <= 40.))
                or (not anchored and offset != 0.)
                or (model == "M1_mean_velocity" and slip != 1.0)
                or not ((.25 if anchored else .80) <= slip <= 1.50 and .50 <= film <= 1.05)
                or (width, height) != (50., 50.) or exposure != 80. or q2 != 20.
                or not 30. <= q1_min < q1_max <= 70.):
            raise ValueError("Tier 1 calibration is outside its supported physical domain")
        in_chip_approved = status == "accepted_in_chip_bias_observed"
        if not validated and not allow_unaccepted and not (in_chip_approved and allow_in_chip_bias_observed):
            raise ValueError("Tier 1 calibration is awaiting independent acceptance")
        if "manifest_sha256" in payload:
            pointer = payload["manifest_sha256"]
            if pointer is None:
                if validated or in_chip_approved:
                    raise ValueError("Accepted calibration requires a sealed manifest")
            else:
                manifest = Path(path).with_name("manifest.json")
                if (not isinstance(pointer, str) or len(pointer) != 64 or not manifest.is_file()
                        or sha256(manifest.read_bytes()).hexdigest() != pointer):
                    raise ValueError("Tier 1 calibration manifest hash mismatch")
        elif in_chip_approved:
            raise ValueError("In-chip approved calibration requires a sealed manifest")
        return cls(width, height, film, exposure * 1e-6, slip, validated,
                   scale, (q1_min, q1_max), q2, status, offset, geometry, model)

    def live_hardware_authorized(self, *, allow_in_chip_bias_observed: bool = False) -> bool:
        if self.acceptance_status == "accepted" and self.physical_diameter_validated is True:
            return True
        return bool(
            allow_in_chip_bias_observed
            and self.acceptance_status == "accepted_in_chip_bias_observed"
            and self.physical_diameter_validated is False
        )

    def covers_flow(self, flow: FlowPair) -> bool:
        return (self.q1_range is None
                or (self.q1_range[0] <= flow.q1_ul_min <= self.q1_range[1]
                    and math.isclose(flow.q2_ul_min, self.fixed_q2_ul_min, abs_tol=1e-6)))

    def matches_exposure(self, exposure_us: object) -> bool:
        return (type(exposure_us) in (int, float) and exposure_us > 0.
                and math.isclose(exposure_us * 1e-6, self.exposure_s, rel_tol=.005))

    def diameter_um(self, apparent_um: float, flow: FlowPair) -> float:
        if not self.covers_flow(flow):
            raise ValueError("Current readback is outside the metrology calibration domain")
        length = motion_blur_compensated_plug_length_um(
            apparent_um, flow.total, self.width_um, self.height_um, self.exposure_s, self.slip_ratio_kappa,
            self.endpoint_offset_um,
        )
        return equivalent_sphere_diameter_px(length, self.height_um, self.width_um, self.volume_correction_factor)

    def evidence(self, *, wall_status: str, static_artifact: bool = False,
                 optical_fault: bool = False, source_frames: tuple[str, ...] = ()) -> dict:
        return dict(
            conditional_plug_metrology(self.width_um, self.height_um, self.volume_correction_factor),
            version="tier1_blur_rounded_duct_plug_v1", exposure_s=self.exposure_s,
            slip_ratio_kappa=self.slip_ratio_kappa, physical_diameter_validated=self.physical_diameter_validated,
            metrology_scope=(
                "calibrated"
                if self.physical_diameter_validated
                else (
                    "in_chip_calibrated_bias_observed"
                    if self.acceptance_status == "accepted_in_chip_bias_observed"
                    else "provisional_blur_physics"
                )
            ),
            wall_status=wall_status, static_artifact=static_artifact, optical_fault=optical_fault,
            source_frames=source_frames,
            scale_um_per_px=self.scale_um_per_px, q1_range=self.q1_range,
            fixed_q2_ul_min=self.fixed_q2_ul_min, acceptance_status=self.acceptance_status,
            endpoint_offset_um=self.endpoint_offset_um, observation_geometry=self.observation_geometry,
            model_name=self.model_name,
        )


@dataclass(frozen=True, slots=True)
class GateDecision:
    state: str
    allow_measurement: bool = False
    fallback: FlowPair | None = None
    failed_flow: FlowPair | None = None
    filament_windows: int = 0


@dataclass(frozen=True, slots=True)
class Tier1LivePreflight:
    """Operator-verified checks required before authorizing a live campaign."""

    hardware_and_reserve_confirmed: bool = False
    optical_scale_confirmed: bool = False
    wall_centering_confirmed: bool = False
    raw_phase_and_air_reviewed: bool = False
    versions_and_stop_path_frozen: bool = False

    def require(self) -> None:
        checks = {
            "hardware_and_reserve": self.hardware_and_reserve_confirmed,
            "optical_scale": self.optical_scale_confirmed,
            "wall_centering": self.wall_centering_confirmed,
            "raw_phase_and_air": self.raw_phase_and_air_reviewed,
            "versions_and_stop_path": self.versions_and_stop_path_frozen,
        }
        missing = [name for name, passed in checks.items() if passed is not True]
        if missing:
            raise ValueError(f"Live Tier 1 preflight incomplete: {', '.join(missing)}")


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
        if window.regime_label == "occluded" or metadata.get("optical_fault") is True:
            state = "occlusion_hold"
        elif metadata.get("wall_status") != "centered":
            state = "wall_evidence_blocked"
        elif metadata.get("static_artifact") is not False:
            state = "static_artifact_blocked"
        elif metadata.get("optical_fault") is not False:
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
