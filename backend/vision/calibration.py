from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


VALID_DEPTH_SOURCES = frozenset(
    {
        "nominal_mask_unverified",
        "profilometer",
        "confocal",
        "sem_cross_section",
        "offline_sphere_fit",
    }
)


@dataclass(frozen=True, slots=True)
class OpticalScaleReconciliation:
    """Reconcile nominal camera-microscope optics against known channel width W.

    Nominal optics (pixel_pitch_um / (objective_mag * relay_mag)) often deviate
    from true image scale due to objective/relay tolerance and C-mount mismatch.
    Comparing nominal scale against ``channel_width_um / measured_channel_span_px``
    exposes optical drift immediately while honestly tracking fabrication
    tolerance on nominal W (and NEVER silently setting physical_scale_verified=True).
    """

    sensor_pixel_pitch_um: float
    objective_magnification: float
    relay_magnification: float
    channel_width_um: float
    measured_channel_span_px: float
    nominal_um_per_px: float
    channel_derived_um_per_px: float
    effective_magnification: float
    relative_discrepancy: float
    channel_width_tolerance_um: float
    estimated_scale_uncertainty_um_per_px: float
    recommended_um_per_px: float
    status: str
    independent_physical_verification_required: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def reconcile_optical_scale(
    *,
    sensor_pixel_pitch_um: float,
    objective_magnification: float,
    channel_width_um: float,
    measured_channel_span_px: float,
    relay_magnification: float = 1.0,
    channel_span_std_px: float = 0.0,
    channel_width_tolerance_um: float = 2.0,
    max_nominal_discrepancy: float = 0.05,
    max_plausible_discrepancy: float = 0.25,
) -> OpticalScaleReconciliation:
    """Compute nominal vs channel-width-derived um/px scale and flag mismatch.

    Uses standard first-order error propagation combining wall-detection jitter
    (``channel_span_std_px``) and nominal mold/PDMS channel-width fabrication
    tolerance (``channel_width_tolerance_um``). Even when channel-derived scale
    is recommended over inaccurate nominal microscope optics, independent
    micrometer-reticle + offline free-sphere validation remains required before
    claiming verified physical metrology.
    """
    for name, val in (
        ("sensor_pixel_pitch_um", sensor_pixel_pitch_um),
        ("objective_magnification", objective_magnification),
        ("relay_magnification", relay_magnification),
        ("channel_width_um", channel_width_um),
        ("measured_channel_span_px", measured_channel_span_px),
    ):
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    for name, val in (
        ("channel_span_std_px", channel_span_std_px),
        ("channel_width_tolerance_um", channel_width_tolerance_um),
    ):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")

    nominal_scale = sensor_pixel_pitch_um / (objective_magnification * relay_magnification)
    channel_scale = channel_width_um / measured_channel_span_px
    eff_mag = sensor_pixel_pitch_um / channel_scale
    rel_disc = (channel_scale - nominal_scale) / nominal_scale

    # First-order relative uncertainty propagation: sqrt((dW/W)^2 + (dS/S)^2)
    rel_unc = math.hypot(
        channel_width_tolerance_um / channel_width_um,
        channel_span_std_px / measured_channel_span_px,
    )
    est_unc = channel_scale * rel_unc

    abs_disc = abs(rel_disc)
    if abs_disc <= max_nominal_discrepancy:
        status = "consistent_within_tolerance"
    elif abs_disc <= max_plausible_discrepancy:
        status = "nominal_optics_mismatch_use_channel_scale"
    else:
        status = "large_mismatch_verify_objective_relay_and_wall_width"

    return OpticalScaleReconciliation(
        sensor_pixel_pitch_um=float(sensor_pixel_pitch_um),
        objective_magnification=float(objective_magnification),
        relay_magnification=float(relay_magnification),
        channel_width_um=float(channel_width_um),
        measured_channel_span_px=float(measured_channel_span_px),
        nominal_um_per_px=float(nominal_scale),
        channel_derived_um_per_px=float(channel_scale),
        effective_magnification=float(eff_mag),
        relative_discrepancy=float(rel_disc),
        channel_width_tolerance_um=float(channel_width_tolerance_um),
        estimated_scale_uncertainty_um_per_px=float(est_unc),
        recommended_um_per_px=float(channel_scale),
        status=status,
        independent_physical_verification_required=True,
    )


def _is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _parse_strict_bool(value: Any, *, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{field_name} must be a JSON boolean (True/False), got {value!r}")


@dataclass(frozen=True, slots=True)
class PhysicalMetrologyRecord:
    """Independent physical geometry & offline free-sphere validation metadata."""

    channel_width_um: float
    channel_depth_um: float
    depth_source: str
    depth_uncertainty_um: float
    volume_correction_factor: float = 1.0
    end_correction_widths: float = 1.0 / 3.0
    offline_sphere_bias_um: float | None = None
    offline_sphere_loa_um: tuple[float, float] | None = None
    offline_sphere_n_droplets: int = 0
    offline_validation_sha256: str | None = None
    max_allowed_abs_bias_um: float = 2.0
    max_allowed_loa_half_width_um: float = 2.5
    physical_scale_verified: bool = False

    def __post_init__(self) -> None:
        self.validate()

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "PhysicalMetrologyRecord":
        raw_loa = values.get("offline_sphere_loa_um")
        loa: tuple[float, float] | None = None
        if raw_loa is not None:
            if not isinstance(raw_loa, (list, tuple)) or len(raw_loa) != 2:
                raise ValueError("offline_sphere_loa_um must be a 2-element sequence")
            loa = (float(raw_loa[0]), float(raw_loa[1]))
        raw_digest = values.get("offline_validation_sha256")
        digest = None if raw_digest is None else str(raw_digest).lower().strip()
        raw_verified = values.get("physical_scale_verified", False)
        verified = _parse_strict_bool(raw_verified, field_name="physical_scale_verified")
        record = cls(
            channel_width_um=float(values.get("channel_width_um", 0.0)),
            channel_depth_um=float(values.get("channel_depth_um", 0.0)),
            depth_source=str(values.get("depth_source", "")).strip(),
            depth_uncertainty_um=float(values.get("depth_uncertainty_um", -1.0)),
            volume_correction_factor=float(values.get("volume_correction_factor", 1.0)),
            end_correction_widths=float(values.get("end_correction_widths", 1.0 / 3.0)),
            offline_sphere_bias_um=(
                None
                if values.get("offline_sphere_bias_um") is None
                else float(values["offline_sphere_bias_um"])
            ),
            offline_sphere_loa_um=loa,
            offline_sphere_n_droplets=int(values.get("offline_sphere_n_droplets", 0)),
            offline_validation_sha256=digest,
            max_allowed_abs_bias_um=float(values.get("max_allowed_abs_bias_um", 2.0)),
            max_allowed_loa_half_width_um=float(values.get("max_allowed_loa_half_width_um", 2.5)),
            physical_scale_verified=verified,
        )
        record.validate()
        return record

    def validate(self) -> None:
        if not isinstance(self.physical_scale_verified, bool):
            raise ValueError("physical_scale_verified must be a boolean")
        if not math.isfinite(self.channel_width_um) or self.channel_width_um <= 0.0:
            raise ValueError("channel_width_um must be finite and positive")
        if not math.isfinite(self.channel_depth_um) or self.channel_depth_um <= 0.0:
            raise ValueError("channel_depth_um must be finite and positive")
        if self.depth_source not in VALID_DEPTH_SOURCES:
            raise ValueError(f"depth_source must be one of {sorted(VALID_DEPTH_SOURCES)}")
        if not math.isfinite(self.depth_uncertainty_um) or self.depth_uncertainty_um < 0.0:
            raise ValueError("depth_uncertainty_um must be finite and non-negative")
        if not math.isfinite(self.volume_correction_factor) or self.volume_correction_factor <= 0.0:
            raise ValueError("volume_correction_factor must be finite and positive")
        if not math.isfinite(self.end_correction_widths) or self.end_correction_widths < 0.0:
            raise ValueError("end_correction_widths must be finite and non-negative")
        if not math.isfinite(self.max_allowed_abs_bias_um) or self.max_allowed_abs_bias_um <= 0.0:
            raise ValueError("max_allowed_abs_bias_um must be finite and positive")
        if not math.isfinite(self.max_allowed_loa_half_width_um) or self.max_allowed_loa_half_width_um <= 0.0:
            raise ValueError("max_allowed_loa_half_width_um must be finite and positive")
        if self.offline_sphere_bias_um is not None and not math.isfinite(self.offline_sphere_bias_um):
            raise ValueError("offline_sphere_bias_um must be finite")
        if self.offline_sphere_loa_um is not None:
            lo, hi = self.offline_sphere_loa_um
            if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
                raise ValueError("offline_sphere_loa_um must be finite and ordered (low <= high)")
        if self.offline_sphere_n_droplets < 0:
            raise ValueError("offline_sphere_n_droplets must be non-negative")
        if self.offline_validation_sha256 is not None and not _is_sha256_hex(self.offline_validation_sha256):
            raise ValueError("offline_validation_sha256 must be a 64-character SHA-256 digest")
        if self.physical_scale_verified:
            if self.depth_source == "nominal_mask_unverified":
                raise ValueError("physical_scale_verified cannot be True with nominal_mask_unverified depth")
            if self.offline_sphere_n_droplets < 30:
                raise ValueError("physical_scale_verified requires at least 30 offline free-sphere droplets")
            if self.offline_sphere_bias_um is None or self.offline_sphere_loa_um is None:
                raise ValueError("physical_scale_verified requires offline Bland-Altman bias and LoA")
            if not self.offline_validation_sha256:
                raise ValueError("physical_scale_verified requires offline_validation_sha256")
            if abs(self.offline_sphere_bias_um) > self.max_allowed_abs_bias_um:
                raise ValueError(
                    f"offline_sphere_bias_um ({self.offline_sphere_bias_um:.3f}) exceeds "
                    f"max_allowed_abs_bias_um ({self.max_allowed_abs_bias_um:.3f})"
                )
            loa_half = 0.5 * (self.offline_sphere_loa_um[1] - self.offline_sphere_loa_um[0])
            if loa_half > self.max_allowed_loa_half_width_um:
                raise ValueError(
                    f"offline_sphere_loa half-width ({loa_half:.3f}) exceeds "
                    f"max_allowed_loa_half_width_um ({self.max_allowed_loa_half_width_um:.3f})"
                )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.offline_sphere_loa_um is not None:
            payload["offline_sphere_loa_um"] = list(self.offline_sphere_loa_um)
        return payload


@dataclass(frozen=True, slots=True)
class CalibrationRecord:
    schema_version: int
    calibration_id: str
    created_at: str
    magnification: str
    view_id: str
    pixel_to_micron: float
    uncertainty_um_per_px: float
    calibration_image_sha256: str
    cross_view_cv_percent: float | None = None
    physical_metrology: PhysicalMetrologyRecord | None = None

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> "CalibrationRecord":
        raw_metrology = values.get("physical_metrology")
        metrology = (
            None
            if raw_metrology is None
            else (
                raw_metrology
                if isinstance(raw_metrology, PhysicalMetrologyRecord)
                else PhysicalMetrologyRecord.from_mapping(raw_metrology)
            )
        )
        record = cls(
            schema_version=int(values.get("schema_version", 0)),
            calibration_id=str(values.get("calibration_id", "")).strip(),
            created_at=str(values.get("created_at", "")).strip(),
            magnification=str(values.get("magnification", "")).strip(),
            view_id=str(values.get("view_id", "")).strip(),
            pixel_to_micron=float(values.get("pixel_to_micron", 0.0)),
            uncertainty_um_per_px=float(values.get("uncertainty_um_per_px", -1.0)),
            calibration_image_sha256=str(values.get("calibration_image_sha256", "")).lower().strip(),
            cross_view_cv_percent=(
                None
                if values.get("cross_view_cv_percent") is None
                else float(values["cross_view_cv_percent"])
            ),
            physical_metrology=metrology,
        )
        record.validate()
        return record

    def validate(self) -> None:
        if self.schema_version not in (1, 2):
            raise ValueError("unsupported calibration schema_version; expected 1 or 2")
        if self.schema_version == 1 and self.physical_metrology is not None:
            raise ValueError("physical_metrology requires calibration schema_version 2")
        if self.schema_version == 2 and self.physical_metrology is None:
            raise ValueError("calibration schema_version 2 requires physical_metrology")
        if not self.calibration_id or not self.magnification or not self.view_id:
            raise ValueError("calibration_id, magnification and view_id are required")
        try:
            datetime.fromisoformat(self.created_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("calibration created_at must be ISO-8601") from exc
        if not math.isfinite(self.pixel_to_micron) or self.pixel_to_micron <= 0.0:
            raise ValueError("calibration pixel_to_micron must be finite and positive")
        if not math.isfinite(self.uncertainty_um_per_px) or self.uncertainty_um_per_px < 0.0:
            raise ValueError("calibration uncertainty_um_per_px must be finite and non-negative")
        digest = self.calibration_image_sha256
        if not _is_sha256_hex(digest):
            raise ValueError("calibration_image_sha256 must be a 64-character SHA-256 digest")
        if self.cross_view_cv_percent is not None and (
            not math.isfinite(self.cross_view_cv_percent) or self.cross_view_cv_percent < 0.0
        ):
            raise ValueError("cross_view_cv_percent must be finite and non-negative")
        if self.physical_metrology is not None:
            self.physical_metrology.validate()

    @property
    def physical_scale_verified(self) -> bool:
        return bool(self.physical_metrology is not None and self.physical_metrology.physical_scale_verified)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.schema_version == 1 and self.physical_metrology is None:
            payload.pop("physical_metrology", None)
        elif self.physical_metrology is not None:
            payload["physical_metrology"] = self.physical_metrology.to_dict()
        return payload

    @staticmethod
    def image_sha256(image_path: str | Path) -> str:
        digest = hashlib.sha256()
        with Path(image_path).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()


def load_calibration(path: str | Path) -> CalibrationRecord:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("calibration file root must be an object")
    return CalibrationRecord.from_mapping(payload)
