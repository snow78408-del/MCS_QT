from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from enum import Enum
from pathlib import Path
from typing import Any

from backend.vision.config import ChannelRegionConfig, DetectorConfig

from .paths import user_data_dir


DEFAULT_VISION_TUNING_PATH = user_data_dir() / "config" / "vision_tuning_parameters.json"
VISION_TUNING_SCHEMA_VERSION = 1


class TuningLoadStatus(str, Enum):
    LOADED = "loaded"
    CREATED = "created"
    INVALID = "invalid"


@dataclass(frozen=True)
class TuningLoadResult:
    status: TuningLoadStatus
    detector: DetectorConfig
    channel_region: ChannelRegionConfig
    error: str = ""


class VisionTuningSettingsStore:
    """Strict, user-scoped persistence for the algorithm tuning page."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.path = Path(path) if path is not None else DEFAULT_VISION_TUNING_PATH

    def load_or_create(self) -> TuningLoadResult:
        defaults = self._defaults()
        if not self.path.exists():
            self.save(*defaults)
            return TuningLoadResult(TuningLoadStatus.CREATED, *defaults)

        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            detector, channel = self._decode(payload)
        except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
            return TuningLoadResult(TuningLoadStatus.INVALID, *defaults, error=str(exc))
        return TuningLoadResult(TuningLoadStatus.LOADED, detector, channel)

    def save(self, detector: DetectorConfig, channel_region: ChannelRegionConfig) -> None:
        detector = DetectorConfig(**asdict(detector))
        detector.measurement_mode = "generation_plug"
        # Validate before replacing the last usable file.
        self._validate_section(asdict(detector), DetectorConfig(), "detector")
        self._validate_section(asdict(channel_region), ChannelRegionConfig(), "channel_region")
        payload = {
            "schema_version": VISION_TUNING_SCHEMA_VERSION,
            "detector": asdict(detector),
            "channel_region": asdict(channel_region),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
        finally:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def delete_and_create_defaults(self) -> tuple[DetectorConfig, ChannelRegionConfig]:
        self.path.unlink(missing_ok=True)
        defaults = self._defaults()
        self.save(*defaults)
        return defaults

    @staticmethod
    def _defaults() -> tuple[DetectorConfig, ChannelRegionConfig]:
        return DetectorConfig(measurement_mode="generation_plug"), ChannelRegionConfig()

    def _decode(self, payload: Any) -> tuple[DetectorConfig, ChannelRegionConfig]:
        if not isinstance(payload, dict):
            raise ValueError("参数文件根节点必须是对象")
        expected_root = {"schema_version", "detector", "channel_region"}
        if set(payload) != expected_root:
            raise ValueError("参数文件字段与当前算法不一致")
        if payload["schema_version"] != VISION_TUNING_SCHEMA_VERSION:
            raise ValueError(f"不支持的参数版本：{payload['schema_version']!r}")

        detector_values = self._validate_section(payload["detector"], DetectorConfig(), "detector")
        channel_values = self._validate_section(
            payload["channel_region"], ChannelRegionConfig(), "channel_region"
        )
        detector = DetectorConfig(**detector_values)
        detector.measurement_mode = "generation_plug"
        return detector, ChannelRegionConfig(**channel_values)

    @staticmethod
    def _validate_section(values: Any, defaults: object, section: str) -> dict[str, Any]:
        if not isinstance(values, dict):
            raise ValueError(f"{section} 必须是对象")
        values = dict(values)
        expected = {item.name for item in fields(defaults)}
        # Older schema-v1 files predate full capsule-outline validation. Keep
        # the other user-tuned values and fill only this new safety parameter.
        if section == "detector" and "generation_min_capsule_outline_ratio" not in values:
            values["generation_min_capsule_outline_ratio"] = float(
                getattr(defaults, "generation_min_capsule_outline_ratio")
            )
        if section == "detector" and "generation_min_raw_outline_contrast" not in values:
            values["generation_min_raw_outline_contrast"] = float(
                getattr(defaults, "generation_min_raw_outline_contrast")
            )
        # Files written before the capsule-outline rule changed predate the three
        # geometric parameters that rule now reads. Without them the whole
        # profile is rejected and every other tuned value is silently lost.
        if section == "detector":
            # Pre-phase-profile files retain every saved setting. Only these
            # known additions receive defaults; unknown/missing old keys fail.
            for name in (
                "generation_phase_intensity_scale",
                "generation_phase_mode",
                "generation_phase_support_fraction",
                "generation_phase_polarity",
            ):
                values.setdefault(name, getattr(defaults, name))
            for name in (
                "generation_outline_row_window_ratio",
                "generation_outline_gap_min_ratio",
                "generation_outline_gap_max_ratio",
            ):
                if name not in values:
                    values[name] = float(getattr(defaults, name))
        if set(values) != expected:
            missing = sorted(expected - set(values))
            extra = sorted(set(values) - expected)
            details = []
            if missing:
                details.append("缺少 " + ", ".join(missing))
            if extra:
                details.append("多出 " + ", ".join(extra))
            raise ValueError(f"{section} 字段与当前算法不一致（{'；'.join(details)}）")

        checked: dict[str, Any] = {}
        for name in expected:
            value = values[name]
            default = getattr(defaults, name)
            if isinstance(default, bool):
                valid = isinstance(value, bool)
            elif isinstance(default, int):
                valid = isinstance(value, int) and not isinstance(value, bool)
            elif isinstance(default, float):
                valid = isinstance(value, (int, float)) and not isinstance(value, bool)
                valid = valid and math.isfinite(float(value))
                if valid:
                    value = float(value)
            elif isinstance(default, str):
                valid = isinstance(value, str)
            else:
                valid = type(value) is type(default)
            if not valid:
                raise ValueError(f"{section}.{name} 的类型或数值无效")
            checked[name] = value
        if section == "detector" and not 0 < checked["generation_min_raw_outline_contrast"] <= 255:
            raise ValueError("原图轮廓对比下限必须在 (0, 255] 内")
        if section == "detector" and checked["generation_phase_polarity"] not in {"normal", "inverted"}:
            raise ValueError("相区顺序必须是 normal 或 inverted")
        return checked
