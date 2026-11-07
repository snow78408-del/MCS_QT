from __future__ import annotations

import json

import pytest

from backend.vision.config import ChannelRegionConfig, DetectorConfig
from frontend.vision_tuning_store import (
    TuningLoadStatus,
    VISION_TUNING_SCHEMA_VERSION,
    VisionTuningSettingsStore,
)


def test_pre_phase_profile_preserves_saved_values_and_file(tmp_path):
    path = tmp_path / "legacy.json"
    store = VisionTuningSettingsStore(path)
    store.save(DetectorConfig(sensitivity=0.72, min_radius=20.), ChannelRegionConfig(canny_low=40))
    payload = json.loads(path.read_text(encoding="utf-8"))
    new_keys = ("generation_phase_mode", "generation_phase_support_fraction", "generation_phase_intensity_scale")
    for key in new_keys:
        del payload["detector"][key]
    path.write_text(json.dumps(payload), encoding="utf-8")
    before = path.read_bytes()
    result = store.load_or_create()
    assert result.status is TuningLoadStatus.LOADED
    assert result.detector.sensitivity == 0.72
    assert result.detector.min_radius == 20.
    assert result.channel_region.canny_low == 40
    for key in new_keys:
        assert getattr(result.detector, key) == getattr(DetectorConfig(), key)
    assert path.read_bytes() == before


@pytest.mark.parametrize("change", ["unknown", "bad_type"])
def test_phase_migration_retains_strict_validation(tmp_path, change):
    store = VisionTuningSettingsStore(tmp_path / "parameters.json")
    store.load_or_create()
    payload = json.loads(store.path.read_text(encoding="utf-8"))
    if change == "unknown":
        payload["detector"]["unrecognized_phase_setting"] = 1
    else:
        payload["detector"]["generation_phase_intensity_scale"] = "4"
    store.path.write_text(json.dumps(payload), encoding="utf-8")
    assert store.load_or_create().status is TuningLoadStatus.INVALID


def test_first_load_creates_user_parameter_file_with_defaults(tmp_path) -> None:
    path = tmp_path / "config" / "vision_tuning_parameters.json"
    store = VisionTuningSettingsStore(path)

    result = store.load_or_create()

    assert result.status is TuningLoadStatus.CREATED
    assert result.detector == DetectorConfig(measurement_mode="generation_plug")
    assert result.channel_region == ChannelRegionConfig()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == VISION_TUNING_SCHEMA_VERSION
    assert payload["detector"]["sensitivity"] == DetectorConfig().sensitivity


def test_save_replaces_previous_algorithm_parameters(tmp_path) -> None:
    path = tmp_path / "vision_tuning_parameters.json"
    store = VisionTuningSettingsStore(path)
    store.load_or_create()

    detector = DetectorConfig(sensitivity=0.72, min_radius=20.0)
    channel = ChannelRegionConfig(canny_low=40)
    store.save(detector, channel)

    result = store.load_or_create()
    assert result.status is TuningLoadStatus.LOADED
    assert result.detector.sensitivity == 0.72
    assert result.detector.min_radius == 20.0
    assert result.channel_region.canny_low == 40
    assert not path.with_suffix(".json.tmp").exists()


def test_wrong_schema_or_fields_are_reported_without_overwriting_old_file(tmp_path) -> None:
    path = tmp_path / "vision_tuning_parameters.json"
    old_payload = {"schema_version": 0, "detector": {}, "channel_region": {}}
    path.write_text(json.dumps(old_payload), encoding="utf-8")
    store = VisionTuningSettingsStore(path)

    result = store.load_or_create()

    assert result.status is TuningLoadStatus.INVALID
    assert json.loads(path.read_text(encoding="utf-8")) == old_payload

    valid_payload = {
        "schema_version": VISION_TUNING_SCHEMA_VERSION,
        "detector": vars(DetectorConfig()),
        "channel_region": vars(ChannelRegionConfig()),
    }
    del valid_payload["detector"]["sensitivity"]
    path.write_text(json.dumps(valid_payload), encoding="utf-8")
    assert store.load_or_create().status is TuningLoadStatus.INVALID


def test_delete_old_parameters_and_recreate_defaults(tmp_path) -> None:
    path = tmp_path / "vision_tuning_parameters.json"
    path.write_text("old-format", encoding="utf-8")
    store = VisionTuningSettingsStore(path)

    detector, channel = store.delete_and_create_defaults()

    assert detector == DetectorConfig(measurement_mode="generation_plug")
    assert channel == ChannelRegionConfig()
    assert store.load_or_create().status is TuningLoadStatus.LOADED


def test_schema_v1_profile_without_capsule_outline_field_is_migrated_in_memory(tmp_path) -> None:
    path = tmp_path / "vision_tuning_parameters.json"
    detector = vars(DetectorConfig()).copy()
    detector.pop("generation_min_capsule_outline_ratio")
    detector.pop("generation_min_raw_outline_contrast")
    detector.pop("generation_outline_row_window_ratio")
    detector.pop("generation_outline_gap_min_ratio")
    detector.pop("generation_outline_gap_max_ratio")
    payload = {
        "schema_version": VISION_TUNING_SCHEMA_VERSION,
        "detector": detector,
        "channel_region": vars(ChannelRegionConfig()),
    }
    path.write_text(json.dumps(payload), encoding="utf-8")

    result = VisionTuningSettingsStore(path).load_or_create()

    assert result.status is TuningLoadStatus.LOADED
    assert (
        result.detector.generation_min_capsule_outline_ratio
        == DetectorConfig().generation_min_capsule_outline_ratio
    )
    assert result.detector.generation_min_raw_outline_contrast == 12.0
    assert (
        result.detector.generation_outline_row_window_ratio
        == DetectorConfig().generation_outline_row_window_ratio
    )
    assert (
        result.detector.generation_outline_gap_min_ratio
        == DetectorConfig().generation_outline_gap_min_ratio
    )
    assert (
        result.detector.generation_outline_gap_max_ratio
        == DetectorConfig().generation_outline_gap_max_ratio
    )
    assert json.loads(path.read_text(encoding="utf-8")) == payload


def test_phase_polarity_is_explicit_and_old_files_default_without_rewrite(tmp_path):
    store=VisionTuningSettingsStore(tmp_path/'old.json')
    store.save(DetectorConfig(),ChannelRegionConfig())
    payload=json.loads(store.path.read_text(encoding='utf-8'));del payload['detector']['generation_phase_polarity']
    store.path.write_text(json.dumps(payload),encoding='utf-8');before=store.path.read_bytes()
    loaded=store.load_or_create()
    assert loaded.detector.generation_phase_polarity=='normal'
    assert store.path.read_bytes()==before
    loaded.detector.generation_phase_polarity='inverted';store.save(loaded.detector,loaded.channel_region)
    assert store.load_or_create().detector.generation_phase_polarity=='inverted'
