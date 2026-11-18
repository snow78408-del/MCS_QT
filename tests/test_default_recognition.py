from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import pytest

from backend.vision.config import default_config
from backend.vision.pipeline import VisionPipeline
from backend.orchestrator.vision_adapter import PipelineVisionService

WALLS = [dict(x1=0.02, x2=0.98, y1=y, y2=y) for y in (0.25, 0.75)]


class Model:
    measurement_coordinates = "source_channel_metric"

    def __init__(self, direction):
        self.metadata = dict(flow_direction=direction)

    def new_session(self):
        return self

    def predict(self, image, **kwargs):
        return dict(
            intervals=[[5.0, 45.0], [50.0, 90.0], [95.0, 135.0], [140.0, 205.0]],
            model_calls=dict(yolo=1, cnn=1, dino_candidates=4),
            models_executed=["yolo", "cnn", "dino"],
        )


def test_desktop_selects_reviewed_default_without_loading_in_constructor(monkeypatch):
    from backend.vision import default_recognition

    calls = []
    monkeypatch.setattr(default_recognition, "load_default_recognition", lambda **kw: calls.append(kw))
    service = PipelineVisionService()
    assert service._recognition_backend == "yolo_reviewed"
    assert service._ensure_pipeline()._default_recognition_loader is not None
    assert not calls


def test_default_model_reaches_pipeline_and_flags_single_outlier_without_removing_detection(monkeypatch):
    config = default_config()
    config.detector.measurement_mode = "generation_plug"
    config.metrics.flow_direction = "negative"
    config.roi.enabled = True
    config.roi.wall_lines = WALLS
    pipeline = VisionPipeline(config)
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return Model(kwargs["flow_direction"]), {"weights": "a" * 64}

    pipeline.enable_default_recognition(factory)
    monkeypatch.setattr(pipeline.detector, "detect", lambda *_a, **_kw: pytest.fail("legacy path used"))
    result = pipeline.process_frame(np.zeros((80, 220), np.uint8), timestamp=1.0)
    assert len(calls) == 1
    assert len(result.detections.centers) == 4
    assert result.detections.diameter_valid == [True, True, True, False]
    trace = result.detection_geometry["detector_reported"]
    assert trace["recognition_review"]["model_calls"]["yolo"] == 1
    assert trace["within_frame_size_consensus"]["excluded_indices"] == [3]
    assert len(trace["recognition_review"]["source_channel_measurements"]) == 4
    pipeline.invalidate_reviewed_recognition("new camera exposure")
    pipeline.process_frame(np.zeros((80, 220), np.uint8), timestamp=2.0)
    assert len(calls) == 2
    shifted = [dict(w, y1=w["y1"] + 0.05, y2=w["y2"] + 0.05) for w in WALLS]
    pipeline.config.roi.wall_lines = shifted
    rebound = pipeline.process_frame(np.zeros((80, 220), np.uint8), timestamp=3.0)
    assert len(calls) == 3
    assert rebound.frame_index == 2  # explicit reset before t=2, no mid-frame reset at t=3


def test_missing_default_weights_fail_without_legacy_measurements(monkeypatch, tmp_path):
    monkeypatch.setenv("MCS_DATA_DIR", str(tmp_path))
    from backend.vision.default_recognition import load_default_recognition

    with pytest.raises(FileNotFoundError, match="默认YOLO"):
        load_default_recognition(flow_direction="right_to_left")


def test_default_waits_for_inner_walls_and_does_not_load_weights():
    config = default_config()
    config.detector.measurement_mode = "generation_plug"
    pipeline = VisionPipeline(config)
    pipeline.enable_default_recognition(lambda **_kw: pytest.fail("loaded without geometry"))
    result = pipeline.process_frame(np.zeros((80, 220), np.uint8), timestamp=1.0)
    assert not result.detections.centers
    assert result.channel_region.status in {"collecting", "rejected"}
    assert not result.metrics.control.valid_for_control


def test_default_clips_only_the_exclusive_image_border_in_current_wall_domain():
    walls = [dict(x1=0.0, x2=1.0, y1=y, y2=y + 0.02) for y in (0.25, 0.75)]
    bounded = VisionPipeline._default_wall_domain(walls, (80, 220))
    assert all(w["x2"] == 219 / 220 for w in bounded)
    assert bounded[0]["y2"] == pytest.approx(0.25 + 0.02 * 219 / 220)
    assert walls[0]["x2"] == 1.0


def test_desktop_generation_size_column_reuses_reviewed_frame_and_consensus(monkeypatch):
    from test_generation_measurement_wiring import _build_service, _channel_frame

    service = _build_service(monkeypatch, chip_depth_um=50.0)
    service._recognition_backend = "yolo_reviewed"
    pipeline = service._ensure_pipeline()
    calls = []

    class CountedModel(Model):
        def predict(self, image, **kwargs):
            calls.append(image.shape)
            return super().predict(image, **kwargs)

    pipeline.enable_default_recognition(lambda **kwargs: (CountedModel(kwargs["flow_direction"]), {}))
    monkeypatch.setattr(pipeline.detector, "detect", lambda *_a, **_kw: pytest.fail("traditional size detector called"))
    frame = _channel_frame()
    snapshot = service._snapshot_from_frame(frame, frame_id=11, timestamp=111.0)
    assert len(calls) == 1
    measurement = snapshot.generation_measurement
    assert measurement["valid"]
    assert measurement["complete_plug_flags"] == [True, True, True, False]
    assert measurement["complete_plug_count"] == 3
    assert len(snapshot.frame_diameters) == 3
    assert len(snapshot.raw_frame_diameters) == 4
    assert snapshot.valid_size_sample_count == 3
    assert snapshot.filtering_rule == "reviewed_same_frame_size_consensus"
    assert snapshot.raw_frame_diameter_cv > snapshot.frame_diameter_cv
    assert measurement["detection_trace"]["reviewed_recognition"]["model_calls"]["yolo"] == 1
    # The direct capture/measurement entry must use the same model too.
    direct = service.measure_generation_zone(frame, frame_id=12, hardware_frame_id=12, capture_monotonic=112.0)
    assert direct["valid"] and len(calls) == 2
    assert direct["complete_plug_flags"] == [True, True, True, False]


@pytest.mark.parametrize("changed", ["image", "hardware_frame", "timestamp", "walls"])
def test_reviewed_measurement_rejects_a_different_source_frame_or_geometry(monkeypatch, changed):
    from test_generation_measurement_wiring import _build_service, _channel_frame

    service = _build_service(monkeypatch, chip_depth_um=50.0)
    pipeline = service._ensure_pipeline()
    pipeline.enable_default_recognition(lambda **kwargs: (Model(kwargs["flow_direction"]), {}))
    frame = _channel_frame()
    result = pipeline.process_frame(frame, timestamp=111.0)
    payload = service._reviewed_measurement_payload(result, 11, 11)
    if changed == "image":
        frame = frame.copy()
        frame[0, 0] += 1
    elif changed == "hardware_frame":
        payload["hardware_frame_id"] = 12
    elif changed == "timestamp":
        payload["capture_monotonic"] = 110.0
    else:
        payload["walls"] = [dict(w, y1=w["y1"] + 0.02, y2=w["y2"] + 0.02) for w in payload["walls"]]
    measurement = service.measure_generation_zone(
        frame, frame_id=11, hardware_frame_id=11, capture_monotonic=111.0, reviewed_measurement=payload
    )
    assert not measurement["valid"]
    assert measurement["reason"] == (
        "reviewed_source_geometry_mismatch" if changed == "walls" else "reviewed_source_frame_mismatch"
    )


def test_reviewed_size_measurement_keeps_declared_depth_requirement(monkeypatch):
    from test_generation_measurement_wiring import _build_service, _channel_frame

    service = _build_service(monkeypatch)
    service._recognition_backend = "yolo_reviewed"
    pipeline = service._ensure_pipeline()
    pipeline.enable_default_recognition(lambda **kwargs: (Model(kwargs["flow_direction"]), {}))
    measurement = service.measure_generation_zone(
        _channel_frame(), frame_id=11, hardware_frame_id=11, capture_monotonic=111.0
    )
    assert not measurement["valid"] and measurement["reason"] == "duct_depth_unknown"
    assert measurement["plug_lengths_um"]
    assert not measurement["equivalent_diameters_um"]


def test_reviewed_size_column_preserves_volume_correction(monkeypatch):
    from test_generation_measurement_wiring import _build_service, _channel_frame
    service = _build_service(monkeypatch, chip_depth_um=50.)
    service._recognition_backend = 'yolo_reviewed'
    pipeline = service._ensure_pipeline()
    pipeline.enable_default_recognition(lambda **kwargs: (Model(kwargs['flow_direction']), {}))
    pipeline.config.detector.generation_volume_correction = 1.3
    frame = _channel_frame()
    measurement = service.measure_generation_zone(frame, frame_id=11, hardware_frame_id=11, capture_monotonic=111.)
    assert measurement['valid']
    assert measurement['detection_trace']['reviewed_recognition']['volume_correction'] == 1.3
    from backend.vision.plug_geometry import equivalent_sphere_diameter_px
    expected = equivalent_sphere_diameter_px(measurement['plug_lengths_um'][0], 50., 50., correction=1.3)
    assert measurement['equivalent_diameters_um'][0] == pytest.approx(expected)
