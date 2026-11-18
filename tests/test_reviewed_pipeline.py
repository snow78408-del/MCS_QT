from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.orchestrator.service import OrchestratorService
from backend.orchestrator.vision_adapter import PipelineVisionService
from backend.vision.config import default_config
from backend.vision.pipeline import VisionPipeline
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from backend.vision.review_coordinates import bounded_channel_view
from test_model_library import CONTEXT

WALLS = [dict(x1=0.02, y1=0.3, x2=0.98, y2=0.3), dict(x1=0.02, y1=0.7, x2=0.98, y2=0.7)]


def configured():
    cfg = default_config()
    cfg.roi.enabled = True
    cfg.roi.wall_lines = WALLS
    cfg.metrics.flow_direction = "negative"
    cfg.detector.measurement_mode = "generation_plug"
    pipe = VisionPipeline(cfg)
    calls = []

    def predict(gray, **kwargs):
        calls.append((gray.copy(), kwargs))
        return dict(
            intervals=[[20.0, 80.0], [120.0, 190.0]],
            models_executed=["endpoint", "cnn", "dino"],
            model_calls=dict(endpoint=1, cnn=1, dino_crops=2),
            physical_measurement_accepted=False,
        )

    model = SimpleNamespace(metadata=dict(flow_direction="right_to_left"), predict=predict)
    pipe.configure_reviewed_recognition(
        model, walls=WALLS, source_shape=(80, 220), ignored_ranges=[[95, 105]], sources={"frozen": "a" * 64}
    )
    return pipe, calls, model


def test_reviewed_endpoints_reach_real_detection_tracker_and_geometry_trace_without_size_shrink(monkeypatch):
    pipe, calls, _ = configured()
    monkeypatch.setattr(pipe.detector, "detect", lambda *_a, **_k: pytest.fail("legacy detector called"))
    frame = np.tile(np.arange(220, dtype=np.uint8), (80, 1))
    before = frame.copy()
    result = pipe.process_frame(frame, timestamp=1.0)
    view, _, _ = bounded_channel_view(frame, WALLS)
    np.testing.assert_array_equal(calls[0][0], view)
    assert result.detections.plug_lengths_px == [60.0, 70.0]
    span = view.shape[0] - 1
    assert result.detections.equivalent_diameters_px[0] == pytest.approx(
        equivalent_sphere_diameter_px(60.0, span, span)
    )
    assert len(result.detections.centers) == 2 and result.tracking.new_track_ids
    trace = result.detection_geometry["detector_reported"]["recognition_review"]
    assert trace["model_calls"]["dino_crops"] == 2 and trace["source_sha256"] == {"frozen": "a" * 64}
    np.testing.assert_array_equal(frame, before)


@pytest.mark.parametrize("change", ["shape", "walls", "flow", "invalidated"])
def test_changed_recognition_binding_rejects_frame_without_falling_back(change):
    pipe, calls, _ = configured()
    frame = np.zeros((80, 220), np.uint8)
    if change == "shape":
        frame = np.zeros((81, 220), np.uint8)
    if change == "walls":
        pipe.config.roi.wall_lines = [dict(w, y1=w["y1"] + 0.1, y2=w["y2"] + 0.1) for w in WALLS]
    if change == "flow":
        pipe.config.metrics.flow_direction = "positive"
    if change == "invalidated":
        pipe.invalidate_reviewed_recognition("new chip")
    result = pipe.process_frame(frame, timestamp=1.0)
    assert result.channel_region.status == "rejected" and not result.detections.centers and not calls
    assert not result.metrics.control.valid_for_control


def test_camera_parameter_change_invalidates_existing_reviewed_model():
    service = PipelineVisionService()
    pipe, _, _ = configured()
    service._pipeline = pipe
    service.set_camera_parameters(dict(exposure=100.0))
    assert pipe._reviewed_recognition["invalidated"]


@pytest.mark.parametrize('source', [None, 'reviewed_yolo_axial'])
def test_reviewed_model_declares_actual_interval_source_in_normal_pipeline(source):
    pipe, _, model = configured()
    original = model.predict

    def predict(gray, **kwargs):
        result = original(gray, **kwargs)
        if source:
            result.update(interval_source=source, models_executed=['yolo26n'], model_calls=dict(yolo=1))
        return result

    model.predict = predict
    result = pipe.process_frame(np.zeros((80, 220), np.uint8), timestamp=1.)
    trace = result.detection_geometry['detector_reported']
    assert trace['interval_source'] == (source or 'reviewed_cnn_endpoint_dino')
    assert trace['recognition_review']['models_executed'] == (['yolo26n'] if source else ['endpoint', 'cnn', 'dino'])


@pytest.mark.parametrize("flow_direction", [None, "right_to_left", "left_to_right"])
def test_profile_load_checks_source_bytes_and_installs_via_stopped_public_orchestrator(
    tmp_path, monkeypatch, flow_direction
):
    from backend.vision import model_bundle

    _, _, model = configured()
    model.metadata["flow_direction"] = flow_direction or "right_to_left"
    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}")
    reference = tmp_path / "reference.png"
    cv2.imwrite(str(reference), np.zeros((80, 220), np.uint8))
    sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [bundle, reference]}
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            dict(
                schema="private-chip-recognition-profile-v1",
                chip_id=CONTEXT.chip_id,
                model_bundle=str(bundle),
                reference_image=str(reference),
                walls=WALLS,
                camera_parameters={},
                camera_source="0",
                camera_backend="",
                source_sha256=sources,
                flow_direction=flow_direction,
            )
        )
    )
    monkeypatch.setattr(model_bundle, "load_reviewed_bundle", lambda p: (model, {}))
    vision = PipelineVisionService()
    service = OrchestratorService(
        vision_service=vision, pump_service=SimpleNamespace(), model_library_path=tmp_path / "library.sqlite3"
    )
    service.create_private_chip(asdict(CONTEXT))
    result = service.apply_private_recognition_profile(str(profile))
    assert result["hardware_started"] is False and vision._pipeline._reviewed_recognition
    assert vision._pipeline.config.metrics.flow_direction == (
        "positive" if flow_direction == "left_to_right" else "negative"
    )
    measured = vision._pipeline.process_frame(np.zeros((80, 220), np.uint8), timestamp=1.0)
    assert measured.channel_region.status != "rejected"
    assert measured.detection_geometry["detector_reported"]["recognition_review"]["model_calls"]["dino_crops"] == 2
    assert measured.detections.plug_lengths_px == [60.0, 70.0]
    reference.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        service.apply_private_recognition_profile(str(profile))
    assert not service._start_in_progress


@pytest.mark.parametrize("direction", ["left_to_right", "unknown"])
def test_profile_rejects_flow_direction_mismatch_before_install(tmp_path, monkeypatch, direction):
    from backend.vision import model_bundle

    _, _, model = configured()
    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}")
    reference = tmp_path / "reference.png"
    cv2.imwrite(str(reference), np.zeros((80, 220), np.uint8))
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            dict(
                schema="private-chip-recognition-profile-v1",
                chip_id=CONTEXT.chip_id,
                model_bundle=str(bundle),
                reference_image=str(reference),
                walls=WALLS,
                camera_parameters={},
                camera_source="0",
                camera_backend="",
                flow_direction=direction,
                source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (bundle, reference)},
            )
        )
    )
    monkeypatch.setattr(model_bundle, "load_reviewed_bundle", lambda _: (model, {}))
    vision = PipelineVisionService()
    original_pipeline = vision._pipeline
    with pytest.raises(ValueError, match="flow directions differ"):
        vision.prepare_reviewed_recognition(str(profile))
    assert vision._pipeline is original_pipeline
    assert vision._pipeline._reviewed_recognition is None
    assert vision._pipeline.config.metrics.flow_direction == "negative"


def test_failed_profile_install_restores_previous_flow_direction(monkeypatch):
    pipe, _, model = configured()
    vision = PipelineVisionService()
    vision._pipeline = pipe
    model.metadata["flow_direction"] = "left_to_right"

    def fail(*args, **kwargs):
        raise ValueError("invalid geometry")

    monkeypatch.setattr(pipe, "configure_reviewed_recognition", fail)
    with pytest.raises(ValueError, match="invalid geometry"):
        vision.install_reviewed_recognition(dict(model=model, binding={}, profile=dict(flow_direction="left_to_right")))
    assert pipe.config.metrics.flow_direction == "negative"


def test_same_chip_with_changed_measurement_context_invalidates_previous_recognition(tmp_path):
    events = []
    vision = SimpleNamespace(invalidate_reviewed_recognition=lambda reason: events.append(reason))
    service = OrchestratorService(
        vision_service=vision, pump_service=SimpleNamespace(), model_library_path=tmp_path / "library.sqlite3"
    )
    service.create_private_chip(asdict(CONTEXT))
    events.clear()
    changed = replace(CONTEXT, geometry=(1.6, 50.0, 50.0))
    service.create_private_chip(asdict(changed))
    assert events and service._private_chip_workflow.snapshot()["context_key"] == changed.key


def test_pipeline_uses_source_metric_size_without_changing_detected_interval():
    from backend.vision.review_coordinates import source_channel_length_ratios

    pipe, calls, model = configured()
    model.measurement_coordinates = "source_channel_metric"
    frame = np.tile(np.arange(220, dtype=np.uint8), (80, 1))
    result = pipe.process_frame(frame, timestamp=1.0)
    view, transform, _ = bounded_channel_view(frame, WALLS)
    ratios = source_channel_length_ratios([[20.0, 80.0], [120.0, 190.0]], transform, view.shape)
    span = view.shape[0] - 1
    expected = [equivalent_sphere_diameter_px(ratio, 1.0, 1.0) * span for ratio in ratios]
    assert result.detections.equivalent_diameters_px == pytest.approx(expected)
    assert result.detections.plug_lengths_px == [60.0, 70.0]
    review=result.detection_geometry['detector_reported']['recognition_review']
    converted=review['source_channel_measurements']
    assert [row['axial_length_um'] for row in converted]==pytest.approx([ratio*50. for ratio in ratios])
    assert all(row['axial_length_bounds_um'] is None for row in converted)
    assert review['measurement_scale_source']=='configured channel width with source-image inner walls'
    assert calls
