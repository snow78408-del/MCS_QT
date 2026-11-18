from __future__ import annotations

from dataclasses import asdict
import json
from types import SimpleNamespace

import pytest

from backend.orchestrator import chip_survey_live as live
from backend.orchestrator.models import SystemConfig
from backend.orchestrator.service import OrchestratorService
from backend.orchestrator.state import SystemState
from backend.pid_control import PlantCalibrationObservation
from backend.pid_control.model_library import ModelLibrary
from test_chip_survey import config
from test_model_library import CONTEXT


@pytest.fixture
def rig(monkeypatch, tmp_path):
    clock = SimpleNamespace(now=100.)
    calls = []
    flags = SimpleNamespace(start_ok=True, stop_ok=True, stale=False, quality=True,
                            fail_after=None, action=None, scale_source="calibration_file")
    def start(_):
        calls.append("pump-start")
        clock.now += .1
        return SimpleNamespace(ok=flags.start_ok)
    def stop():
        calls.append("pump-stop")
        return SimpleNamespace(ok=flags.stop_ok, reason="mock stop failed", error="")
    pump = SimpleNamespace(start_infusion_and_verify=start, stop_system_and_verify=stop,
                           read_rse=lambda: SimpleNamespace(ok=True, parsed_reply="mock-running"),
                           are_required_channels_running=lambda *_, **__: (True, "mock-running"))
    vision = SimpleNamespace(start=lambda: calls.append("camera-start"), stop=lambda: calls.append("camera-stop"),
                             set_run_context=lambda *_: None)
    service = OrchestratorService(vision_service=SimpleNamespace(), vision_adapter=vision,
                                  pump_service=pump, model_library_path=tmp_path/"library.sqlite3")
    service.create_private_chip(asdict(CONTEXT))
    cfg = config(max_nodes=2)
    service._cfg = SystemConfig(target_diameter=70., pixel_to_micron=1.5, video_source_type="camera",
                                video_source="mock-camera", initial_q1=60., initial_q2=20., control_interval_ms=1000)
    service._state = SystemState.INITIALIZED
    service._pump_control_enabled = True
    service._pump_state.connected = service._pump_state.comm_established = True
    service._pump_state.q1_actual, service._pump_state.q2_actual = cfg.qc, cfg.qd
    service.run_preflight_check = lambda: dict(ok=True, issues=[])
    service._sync_pump_flow_readback = lambda _: True
    service.get_video_frame_snapshot = lambda: None
    counter = [0]
    def recognition():
        counter[0] += 1
        token = service._run_token
        return SimpleNamespace(session_id=token.session_id, run_generation=token.generation,
            capture_monotonic=clock.now-(10. if flags.stale else 0.), frame_id=counter[0],
            pixel_to_micron=1.5, scale_source=flags.scale_source, channel_region_status="accepted",
            generation_channel_width_um=50., generation_channel_height_um=50.,
            measurement_quality_valid=flags.quality, measurement_quality_reason="mock quality",
            calibration_id="mock-scale", filtering_rule="mock-rule", frame_png_base64=None)
    service._read_recognition = recognition
    def observations(rec):
        return (PlantCalibrationObservation(frame_id=rec.frame_id, capture_monotonic=rec.capture_monotonic,
            observed_monotonic=clock.now, diameter_um=70., droplet_count=1, droplet_id=rec.frame_id,
            pixel_to_micron=1.5, scale_source=rec.scale_source, sample_start_monotonic=clock.now-.001),)
    service._plant_calibration_observations = observations
    def apply(qc, qd, generation, token):
        service._require_calibration_lifecycle(generation, token)
        calls.append(("pump-update", qc, qd))
        sent = clock.now
        clock.now += .1
        return qc, qd, sent, clock.now
    service._apply_calibration_flow = apply
    def wait(io, seconds):
        clock.now += seconds
        if flags.fail_after and clock.now >= flags.fail_after:
            if flags.action == "pause": service.pause()
            elif flags.action == "stop": service.stop()
            else: raise RuntimeError("mock camera disconnect")
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: clock.now, time_ns=lambda: int(clock.now*1e9)))
    monkeypatch.setattr(live, "ensure_user_subdir", lambda _: tmp_path)
    monkeypatch.setattr(live.LiveSurveyIO, "wait", wait)
    # Missing startup frames must time out under the same virtual clock.
    original_event_wait = service._stop_event.wait
    def event_wait(seconds):
        clock.now += seconds
        return original_event_wait(0.)
    monkeypatch.setattr(service._stop_event, "wait", event_wait)
    yield SimpleNamespace(service=service, cfg=cfg, clock=clock, calls=calls, flags=flags, root=tmp_path)
    service._safety.shutdown()
    service.close_background_services()


def execute(rig, cfg=None, resume=""):
    cfg = cfg or rig.cfg
    prepared = rig.service.preview_private_chip_survey(asdict(cfg), resume)
    return rig.service.run_private_chip_survey(asdict(cfg), resume, prepared["plan"]["campaign_id"])


def test_live_orchestrator_collects_archives_and_stops_without_enabling_mpc(rig):
    result = execute(rig)
    assert result["status"] == "partial" and result["pump_stop_verified"]
    assert len(result["checkpoint"]["records"]) == 2
    assert rig.calls[0] == "camera-start"
    assert rig.calls.count("pump-start") == 1
    assert len([c for c in rig.calls if isinstance(c, tuple)]) == 1  # initial C0 needs no redundant restart
    assert rig.calls[-1] == "camera-stop" and "pump-stop" in rig.calls
    assert not result["training_eligible"] and not result["control_authorized"]
    assert rig.service._state == SystemState.STOPPED
    assert not rig.service._start_in_progress and not rig.service._plant_calibration_in_progress
    archives = ModelLibrary(rig.root/"library.sqlite3").archives(CONTEXT.key)
    assert archives[-1]["kind"] == "private_chip_survey"
    saved = json.loads(__import__("pathlib").Path(result["result_path"]).read_text(encoding="utf-8"))
    history = live.load_survey_history(result["result_path"], rig.service._private_chip_workflow.prepare_survey(asdict(rig.cfg))["plan"])
    assert history["records"] == saved["checkpoint"]["records"]


@pytest.mark.parametrize("action", ["disconnect", "stop", "pause"])
def test_mid_node_disconnect_stop_and_pause_preserve_sources_and_prevent_next_write(rig, action):
    rig.flags.fail_after, rig.flags.action = 120., action
    result = execute(rig)
    assert result["status"] == "failed" and result["pump_stop_verified"]
    assert not result["checkpoint"]["records"]
    assert not any(isinstance(c, tuple) for c in rig.calls)
    assert rig.calls[-1] == "camera-stop" and "pump-stop" in rig.calls
    assert result["sources"]
    assert not rig.service._start_in_progress


def test_initial_camera_stale_never_starts_pump(rig):
    rig.flags.stale = True
    result = execute(rig)
    assert result["status"] == "failed" and "5秒" in result["reason"]
    assert "pump-start" not in rig.calls and "camera-stop" in rig.calls


def test_invalid_measurement_stops_and_reports_reason_without_next_flow(rig):
    rig.flags.quality = False
    result = execute(rig)
    assert result["status"] == "measurement_review_required"
    assert result["reason"] == result["checkpoint"]["records"][-1]["endpoint"]["reason"]
    assert result["reason"] and result["pump_stop_verified"]
    assert "复核后重测" in rig.service._message
    assert result["reason"] in rig.service._message
    assert not any(isinstance(call, tuple) for call in rig.calls)
    assert "pump-stop" in rig.calls


def test_unverified_geometry_never_starts_pump(rig):
    rig.flags.scale_source = "configured_unverified"
    result = execute(rig)
    assert result["status"] == "failed"
    assert "pump-start" not in rig.calls


def test_failed_initial_start_is_stopped_and_archived(rig):
    rig.flags.start_ok = False
    result = execute(rig)
    assert result["status"] == "failed" and result["pump_stop_verified"]
    assert rig.calls[-1] == "camera-stop" and "pump-stop" in rig.calls


def test_unverified_final_stop_cannot_be_resumed(rig):
    rig.flags.stop_ok = False
    result = execute(rig)
    assert result["status"] == "failed" and not result["pump_stop_verified"]
    assert rig.service._state == SystemState.ERROR
    with pytest.raises(ValueError, match="停泵"):
        live.load_survey_history(result["result_path"], rig.service._private_chip_workflow.prepare_survey(asdict(rig.cfg))["plan"])


def test_source_tamper_blocks_resume_before_hardware(rig):
    from pathlib import Path
    result = execute(rig)
    Path(result["sources"][0]["path"]).write_text("changed", encoding="utf-8")
    rig.service._state = SystemState.INITIALIZED
    calls = list(rig.calls)
    with pytest.raises(ValueError, match="变化"):
        rig.service.preview_private_chip_survey(asdict(rig.cfg), result["result_path"])
    assert rig.calls == calls


def test_changed_initial_flow_rejected_before_camera_or_pump_start(rig):
    rig.service._pump_state.q1_actual = 90.
    with pytest.raises(ValueError, match="真实参考点"):
        execute(rig)
    assert not rig.calls


def test_safety_session_failure_releases_calibrating_state(rig, monkeypatch):
    def fail_session(): raise RuntimeError("mock safety latch")
    monkeypatch.setattr(rig.service._safety, "begin_session", fail_session)
    result = execute(rig)
    assert result["status"] == "failed" and not rig.calls
    assert rig.service._state == SystemState.ERROR
    assert not rig.service._start_in_progress


def test_disk_failure_stops_devices_and_releases_authority(rig, monkeypatch):
    original = live.LiveSurveyIO.save
    def save(io, event):
        if event["event"] == "sample":
            raise OSError("mock disk full")
        original(io, event)
    monkeypatch.setattr(live.LiveSurveyIO, "save", save)
    result = execute(rig)
    assert result["status"] == "failed" and result["pump_stop_verified"]
    assert "mock disk full" in result["reason"]
    assert rig.calls[-1] == "camera-stop" and "pump-stop" in rig.calls
    assert not rig.service._start_in_progress


def test_stop_arriving_during_initial_start_prevents_any_next_command(rig, monkeypatch):
    original = rig.service.pump_service.start_infusion_and_verify
    def start(channels):
        result = original(channels)
        rig.service.stop()
        return result
    monkeypatch.setattr(rig.service.pump_service, "start_infusion_and_verify", start)
    result = execute(rig)
    assert result["status"] == "failed" and result["pump_stop_verified"]
    assert not any(isinstance(c, tuple) for c in rig.calls)
    assert rig.calls[-1] == "camera-stop"
