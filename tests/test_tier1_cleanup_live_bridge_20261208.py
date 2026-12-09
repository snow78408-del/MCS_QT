from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from backend.campaign.chapter3_runtime import encoded_flow
from backend.campaign.decoupled_controller import TargetAuthority
from backend.campaign.live_gateway import tier1_frame_diameters
from backend.campaign.models import FlowPair, PumpTransactionRecord, WindowObservation
from backend.campaign.tier1_control import HistoricalPrior, PriorGuidedRestartMPCController, Tier1Settings
from backend.campaign.tier1_runtime import ReferenceSchedule, run_tier1_campaign
from backend.campaign.tier1_supervision import Tier1Metrology
from backend.orchestrator.models import PumpRuntimeState, SystemConfig
from backend.orchestrator.safety import SafetyState
from backend.orchestrator.service import (
    OrchestratorService,
    TIER1_EXTERNAL_HEARTBEAT_TIMEOUT_S,
    TIER1_EXTERNAL_PUMP_POLL_INTERVAL_S,
)
from backend.orchestrator.vision_adapter import PipelineVisionService
from backend.pid_control.restart_response import RestartResidualModel
from backend.vision.camera_profiles import HIKROBOT_CS_DEFAULT_PARAMETERS, HIKROBOT_TIER1_GENERATION_PARAMETERS
from backend.vision.recognition_preprocess import endpoint_reference_weight
from backend.vision.special_case_gate import generation_gate_evidence
from tools.analyze_chip2_pancake_metrology import OUTPUT as CHIP2, capture
from tools.capture_tier1_live_walls import qualify_and_write_live_walls
from tools.control_tier1_sim_plant import IndependentPlant, PlantShape
from tools.offline_sprint_io import DEFAULT_REGISTRY, grayscale, read
from tools.run_control_tier1_experiment import RawFrameArchiver, parse_reference_schedule
from tools.tier1_real_adapter_drill import run_drill


def test_micrometer_lock_allows_width_diagnostic_but_no_overwrite():
    adapter = PipelineVisionService(recognition_backend="legacy")
    adapter.configure_detection_scale(0., 1.8)
    adapter.set_calibration_metadata(dict(calibration_id="micrometer", pixel_to_micron=1.624667,
                                          uncertainty_um_per_px=.002859))
    adapter.set_recognition_roi(dict(enabled=True, channel_calibration_enabled=True, wall_lines=[
        dict(x1=.1,x2=.9,y1=.38,y2=.38),dict(x1=.1,x2=.9,y1=.44,y2=.44)]))
    adapter._try_channel_calibration(np.zeros((540,720),np.uint8))
    scale = adapter.generation_measurement_scale()
    assert scale["um_per_px"] == 1.624667
    assert scale["source"] == "calibration_file"
    assert scale["calibration_id"] == "micrometer"
    assert scale["uncertainty_um_per_px"] == .002859
    assert adapter._channel_calibration_status == "diagnostic_only"
    assert adapter._channel_width_px == 32.
    adapter._reset_channel_calibration()
    assert adapter.generation_measurement_scale()["um_per_px"] == 1.624667
    assert HIKROBOT_TIER1_GENERATION_PARAMETERS["exposure"] == 80.
    assert HIKROBOT_TIER1_GENERATION_PARAMETERS["frame_rate"] == 100.
    assert HIKROBOT_CS_DEFAULT_PARAMETERS["exposure"] == 3000.


@pytest.mark.parametrize("q1", [30.,60.])
def test_snapshot_deblur_uses_locked_source_scale_and_current_readback(q1):
    adapter = PipelineVisionService(recognition_backend="legacy")
    pending = Tier1Metrology(scale_um_per_px=1.624666518,volume_correction_factor=.84787,slip_ratio_kappa=.93245)
    flow = FlowPair(q1,20.)
    adapter.set_tier1_metrology(pending,flow_reader=lambda:flow)
    apparent = [71.*1.624667,75.*1.624667]
    payload = dict(valid=True,wall_status="centered",exposure_us=80.,plug_lengths_px=[71.,75.],
                   apparent_plug_lengths_um=apparent,complete_plug_flags=[True,False],
                   scale=dict(source="calibration_file",um_per_px=1.624667),
                   special_case_gate=dict(regime_label="complete_droplet",optical_fault=False,static_artifact=False))
    adapter._publish_deblurred_diameters(payload)
    assert payload["apparent_plug_lengths_um"]==apparent
    assert payload["diameter_metrology_mode"]=="deblurred_tier1_sphere"
    assert payload["deblurred_equivalent_diameters_um"]==pytest.approx([pending.diameter_um(apparent[0],flow)],abs=1e-9)
    assert tier1_frame_diameters(payload,pending,flow)==payload["deblurred_equivalent_diameters_um"]
    assert pending.matches_exposure(None) is False
    assert pending.matches_exposure(40.) is False
    assert pending.matches_exposure(80.) is True


@pytest.mark.parametrize("label", ["assistant optical", "manual approximate"])
def test_approximate_metadata_is_excluded_from_endpoint_regression(label):
    example = dict(annotation_source=label)
    assert endpoint_reference_weight(example) == 0.
    assert endpoint_reference_weight(example,.25) == .25
    assert endpoint_reference_weight(dict(annotation_source="operator exact")) == 1.


def test_occlusion_evidence_comes_from_raw_intensity():
    dark = np.full((31,270),128,np.uint8)
    checked = generation_gate_evidence(dark,source_sha256="a"*64)
    assert checked["optical_fault"] is True
    assert checked["regime_label"] == "occluded"
    assert checked["phase_sufficient"] is False


@pytest.mark.skipif(not (DEFAULT_REGISTRY.is_file() and (CHIP2/"generation_audit.json").is_file()
                         and capture("70_80","generation").is_dir()), reason="Local frozen camera evidence unavailable")
def test_real_vision_adapter_to_live_gateway_with_recorded_frames(tmp_path):
    run_drill(tmp_path)
    folder = tmp_path/"real_adapter_live_bridge_drill"
    normal, optical, jet = [read(folder/f"{name}.json") for name in ("normal","occlusion","jet")]
    assert all(row["gate"]["state"]=="accepted" and not row["window"]["metrology"]["gate_evidence_missing"]
               for row in normal["windows"])
    assert all(row["window"]["median_um"] is not None for row in normal["windows"])
    assert [row["gate"]["state"] for row in optical["windows"]].count("occlusion_hold")==2
    assert optical["windows"][-1]["gate"]["state"]=="accepted"
    assert not any("transaction" in row for row in optical["windows"])
    assert [row["gate"]["state"] for row in jet["windows"]]==[
        "filament_confirmation_hold","filament_safe_anchor_probe","filament_confirmation_hold","safe_stop_required"]
    assert all(row["window"]["valid_frames"]==0 for row in jet["windows"])
    assert jet["windows"][1]["anchor_verified"]
    assert all(case["stop"]["verified"] for case in (normal,optical,jet))


def test_tier1_registered_walls_bypass_strict_localizer_hijack():
    class _StubVision:
        def __init__(self):
            self.modes = []
            self.roi = None

        def set_mvs_sdk_path(self, _path): pass
        def set_selected_backend(self, _backend): pass
        def set_camera_parameters(self, _params): pass
        def set_recognition_roi(self, roi): self.roi = dict(roi)
        def set_localization_mode(self, *, strict, enabled, reason):
            self.modes.append((strict, enabled, reason))
        def set_calibration_metadata(self, _meta): pass
        def configure_detection_scale(self, _target, _scale): pass
        def configure_control_interval(self, _ms): pass
        def set_tier1_metrology(self, _metrology, *, flow_reader=None): pass
        def prepare_video(self, **_kwargs): pass

    walls = [dict(x1=.1, x2=.9, y1=.38, y2=.38), dict(x1=.1, x2=.9, y1=.44, y2=.44)]
    cfg = SystemConfig(
        target_diameter=61.0, pixel_to_micron=1.624667,
        initial_q1=50.0, initial_q2=20.0, control_interval_ms=10000,
        pump_port="COM3",
        video_source_type="industrial_camera", video_source="HIKROBOT:DIRECT:0",
        recognition_roi=dict(enabled=True, wall_lines=walls, generation_measurement_enabled=True),
    )

    vision_tier1 = _StubVision()
    orch_tier1 = OrchestratorService(vision_service=vision_tier1, vision_adapter=vision_tier1)
    orch_tier1.configure_tier1_metrology(Tier1Metrology(scale_um_per_px=1.624667))
    orch_tier1.configure(cfg)
    orch_tier1.prepare_video()
    assert vision_tier1.modes[-1] == (False, False, "prepare_video:tier1_registered_walls")

    vision_normal = _StubVision()
    orch_normal = OrchestratorService(vision_service=vision_normal, vision_adapter=vision_normal)
    orch_normal.configure(cfg)
    orch_normal.prepare_video()
    assert vision_normal.modes[-1][:2] == (True, True)


def test_tier1_external_serial_poll_throttled_and_lock_aware(monkeypatch):
    class _StubPump:
        def __init__(self):
            self.calls = 0
            self.running = True

        def are_required_channels_running(self, _channels):
            self.calls += 1
            return self.running, "" if self.running else "stopped"

    class _StubVision:
        def get_snapshot(self):
            return None

    pump = _StubPump()
    orch = OrchestratorService(vision_service=_StubVision(), pump_service=pump)
    token = orch._safety.begin_session()
    orch._run_token = token
    orch._safety.arm(token, heartbeat_timeout_s=TIER1_EXTERNAL_HEARTBEAT_TIMEOUT_S)
    orch._tier1_gateway_owned = True
    orch._pump_state = PumpRuntimeState(
        connected=True, comm_established=True, fully_ready=True, running=True,
        q1=50.0, q2=20.0, last_error="", q1_actual=50.0, q2_actual=20.0,
    )

    clock = [100.0]
    monkeypatch.setattr("backend.orchestrator.service.time.monotonic", lambda: clock[0])
    orch._tier1_pump_poll_at = 100.0

    # Within the 3 s throttle window, no serial poll should occur.
    clock[0] = 100.0 + TIER1_EXTERNAL_PUMP_POLL_INTERVAL_S - 0.5
    orch.get_snapshot()
    assert pump.calls == 0

    # When a pump flow transaction holds _control_step_lock, polling yields without blocking.
    clock[0] = 100.0 + TIER1_EXTERNAL_PUMP_POLL_INTERVAL_S + 0.2
    with orch._control_step_lock:
        orch.get_snapshot()
    assert pump.calls == 0

    # Once the lock is free, the poll fires and detects an unexpected stop immediately.
    pump.running = False
    snap = orch.get_snapshot()
    assert pump.calls == 1
    assert snap.pump_state.running is False
    assert orch._safety.snapshot().state == SafetyState.FAULT_LATCHED
    assert orch._safety.permits(token) is False


def test_in_chip_bias_observed_calibration_gate_and_live_campaign(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sealed": True}), encoding="utf-8")
    manifest_sha = hashlib.sha256(manifest.read_bytes()).hexdigest()

    def write_cal(name: str, status: str, validated: bool, pointer: str | None = manifest_sha):
        path = tmp_path / name
        payload = {
            "schema_version": 2,
            "acceptance_status": status,
            "physical_diameter_validated": validated,
            "observation_geometry": "confined_pancake_50um",
            "scale_um_per_px": 1.624666518,
            "recommended_model": {"name": "M2_joint_blur_film", "kappa": 0.93245, "c_film": 0.84787, "endpoint_offset_um": 0.0},
            "applicability": {"exposure_us": 80, "channel_um": [50, 50], "q2_ul_min": 20, "q1_range": [30, 60]},
            "manifest_sha256": pointer,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    # Pending archive stays blocked even with allow_in_chip_bias_observed=True.
    pending_path = write_cal("pending.json", "pending_architect_review", False)
    with pytest.raises(ValueError, match="awaiting independent acceptance"):
        Tier1Metrology.from_calibration_file(pending_path, allow_in_chip_bias_observed=True)

    # Inconsistent validated=True on in-chip status is rejected.
    bad_path = write_cal("bad.json", "accepted_in_chip_bias_observed", True)
    with pytest.raises(ValueError, match="Inconsistent"):
        Tier1Metrology.from_calibration_file(bad_path, allow_in_chip_bias_observed=True)

    # In-chip approved archive stays blocked by default, and opens only with explicit flag while keeping validated=False.
    in_chip_path = write_cal("in_chip.json", "accepted_in_chip_bias_observed", False)
    with pytest.raises(ValueError, match="awaiting independent acceptance"):
        Tier1Metrology.from_calibration_file(in_chip_path)
    metrology = Tier1Metrology.from_calibration_file(in_chip_path, allow_in_chip_bias_observed=True)
    assert metrology.physical_diameter_validated is False
    assert metrology.acceptance_status == "accepted_in_chip_bias_observed"
    assert metrology.live_hardware_authorized() is False
    assert metrology.live_hardware_authorized(allow_in_chip_bias_observed=True) is True
    assert metrology.evidence(wall_status="centered")["metrology_scope"] == "in_chip_calibrated_bias_observed"

    # End-to-end live-mode campaign with minor Windows OS jitter (+0.4 s) and 1e-12 float readback rounding.
    grid = tuple(encoded_flow(FlowPair(q, 20.0)) for q in range(30, 61, 2))
    initial = encoded_flow(FlowPair(50.0, 20.0))
    authority = TargetAuthority((57.0, 66.0), tuple((f, (57.0, 66.0)) for f in grid))
    prior = HistoricalPrior(-14.0, 3.0, (0.9,) * len(grid), tuple(66.0 - 0.3 * (f.q1_ul_min - 30.0) for f in grid),
                            slope_unit="diameter_um_per_log_flow_ratio")
    controller = PriorGuidedRestartMPCController(grid_flows=grid, authority=authority, prior=prior,
                                                 restart_model=RestartResidualModel(2.0, 12.0, rebound_amplitude_um=-1.2),
                                                 metrology=metrology, arm="proposed")

    class _JitterLiveGateway:
        def __init__(self):
            self.flow = initial
            self.epoch = 0
            self.win = 0
            self.t = 0.0
            self.oil = 1000.0
            self.water = 2000.0

        def require_tier1_live_preflight(self, m, *, allow_in_chip_bias_observed=False):
            if not m.live_hardware_authorized(allow_in_chip_bias_observed=allow_in_chip_bias_observed):
                raise ValueError("unauthorized")

        def current_flow(self):
            return FlowPair(self.flow.q1_ul_min + 1e-12, self.flow.q2_ul_min)

        def remaining_volume_ul(self):
            return self.oil, self.water

        def observe_window(self):
            self.win += 1
            start = self.t
            dt = 10.4 if self.win == 2 else 10.0  # simulate Windows serial/scheduler jitter
            self.t += dt
            self.oil -= self.flow.q1_ul_min * dt / 60.0
            diameter = 66.0 - 0.3 * (self.flow.q1_ul_min - 30.0)
            return WindowObservation(
                self.epoch, self.win, start, self.t, 10, 10, diameter, diameter,
                regime_label="complete_droplet", measurement_quality="accepted",
                flow_readback=self.current_flow(),
                metrology=metrology.evidence(wall_status="centered"),
            )

        def apply_flow(self, flow, *, kind):
            encoded = encoded_flow(flow)
            self.epoch += 1
            self.flow = encoded
            s = self.t
            self.t += 4.5
            rb = FlowPair(encoded.q1_ul_min + 1e-12, encoded.q2_ul_min)
            return PumpTransactionRecord(
                f"tx-{self.epoch}", kind, flow, encoded, rb, True,
                s + 0.1, s + 0.8, s + 2.0, s + 2.8, self.t,
            )

        def verify_stop(self):
            return {"verified": True, "timestamp_s": self.t}

    schedule = parse_reference_schedule("0:62.5,30:59.5", 60.0)
    res = run_tier1_campaign(_JitterLiveGateway(), controller, schedule,
                             chip_id="live-sim-chip", windows=6, mode="live",
                             allow_in_chip_bias_observed=True)
    assert res["status"] == "completed"
    assert res["physical_diameter_validated"] is False
    assert res["metrology"]["acceptance_status"] == "accepted_in_chip_bias_observed"
    assert len(res["reference"]) == 2

    # Non-encoded spoofed readback (e.g. 50.25 uL/min) must still trigger fail-closed safe_stop.
    bad_obs = WindowObservation(
        9, 99, 200.0, 210.0, 10, 10, 60.0, 60.0,
        regime_label="complete_droplet", measurement_quality="accepted",
        flow_readback=FlowPair(50.25, 20.0),
        metrology=metrology.evidence(wall_status="centered"),
    )
    bad_action = controller.propose(bad_obs, [], [])
    assert bad_action.kind == "safe_stop" and bad_action.reason == "unverified_encoded_readback"


def test_parse_reference_schedule_and_raw_frame_archiver(tmp_path):
    sched = parse_reference_schedule("0:63, 240:59, 450:61.5", 60.0)
    assert sched == ReferenceSchedule(((0.0, 63.0), (240.0, 59.0), (450.0, 61.5)))
    assert parse_reference_schedule(None, 61.0) == ReferenceSchedule(((0.0, 61.0),))
    with pytest.raises(ValueError):
        parse_reference_schedule("10:60", 60.0)
    with pytest.raises(ValueError):
        parse_reference_schedule("0:60:bad", 60.0)

    adapter = PipelineVisionService(recognition_backend="legacy")
    src = np.full((32, 64), 90, dtype=np.uint8)
    adapter._last_camera_packet = SimpleNamespace(frame_id=7, host_monotonic_timestamp=12.5, image=src)
    fid, stamp, copy_img = adapter.latest_raw_frame_copy()
    assert (fid, stamp) == (7, 12.5)
    copy_img[0, 0] = 255
    assert int(src[0, 0]) == 90

    frames = iter([(1, 1.0, np.full((16, 32), 50, np.uint8)),
                   (1, 1.0, np.full((16, 32), 50, np.uint8)),
                   (2, 1.1, np.full((16, 32), 120, np.uint8))])
    state = {"last": (0, 0.0, None)}

    def reader():
        try:
            state["last"] = next(frames)
        except StopIteration:
            pass
        return state["last"]

    out_dir = tmp_path / "raw_frames"
    archiver = RawFrameArchiver(reader, out_dir, interval_s=0.01)
    archiver.start()
    import time as _t
    deadline = _t.monotonic() + 2.0
    while _t.monotonic() < deadline and archiver._saved < 2:
        _t.sleep(0.01)
    summary = archiver.stop()
    assert summary["saved_frames"] == 2
    assert summary["errors"] == []
    lines = [json.loads(line) for line in (out_dir / "raw_frames.ndjson").read_text(encoding="utf-8").splitlines()]
    assert [row["frame_id"] for row in lines] == [1, 2]
    for row in lines:
        raw_bytes = (out_dir / row["file"]).read_bytes()
        assert hashlib.sha256(raw_bytes).hexdigest() == row["sha256"]


@pytest.mark.skipif(not capture("50_80", "generation").is_dir(), reason="Local Chip 2 sample frames unavailable")
def test_capture_tier1_live_walls_offline_produces_preflight_artifacts(tmp_path):
    frame_dir = capture("50_80", "generation") / "frames"
    paths = sorted(frame_dir.glob("*.png"))[:12]
    images = [grayscale(p) for p in paths]
    opt = tmp_path / "optical.json"
    opt.write_text(json.dumps({"calibration_id": "micrometer", "pixel_to_micron": 1.624667}), encoding="utf-8")
    summary = qualify_and_write_live_walls(
        images,
        output_dir=tmp_path / "preflight",
        prefix="chipA",
        optical_calibration=opt,
        camera_meta={"camera_id": "offline", "exposure_us": 80.0, "gain": 0.0, "frame_rate": 100.0},
    )
    assert summary["qualified"] is True
    assert summary["status"] == "centered"
    assert 48.0 <= summary["span_um"] <= 52.0
    for key in ("walls_file", "wall_frame", "wall_metadata", "overlay"):
        target = Path(summary[key])
        assert target.is_file()
        assert hashlib.sha256(target.read_bytes()).hexdigest()
    assert read(Path(summary["walls_file"]))["status"] == "centered"


def test_vision_adapter_uses_single_frame_batch_in_tier1_mode():
    frame = np.zeros((32, 64), dtype=np.uint8)

    default_adapter = PipelineVisionService(recognition_backend="legacy")
    default_adapter._submit_processing_frame(1, 1.0, frame)
    assert default_adapter._frame_queue.qsize() == 0

    tier1_adapter = PipelineVisionService(recognition_backend="legacy")
    tier1_adapter.set_tier1_metrology(Tier1Metrology(scale_um_per_px=1.624667))
    tier1_adapter._submit_processing_frame(1, 1.0, frame)
    assert tier1_adapter._frame_queue.qsize() == 1
    queued = tier1_adapter._frame_queue.get_nowait()
    assert len(queued) == 1 and queued[0][0] == 1


def test_fast_3s_live_mode_accelerates_tracking_without_losing_accuracy_or_occlusion_safety():
    metrology = Tier1Metrology(
        volume_correction_factor=0.84787,
        slip_ratio_kappa=0.93245,
        exposure_s=80e-6,
        scale_um_per_px=1.624666518,
        q1_range=(30.0, 60.0),
        fixed_q2_ul_min=20.0,
    )
    grid = tuple(encoded_flow(FlowPair(q, 20.0)) for q in range(30, 61, 2))
    initial = encoded_flow(FlowPair(50.0, 20.0))
    authority = TargetAuthority((56.0, 68.0), tuple((f, (56.0, 68.0)) for f in grid))
    prior = HistoricalPrior(
        -13.5, 3.0, (0.95,) * len(grid),
        tuple(66.3 - 0.29 * (f.q1_ul_min - 30.0) for f in grid),
        slope_unit="diameter_um_per_log_flow_ratio",
    )
    shape = PlantShape(
        "chip2_biased_test",
        (30.0, 40.0, 50.0, 60.0),
        (66.34, 62.77, 59.39, 57.68),
        "chip2_g1_m2_plus_offset",
        offset_um=1.6,
        curvature_um=0.8,
    )
    schedule = ReferenceSchedule(((0.0, 64.0), (180.0, 60.5)))

    def run_for(settings: Tier1Settings, windows: int):
        plant = IndependentPlant(shape, initial, metrology, seed=20261209, event="occlusion",
                                 window_period_s=settings.period_s)
        controller = PriorGuidedRestartMPCController(
            grid_flows=grid, authority=authority, prior=prior,
            restart_model=RestartResidualModel(2.0, 12.0, rebound_amplitude_um=-1.2),
            metrology=metrology, settings=settings, arm="proposed",
        )
        return run_tier1_campaign(plant, controller, schedule, chip_id="fast-test", windows=windows, mode="simulation")

    slow = run_for(Tier1Settings(), 30)  # 300 s at 10 s/window
    fast_settings = Tier1Settings.fast_live(period_s=3.0, response_wait_s=12.0)
    assert fast_settings.horizon_windows == 20
    assert fast_settings.immediate_nominal_on_target_change is True
    fast = run_for(fast_settings, 100)  # 300 s at 3 s/window

    assert slow["status"] == "completed" and fast["status"] == "completed"
    # Fast mode dispatches the first nominal feedforward action on the first 3 s window, far ahead of 10 s mode.
    slow_first_tx_s = slow["transitions"][0]["stop_started_s"] - slow["baseline"][-1]["window"]["source_end_s"]
    fast_first_tx_s = fast["transitions"][0]["stop_started_s"] - fast["baseline"][-1]["window"]["source_end_s"]
    assert fast_first_tx_s <= 6.0 and slow_first_tx_s >= 18.0

    # Zero pump actions during the [120, 140) s occlusion window in fast mode, and full recovery afterward.
    occl_rows = [r for r in fast["trace"] if r["plant_event"] == "occlusion"]
    assert len(occl_rows) >= 6
    assert all(r["transaction_id"] is None and r["decision"]["gate"] == "occlusion_hold" for r in occl_rows)

    # Steady accuracy on the tail of step 2 stays well inside 1.0 um without excess restarts.
    tail = [r for r in fast["trace"][-12:] if r["true_diameter_um"] is not None]
    tail_mae = float(np.mean([abs(r["true_diameter_um"] - r["target_um"]) for r in tail]))
    assert tail_mae <= 0.85
    assert fast["confirmed_restarts"] <= 4



