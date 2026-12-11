from __future__ import annotations

import json
import math
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from backend.campaign.live_gateway import MockTSPumpPlant
from backend.campaign.models import FlowPair, WindowObservation
from backend.campaign.protocols import ControllerAction
from backend.campaign.tier1_control import Tier1Settings
from backend.campaign.tier1_runtime import ReferenceSchedule, run_tier1_campaign
from backend.campaign.tier1_supervision import Tier1Metrology
from backend.orchestrator import service
from backend.orchestrator.service import OrchestratorService
from backend.orchestrator.state import SystemState
from backend.orchestrator.vision_adapter import PipelineVisionService
from backend.vision import rectified_measurement
from backend.vision.fixed_view import FixedDropletView
from tools.offline_sprint_io import digest
from tools import run_control_tier1_experiment as runner


@pytest.fixture
def live_mock(monkeypatch, tmp_path):
    input_files = {
        "calibration": {}, "optical-calibration": dict(schema_version=1, pixel_to_micron=1.6,
            calibration_id="offline", created_at="2026-12-11T00:00:00Z", magnification="4x", view_id="mock",
            uncertainty_um_per_px=.003, calibration_image_sha256="a" * 64),
        "wall-geometry": [{}, {}], "wall-frame": {}, "wall-metadata": {"camera": {"exposure_us": 80.}},
    }
    output = tmp_path / "result.json"
    arguments = ["tier1", "--mode", "live", "--output", str(output), "--chip-id", "test-chip",
                 "--pump-port", "mock", "--camera", "mock", "--camera-backend", "mock",
                 "--oil-ul", "1000", "--water-ul", "1000", "--confirmed-band", "54", "64",
                 "--safe-q1", "40", "50", "60", "--confirm-live-hardware", "--confirm-raw-review",
                 "--confirm-stop-path", "--max-elapsed-s", "240"]
    for flag, value in input_files.items():
        path = tmp_path / f"{flag}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        arguments.extend([f"--{flag}", str(path)])
    monkeypatch.setattr(sys, "argv", arguments)
    metrology = Tier1Metrology(physical_diameter_validated=True, acceptance_status="accepted", scale_um_per_px=1.6,
                              q1_range=(30., 60.), fixed_q2_ul_min=20.)
    monkeypatch.setattr(runner.Tier1Metrology, "from_calibration_file", lambda *a, **kw: metrology)
    monkeypatch.setattr(runner, "grayscale", lambda _: np.zeros((20, 20)))
    monkeypatch.setattr(rectified_measurement, "precheck_wall_centering", lambda *a: {"status": "centered"})
    orchestrator = Mock()
    orchestrator.vision_service.tier1_camera_preflight.return_value = {"wall_status": "centered", "exposure_us": 80.}
    orchestrator.get_shutdown_status.return_value = {"ready": True, "reasons": []}
    monkeypatch.setattr(service, "OrchestratorService", Mock(return_value=orchestrator))
    monkeypatch.setattr(runner, "_prior", Mock())
    monkeypatch.setattr(runner, "PriorGuidedRestartMPCController", Mock())
    monkeypatch.setattr(runner, "LiveOrchestratorGateway", Mock())
    archiver = Mock()
    archiver.stop.return_value = {"saved_frames": 2}
    monkeypatch.setattr(runner, "RawFrameArchiver", Mock(return_value=archiver))
    campaign = Mock(return_value={"status": "completed", "stop": {"verified": True}, "trace": ["archived"]})
    monkeypatch.setattr(runner, "run_tier1_campaign", campaign)

    def invoke():
        code = runner.main()
        data = json.loads(output.read_text(encoding="utf-8"))
        assert len(data["sources"]) == 5 and data["live_window_settings"]["fresh_frame_coverage"]
        assert data["live_baseline_settings"]["steady_baseline_windows"] == 5
        return code, data

    return SimpleNamespace(orchestrator=orchestrator, campaign=campaign, archiver=archiver, invoke=invoke)


def test_live_camera_timeout_releases_vision_without_pump_io(live_mock, monkeypatch):
    clock = iter((0., .5, 5.1))
    monkeypatch.setattr(runner, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=lambda _: None))
    orch = live_mock.orchestrator
    orch.vision_service.tier1_camera_preflight.return_value["exposure_us"] = 160.
    code, result = live_mock.invoke()
    assert code == 2 and result["status"] == "startup_or_runtime_error"
    assert result["lifecycle_stage"] == "video_prepared" and result["failed_stage"] == "camera_verified"
    assert result["startup_error"] == {"type": "RuntimeError",
                                       "message": "Actual camera wall or 80 µs exposure could not be verified"}
    assert not result["pump_may_have_started"] and not result["system_initialized"]
    assert result["stop_verified"] is None and result["stop_error"] is None
    orch.vision_adapter.stop.assert_called_once()
    orch.initialize_system.assert_not_called()
    orch.stop.assert_not_called()
    orch.pump_service.disconnect.assert_not_called()
    orch.get_shutdown_status.assert_not_called()


def test_live_init_readback_failure_verifies_stop_and_preserves_error(live_mock):
    orch = live_mock.orchestrator
    orch.initialize_system.side_effect = OSError("initial flow readback failed")
    code, result = live_mock.invoke()
    assert code == 2 and result["status"] == "startup_or_runtime_error"
    assert result["lifecycle_stage"] == "camera_verified" and result["failed_stage"] == "system_initialized"
    assert result["startup_error"] == {"type": "OSError", "message": "initial flow readback failed"}
    assert result["pump_may_have_started"] and not result["system_initialized"] and result["stop_verified"]
    orch.start_external_tier1.assert_not_called()
    orch.stop.assert_called_once()
    orch.pump_service.disconnect.assert_called_once()


@pytest.mark.parametrize("stop_ready", [True, False])
def test_live_running_failure_persists_both_primary_and_shutdown_results(live_mock, stop_ready):
    orch = live_mock.orchestrator
    orch.get_shutdown_status.return_value = {"ready": stop_ready, "reasons": ["pump channels not verified"]}
    live_mock.campaign.side_effect = ConnectionError("lost running readback")
    code, result = live_mock.invoke()
    assert code == 2 and result["status"] == "startup_or_runtime_error"
    assert result["lifecycle_stage"] == result["failed_stage"] == "campaign_running"
    assert result["startup_error"] == {"type": "ConnectionError", "message": "lost running readback"}
    assert result["pump_may_have_started"] and result["system_initialized"]
    assert result["stop_verified"] is stop_ready
    assert result["stop_error"] == (None if stop_ready else "pump channels not verified")
    assert result["raw_frame_archive"] == {"saved_frames": 2}
    orch.stop.assert_called_once()
    orch.pump_service.disconnect.assert_called_once()
    live_mock.archiver.stop.assert_called_once()


def test_live_success_persists_cutoff_settings_and_verified_campaign_stop(live_mock):
    code, result = live_mock.invoke()
    assert code == 0 and result["lifecycle_stage"] == "completed"
    assert result["startup_error"] is None and result["stop_verified"] and result["trace"] == ["archived"]
    assert result["max_elapsed_s"] == live_mock.campaign.call_args.kwargs["max_elapsed_s"] == 240.
    configuration = live_mock.orchestrator.configure.call_args.args[0]
    assert OrchestratorService._is_realtime_mode(SimpleNamespace(_cfg=configuration))
    live_mock.orchestrator.stop.assert_not_called()
    live_mock.orchestrator.pump_service.disconnect.assert_called_once()


def test_preflight_only_records_cutoff_before_constructing_orchestrator(live_mock, monkeypatch):
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--preflight-only"])
    code, result = live_mock.invoke()
    assert code == 0 and result["ready_for_hardware"] and result["max_elapsed_s"] == 240.
    service.OrchestratorService.assert_not_called()


def test_live_fixed_view_uses_original_reference_and_enables_camera_guard(live_mock, monkeypatch):
    walls = [dict(y1=.45, y2=.46), dict(y1=.54, y2=.55)]
    reference = np.random.default_rng(43).integers(0, 255, size=(100, 120), dtype=np.uint8)
    path = sys.argv[sys.argv.index("--wall-geometry") + 1]
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(walls, stream)
    monkeypatch.setattr(runner, "grayscale", lambda _: reference)
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--fixed-view-patches", "10", "8", "24", "24", "70", "65", "24", "24"])

    code, result = live_mock.invoke()

    assert code == 0 and result["fixed_view_patches_px"] == [[10, 8, 24, 24], [70, 65, 24, 24]]
    sample_guard = live_mock.orchestrator.vision_service.set_tier1_fixed_view.call_args.args[0]
    assert sample_guard.check(reference)["status"] == "centered"
    changed = reference.copy()
    changed[45:55, :] = 0
    assert sample_guard.check(changed)["status"] == "centered"
    assert sample_guard.check(np.roll(reference, 3, axis=0))["status"] == "fixed_view_unverified"
    changed[65:89, 70:94] = 0
    assert sample_guard.check(changed)["status"] == "fixed_view_unverified"


def test_fixed_view_rejects_a_patch_that_touches_the_measurement_band():
    walls = [dict(y1=.45, y2=.46), dict(y1=.54, y2=.55)]
    reference = np.random.default_rng(49).integers(0, 255, size=(100, 120), dtype=np.uint8)
    with pytest.raises(ValueError, match="outside the measurement band"):
        FixedDropletView(reference, walls, [[10, 23, 24, 24], [70, 65, 24, 24]])


@pytest.mark.parametrize(("same_chip", "last_valid"), [(True, False), (False, False), (True, True)])
def test_live_shared_baseline_accepts_only_same_chip_and_sources(live_mock, monkeypatch, tmp_path, same_chip, last_valid):
    source_names = ("calibration", "optical-calibration", "wall-geometry", "wall-frame", "wall-metadata")
    sources = {str(tmp_path / f"{name}.json"): digest(tmp_path / f"{name}.json") for name in source_names}
    baseline_receipt = tmp_path / "open_loop.json"
    baseline_receipt.write_text(json.dumps({
        "mode": "live", "arm": "open_loop", "status": "baseline_rejected" if last_valid else "completed",
        "stop_verified": True, "confirmed_restarts": 0,
        "chip": "test-chip" if same_chip else "other-chip", "sources": sources,
        "baseline": [{"gate": "accepted", "window": {"median_um": 63.2, "flow_readback": {"q1_ul_min": 50.0, "q2_ul_min": 20.0}},
                      "steady_anchor_audit": {} if last_valid else {"steady": True, "valid_windows": 5, "duration_s": 15.0, "median_um": 63.0}},
                     {"gate": "measurement_hold", "window": {"median_um": 76.0}}],
    }), encoding="utf-8")
    flags = ["--shared-baseline-last-valid"] if last_valid else []
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--shared-baseline-receipt", str(baseline_receipt), *flags])

    code, result = live_mock.invoke()

    if same_chip:
        expected = 63.2 if last_valid else 63.0
        assert code == 0 and result["shared_baseline_receipt"]["median_um"] == expected
        assert live_mock.campaign.call_args.kwargs["shared_baseline_um"] == expected
    else:
        assert code == 2 and result["failed_stage"] == "preflight"
        service.OrchestratorService.assert_not_called()


def test_invalid_cli_elapsed_limit_gets_a_receipt_before_video(live_mock, monkeypatch):
    argv = list(sys.argv)
    argv[argv.index("--max-elapsed-s") + 1] = "nan"
    monkeypatch.setattr(sys, "argv", argv)
    code, result = live_mock.invoke()
    assert code == 2 and result["failed_stage"] == "preflight"
    assert "--max-elapsed-s" in result["startup_error"]["message"]
    service.OrchestratorService.assert_not_called()


@pytest.mark.parametrize("fresh_walls", [True, False])
def test_external_tier1_rechecks_camera_after_pump_initialization(monkeypatch, fresh_walls):
    vision = Mock()
    pump = Mock()
    orch = OrchestratorService(vision_service=vision, vision_adapter=vision, pump_service=pump)
    orch._state = SystemState.INITIALIZED
    orch._cfg = SimpleNamespace(video_source_type="camera")
    orch.run_preflight_check = Mock(return_value={"ok": True})
    orch._sync_pump_flow_readback = Mock(return_value=True)
    first = {"wall_status": "wall_evidence_unresolved", "exposure_us": 80.0}
    second = {"wall_status": "centered" if fresh_walls else first["wall_status"], "exposure_us": 80.0}
    vision.tier1_camera_preflight.side_effect = [first, second]
    clock = iter((0.0, 0.1, 0.2, 5.1))
    monkeypatch.setattr(service, "time", SimpleNamespace(monotonic=lambda: next(clock), sleep=Mock()))
    metrology = Mock()
    metrology.matches_exposure.side_effect = lambda value: value == 80.0

    if fresh_walls:
        orch.start_external_tier1(metrology, Mock())
        pump.start_infusion_and_verify.assert_called_once_with([1, 2])
    else:
        with pytest.raises(ValueError, match="required before infusion"):
            orch.start_external_tier1(metrology, Mock())
        pump.start_infusion_and_verify.assert_not_called()
    assert vision.tier1_camera_preflight.call_count == 2


def test_tier1_wall_evidence_uses_only_recent_causal_camera_samples(monkeypatch):
    vision = PipelineVisionService()
    vision.set_tier1_metrology(Tier1Metrology())
    checks = Mock(return_value={"status": "wall_evidence_unresolved"})
    monkeypatch.setattr(rectified_measurement, "check_generation_wall_frames", checks)
    monkeypatch.setattr(rectified_measurement, "normalize_generation_wall_frame", lambda image: image)
    image = lambda value: np.full((20, 20), value, dtype=np.uint8)
    for frame_id, timestamp in [(1, 1.0), (2, 4.0), (3, 4.2), (4, 4.4), (5, 4.6),
                                (6, 4.8), (7, 5.0), (9, 5.2)]:
        vision._remember_tier1_wall_frame(image(frame_id), frame_id, timestamp)

    verdict = vision._check_generation_walls(image(8), [], 8, 5.1)

    assert verdict == {"status": "wall_evidence_unresolved", "frame_basis": "raw_camera"}
    assert [int(frame[0, 0]) for frame in checks.call_args.args[0]] == [2, 3, 4, 5, 6, 7, 8]
    assert checks.call_args.kwargs == {"phase_diverse": True}


@pytest.mark.parametrize("second_half_valid", [True, False])
def test_temporal_wall_quartile_requires_independent_centered_halves(monkeypatch, second_half_valid):
    rejected = {"status": "wall_evidence_unresolved"}
    centered = {"status": "centered", "dy_px": 0.5}
    second = centered if second_half_valid else rejected
    verify_scene = Mock(side_effect=[rejected, centered, centered, second, rejected])
    monkeypatch.setattr(rectified_measurement, "_check_generation_wall_scene", verify_scene)
    frames = [np.full((20, 20), i, dtype=np.uint8) for i in range(12)]

    result = rectified_measurement.check_generation_wall_frames(frames, [], phase_diverse=True)

    assert result["frame_count"] == 12
    if second_half_valid:
        assert result["status"] == "centered" and result["temporal_quantile"] == .25
    else:
        assert result["status"] == "wall_evidence_unresolved"


class TimedMockBench:
    """Place sampled windows on a common 3 s clock after mock pump transactions."""

    def __init__(self):
        self.pump = MockTSPumpPlant(initial_flow=FlowPair(50., 20.))
        self.window_index = 0

    def current_flow(self):
        return self.pump.current_flow

    def remaining_volume_ul(self):
        return self.pump.remaining_volume_ul()

    def apply_flow(self, flow, *, kind):
        return self.pump.apply_flow(flow, kind=kind)

    def verify_stop(self):
        return self.pump.verify_stop()

    def observe_window(self):
        start = math.ceil(self.pump.clock_s / 3.) * 3.
        self.pump.advance_time(start + 3. - self.pump.clock_s)
        self.window_index += 1
        return WindowObservation(self.pump.epoch_id, self.window_index, start, start + 3., 5, 5, 60., 60.,
                                 flow_readback=self.pump.current_flow,
                                 metrology=dict(wall_status="centered", static_artifact=False, optical_fault=False))


def run_timed_mock(arm="proposed", action_windows=(), **options):
    bench = TimedMockBench()
    controller = Mock(settings=Tier1Settings.fast_live(), metrology=Tier1Metrology(), last_audit={})
    controller.name = arm

    def propose(window, _history, transactions):
        if window.source_start_s - 3. in action_windows:
            next_flow = FlowPair(40. if len(transactions) % 2 == 0 else 50., 20.)
            return ControllerAction("feedback_correction", next_flow)
        return ControllerAction("hold")

    controller.propose.side_effect = propose
    result = run_tier1_campaign(bench, controller, ReferenceSchedule(((0., 60.), (120., 58.))),
                                chip_id="offline", windows=90, **options)
    return result, bench, controller


def test_default_elapsed_limit_uses_the_window_budget():
    result, bench, _ = run_timed_mock()
    assert result["completed_windows"] == result["planned_windows"] == 90
    assert result["max_elapsed_s"] is None and result["stop_reason"] == "window_budget_completed"
    assert bench.pump.stopped and result["stop"]["verified"]


def test_shared_baseline_checks_one_current_window_and_initializes_from_common_size():
    result, _, controller = run_timed_mock(shared_baseline_um=64.0, steady_baseline_windows=5,
                                           steady_baseline_min_duration_s=15.0, max_elapsed_s=3.0)
    assert result["status"] == "completed"
    assert len(result["baseline"]) == 1
    assert result["baseline"][0]["window"]["median_um"] == 60.0
    assert controller.reset.call_args.args[0]["baseline_um"] == 64.0


@pytest.mark.parametrize(("filament_windows", "expected"), [(2, "completed"), (8, "safe_stop_required")])
def test_initial_settling_wait_preserves_persistent_filament_stop(monkeypatch, filament_windows, expected):
    observe = TimedMockBench.observe_window

    def observe_startup(bench):
        window = observe(bench)
        if window.window_index <= filament_windows:
            return replace(window, valid_frames=0, mean_um=None, median_um=None,
                           regime_label="unbroken_filament", filament_frame_fraction=1.0)
        return window

    monkeypatch.setattr(TimedMockBench, "observe_window", observe_startup)

    result, _, _ = run_timed_mock(settle_after_start=True, baseline_attempts=12, steady_baseline_windows=5,
                                  steady_baseline_min_duration_s=15.0, max_elapsed_s=3.0)

    gates = [row["gate"] for row in result["baseline"]]
    assert gates[:4] == ["restart_transient_hold"] * 4
    assert result["status"] == expected and result["stop"]["verified"]
    if expected == "completed":
        assert result["baseline"][-1]["steady_anchor_audit"]["valid_windows"] == 5
        assert result["completed_windows"] == 1
    else:
        assert gates[4:] == ["filament_confirmation_hold", "safe_stop_required"]
        assert result["completed_windows"] == 0


@pytest.mark.parametrize(("arm", "actions"), [
    ("standard_mpc", (0., 120.)), ("proposed", (0.,)), ("discrete_pi", (0., 60., 120.)),
])
def test_arms_with_different_restart_counts_use_the_same_elapsed_gate(arm, actions):
    result, bench, controller = run_timed_mock(arm, (*actions, 240.), max_elapsed_s=240.)
    assert result["status"] == "completed" and result["stop_reason"] == "max_elapsed_s_reached"
    assert result["elapsed_at_limit_s"] == 240.
    assert result["confirmed_restarts"] == len(actions)
    assert all(row["elapsed_s"] < 240. for row in result["trace"])
    assert all(call.args[0].source_start_s < 243. for call in controller.propose.call_args_list)
    assert bench.pump.stopped and result["stop"]["verified"]


def test_campaign_preserves_runtime_error_when_stop_raises():
    bench = TimedMockBench()
    bench.verify_stop = Mock(side_effect=OSError("stop polling failed"))
    controller = Mock(settings=Tier1Settings.fast_live(), metrology=Tier1Metrology())
    controller.propose.side_effect = ConnectionError("readback lost")
    with pytest.raises(ConnectionError, match="readback lost") as raised:
        run_tier1_campaign(bench, controller, ReferenceSchedule(((0., 60.),)), chip_id="offline", windows=3)
    assert isinstance(raised.value.__cause__, OSError)
    bench.verify_stop.assert_called_once()
