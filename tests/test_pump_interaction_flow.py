from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace

from backend.orchestrator.models import SystemConfig
from backend.orchestrator.service import OrchestratorService
from backend.orchestrator.state import SystemState
from backend.pid_control.models import PIDCommand
from backend.pump_hardware.models import FlowUpdateResult, PumpConnectionState, PumpOperationResult, RunState


def _calibration() -> dict[str, object]:
    return {
        "schema_version": 1,
        "calibration_id": "test-calibration",
        "created_at": "2026-08-26T10:00:00+08:00",
        "magnification": "20x",
        "view_id": "test-view",
        "pixel_to_micron": 1.0,
        "uncertainty_um_per_px": 0.01,
        "calibration_image_sha256": "a" * 64,
        "cross_view_cv_percent": 1.0,
    }


def _authorize_generation_pid(service: OrchestratorService) -> None:
    service._plant_calibration=SimpleNamespace()
    service.pid_config.log_sensitivity_calibrated=True


class _PumpStub:
    def __init__(self, *, stop_ok: bool = True, start_ok: bool = True) -> None:
        self.serial_config = SimpleNamespace(port="", address=1, baudrate=1200, parity="N")
        self.calls: list[str] = []
        self.stop_ok = stop_ok
        self.start_ok = start_ok

    def disconnect(self) -> None:
        self.calls.append("disconnect")

    def connect_and_probe(self) -> PumpConnectionState:
        self.calls.append("connect")
        return PumpConnectionState(serial_connected=True, comm_established=True, fully_ready=True)

    def start_infusion_and_verify(self, channels) -> PumpOperationResult:
        self.calls.append(f"start:{channels}")
        return PumpOperationResult(ok=self.start_ok, verified=self.start_ok, reason="start failed" if not self.start_ok else "")

    def stop_system_and_verify(self) -> PumpOperationResult:
        self.calls.append("stop")
        return PumpOperationResult(ok=self.stop_ok, verified=self.stop_ok, reason="stop failed" if not self.stop_ok else "")


class PumpInteractionFlowTests(unittest.TestCase):
    def test_realtime_pid_cannot_start_without_generation_dynamics_mapping(self) -> None:
        adapter=SimpleNamespace(start=lambda: (_ for _ in ()).throw(AssertionError("must not start")))
        service=OrchestratorService(
            vision_service=SimpleNamespace(),vision_adapter=adapter,pump_service=_PumpStub()
        )
        service._cfg=SystemConfig(
            target_diameter=50.0,pixel_to_micron=1.0,video_source_type="camera",
            video_source="",initial_q1=50.0,initial_q2=20.0,
            control_interval_ms=500,calibration=_calibration(),
        )
        service._state=SystemState.INITIALIZED

        with self.assertRaisesRegex(RuntimeError,"生成区 Q1/Q2 动力学标定"):
            service.start()

    def test_hardware_rejects_q1_not_above_q2_even_if_runtime_gap_is_mutated(self) -> None:
        from backend.pump_hardware.service import PumpHardwareService

        pump = PumpHardwareService()
        pump.runtime_config.min_q1_q2_gap = -100.0

        result = pump.update_flow_while_running(20.0, 20.0)

        self.assertFalse(result.ok)
        self.assertIn("Q1", result.reason)

    @staticmethod
    def _local_system_config(control_interval_ms: int) -> SystemConfig:
        return SystemConfig(
            target_diameter=50.0,
            pixel_to_micron=1.0,
            video_source_type="video",
            video_source="sample.avi",
            initial_q1=50.0,
            initial_q2=20.0,
            control_interval_ms=control_interval_ms,
            calibration={},
        )

    def test_configure_preserves_user_control_interval_exactly(self) -> None:
        service = OrchestratorService(vision_service=SimpleNamespace())
        config = self._local_system_config(12_345)

        service.configure(config)

        self.assertEqual(config.control_interval_ms, 12_345)
        self.assertEqual(service._cfg.control_interval_ms, 12_345)

    def test_configure_rejects_control_interval_below_hardware_minimum(self) -> None:
        service = OrchestratorService(vision_service=SimpleNamespace())

        with self.assertRaisesRegex(ValueError, r"\[7500, 30000\]"):
            service.configure(self._local_system_config(7_499))

    def _realtime_preflight_service(self, calibration_snapshot) -> OrchestratorService:
        adapter = SimpleNamespace(get_snapshot=lambda: calibration_snapshot)
        service = OrchestratorService(
            vision_service=SimpleNamespace(),
            vision_adapter=adapter,
            pump_service=_PumpStub(),
        )
        service._cfg = SystemConfig(
            target_diameter=50.0,
            pixel_to_micron=1.0,
            video_source_type="camera",
            video_source="",
            initial_q1=50.0,
            initial_q2=20.0,
            control_interval_ms=500,
            calibration={},
        )
        service._state = SystemState.INITIALIZED
        service._pump_control_enabled = True
        service._pump_state.connected = True
        service._pump_state.comm_established = True
        service._safety.confirm_stopped()
        return service

    def test_preflight_accepts_successful_runtime_channel_calibration(self) -> None:
        service = self._realtime_preflight_service(
            {
                "channel_calibration_status": "calibrated",
                "channel_calibration_confidence": 1.0,
                "scale_source": "generation_channel_width",
                "pixel_to_micron": 1.6475,
                "channel_width_um": 50.0,
                "channel_width_px": 30.35,
            }
        )

        result = service.run_preflight_check()

        self.assertTrue(result["ok"], result["issues"])
        self.assertEqual(result["calibration_source"], "runtime_channel")

    def test_preflight_rejects_unverified_configured_scale_without_json(self) -> None:
        service = self._realtime_preflight_service(
            {
                "channel_calibration_status": "user_config",
                "channel_calibration_confidence": 0.0,
                "scale_source": "configured_unverified",
                "pixel_to_micron": 1.6475,
                "channel_width_um": 50.0,
                "channel_width_px": None,
            }
        )

        result = service.run_preflight_check()

        self.assertFalse(result["ok"])
        self.assertEqual(result["calibration_source"], "none")
        self.assertTrue(any("runtime channel calibration" in issue for issue in result["issues"]))

    def test_interaction_test_rejects_q1_not_above_q2_before_connect(self) -> None:
        service = OrchestratorService.__new__(OrchestratorService)
        service.pump_service = _PumpStub()
        service._state = SystemState.IDLE
        service._log = lambda _message: None

        with self.assertRaises(ValueError):
            service.run_pump_interaction_test(
                port="COM3", address=1, baudrate=1200, parity="N", q1=20.0, q2=20.0
            )

        self.assertEqual(service.pump_service.calls, [])

    def test_interaction_start_verification_failure_still_protectively_stops(self) -> None:
        pump = _PumpStub(start_ok=False)
        service = OrchestratorService(vision_service=SimpleNamespace(), pump_service=pump)
        self.addCleanup(service._safety.shutdown)
        self.addCleanup(service.close_background_services)
        service._apply_init_flow_rates = lambda _q1, _q2: PumpOperationResult(ok=True, verified=True)

        result = service.run_pump_interaction_test(
            port="COM3", address=1, baudrate=1200, parity="N", q1=50.0, q2=20.0
        )

        self.assertFalse(result["ok"])
        self.assertEqual(pump.calls, ["disconnect", "connect", "start:[1, 2]", "stop"])
        self.assertEqual(result["steps"][-1]["name"], "异常保护停止")

    def test_flow_readback_failure_invalidates_communication_state(self) -> None:
        class ReadbackFailurePump(_PumpStub):
            def get_current_q_state(self):
                raise RuntimeError("readback timeout")

        pump = ReadbackFailurePump()
        service = OrchestratorService(vision_service=SimpleNamespace(), pump_service=pump)
        service._pump_control_enabled = True
        service._pump_state.comm_established = True
        service._pump_state.q1 = 50.0
        service._pump_state.q2 = 20.0

        self.assertFalse(service._sync_pump_flow_readback("test"))
        self.assertFalse(service._pump_state.comm_established)
        self.assertFalse(service._pump_control_enabled)
        self.assertIsNone(service._pump_state.q1_actual)
        self.assertIsNone(service._pump_state.q2_actual)

    def test_stop_failure_keeps_error_state_and_does_not_claim_safe(self) -> None:
        pump = _PumpStub(stop_ok=False)
        adapter = SimpleNamespace(stop=lambda: None)
        service = OrchestratorService(vision_service=SimpleNamespace(), vision_adapter=adapter, pump_service=pump)
        service._cfg = SimpleNamespace(video_source_type="camera")
        service._state = SystemState.RUNNING
        service._pump_state.running = True
        service._pump_control_enabled = True

        service.stop()

        self.assertEqual(service._state, SystemState.ERROR)
        self.assertTrue(service._pump_state.running)
        self.assertTrue(service._pump_state.last_error)
        self.assertIn("stop", pump.calls)

    def test_orchestrators_have_isolated_pid_controllers(self) -> None:
        first = OrchestratorService(vision_service=SimpleNamespace())
        second = OrchestratorService(vision_service=SimpleNamespace())
        self.assertIsNot(first._pid_controller, second._pid_controller)
        first._pid_controller.integral = 123.0
        self.assertNotEqual(second._pid_controller.integral, 123.0)

    def test_error_and_pause_recovery_never_restart_infusion(self) -> None:
        pump = _PumpStub()
        service = OrchestratorService(vision_service=SimpleNamespace(), vision_adapter=SimpleNamespace(), pump_service=pump)
        service._pump_control_enabled = True
        service._state = SystemState.ERROR
        ok, _ = service._try_resume_infusion("error")
        self.assertFalse(ok)
        service._state = SystemState.PAUSED
        service._pause_event.set()
        ok, _ = service._try_resume_infusion("pause")
        self.assertFalse(ok)
        self.assertEqual(pump.calls, [])

    def test_pause_publishes_paused_before_stopping_pump(self) -> None:
        pump = _PumpStub()
        service = OrchestratorService(vision_service=SimpleNamespace(), vision_adapter=SimpleNamespace(), pump_service=pump)
        service._cfg = SimpleNamespace(video_source_type="camera")
        service._state = SystemState.RUNNING
        service._pump_control_enabled = True
        original = pump.stop_system_and_verify
        def stop_check():
            self.assertEqual(service._state, SystemState.PAUSED)
            return original()
        pump.stop_system_and_verify = stop_check
        service.pause()
        self.assertEqual(service._state, SystemState.PAUSED)
        self.assertEqual(pump.calls, ["stop"])

    def test_adapter_start_failure_rolls_back_adapter_and_recorder(self) -> None:
        pump = _PumpStub()
        adapter = SimpleNamespace(
            start=lambda: (_ for _ in ()).throw(RuntimeError("adapter failed")),
            stop=lambda: setattr(adapter, "stopped", True),
            stopped=False,
        )
        service = OrchestratorService(vision_service=SimpleNamespace(), vision_adapter=adapter, pump_service=pump)
        service._cfg = SystemConfig(
            target_diameter=50.0,
            pixel_to_micron=1.0,
            video_source_type="camera",
            video_source="",
            initial_q1=50.0,
            initial_q2=20.0,
            control_interval_ms=500,
            calibration=_calibration(),
        )
        service._state = SystemState.INITIALIZED
        service._pump_control_enabled = True
        service._pump_state.connected = True
        service._pump_state.comm_established = True
        _authorize_generation_pid(service)

        with self.assertRaises(RuntimeError):
            service.start()

        self.assertTrue(adapter.stopped)
        self.assertEqual(pump.calls, [])
        self.assertFalse(service._pump_control_enabled)
        self.assertFalse(service._pid_data_recorder.status()["active"])
        self.assertFalse(service._pid_data_recorder.has_unsaved_data())

    def test_resume_never_starts_infusion(self) -> None:
        pump = _PumpStub(start_ok=False)
        service = OrchestratorService(
            vision_service=SimpleNamespace(),
            vision_adapter=SimpleNamespace(stop=lambda: None),
            pump_service=pump,
        )
        service._cfg = SimpleNamespace(video_source_type="camera")
        service._state = SystemState.PAUSED
        service._pause_event.set()
        service._pump_control_enabled = True
        service._pump_state.connected = True
        service._pump_state.comm_established = True

        service.resume()

        self.assertEqual(service._state, SystemState.INITIALIZED)
        self.assertTrue(service._pump_control_enabled)
        self.assertEqual(pump.calls, [])

    def test_resume_does_not_readback_or_restart(self) -> None:
        pump = _PumpStub()
        pump.get_current_q_state = lambda: (_ for _ in ()).throw(RuntimeError("readback timeout"))
        service = OrchestratorService(
            vision_service=SimpleNamespace(),
            vision_adapter=SimpleNamespace(stop=lambda: None),
            pump_service=pump,
        )
        service._cfg = SimpleNamespace(video_source_type="camera")
        service._state = SystemState.PAUSED
        service._pause_event.set()
        service._pump_control_enabled = True
        service._pump_state.comm_established = True

        service.resume()

        self.assertEqual(service._state, SystemState.INITIALIZED)
        self.assertTrue(service._pump_control_enabled)
        self.assertFalse(service._pump_state.running)
        self.assertEqual(pump.calls, [])

    def test_start_invalidated_by_stop_rolls_back_without_resurrecting_running(self) -> None:
        entered = threading.Event()
        release = threading.Event()

        class BlockingAdapter:
            def start(self):
                entered.set()
                release.wait(timeout=2.0)

            def stop(self):
                pass

        pump = _PumpStub()
        service = OrchestratorService(
            vision_service=SimpleNamespace(),
            vision_adapter=BlockingAdapter(),
            pump_service=pump,
        )
        service._cfg = SystemConfig(
            50.0,
            1.0,
            "camera",
            "",
            50.0,
            20.0,
            500,
            calibration=_calibration(),
        )
        service._state = SystemState.INITIALIZED
        service._pump_control_enabled = True
        service._pump_state.connected = True
        service._pump_state.comm_established = True
        _authorize_generation_pid(service)

        start_errors: list[BaseException] = []

        def start_task():
            try:
                service.start()
            except BaseException as exc:
                start_errors.append(exc)
        start_thread = threading.Thread(target=start_task)
        start_thread.start()
        self.assertTrue(entered.wait(timeout=1.0))

        service.stop()
        release.set()
        start_thread.join(timeout=2.0)

        self.assertFalse(start_thread.is_alive())
        self.assertTrue(start_errors)
        self.assertEqual(service._state, SystemState.STOPPED)
        self.assertNotEqual(service._state, SystemState.RUNNING)
        self.assertFalse(service._pump_state.running)
        self.assertIn("stop", pump.calls)

    def test_flow_retry_is_invalidated_by_pause_without_holding_orchestration_lock(self) -> None:
        entered = threading.Event()
        release = threading.Event()
        updates: list[int] = []

        class BlockingRetryPump(_PumpStub):
            def update_flow_while_running(self, _q1, _q2):
                updates.append(1)
                entered.set()
                release.wait(timeout=2.0)
                return FlowUpdateResult(
                    ok=False,
                    q1_ok=False,
                    q2_ok=False,
                    still_running=True,
                    reason="transient update failure",
                )

        pump = BlockingRetryPump()
        service = OrchestratorService(
            vision_service=SimpleNamespace(),
            vision_adapter=SimpleNamespace(stop=lambda: None),
            pump_service=pump,
        )
        service._cfg = SimpleNamespace(video_source_type="camera")
        service._state = SystemState.RUNNING
        service._pump_control_enabled = True
        generation = service._lifecycle_generation

        result: list[object] = []
        update_thread = threading.Thread(
            target=lambda: result.append(service._update_flow_with_lifecycle_guard(50.0, 20.0, generation))
        )
        update_thread.start()
        self.assertTrue(entered.wait(timeout=1.0))
        service.pause()
        release.set()
        update_thread.join(timeout=2.0)

        self.assertFalse(update_thread.is_alive())
        self.assertIsNone(result[0])
        self.assertEqual(len(updates), 1)
        self.assertEqual(service._state, SystemState.PAUSED)

    def test_pause_stop_exception_disables_control_and_enters_error(self) -> None:
        class RaisingStopPump(_PumpStub):
            def stop_system_and_verify(self):
                self.calls.append("stop")
                raise RuntimeError("serial stop timeout")

        pump = RaisingStopPump()
        service = OrchestratorService(
            vision_service=SimpleNamespace(),
            vision_adapter=SimpleNamespace(stop=lambda: None),
            pump_service=pump,
        )
        service._cfg = SimpleNamespace(video_source_type="camera")
        service._state = SystemState.RUNNING
        service._pump_control_enabled = True
        service._pump_state.running = True

        with self.assertRaises(RuntimeError):
            service.pause()

        self.assertEqual(service._state, SystemState.ERROR)
        self.assertFalse(service._pump_control_enabled)
        self.assertTrue(service._stop_event.is_set())
        self.assertTrue(service._pump_state.running)
        self.assertIn("serial stop timeout", service._pump_state.last_error)

    def test_stop_after_resume_never_publishes_running(self) -> None:
        pump = _PumpStub()
        service = OrchestratorService(
            vision_service=SimpleNamespace(),
            vision_adapter=SimpleNamespace(stop=lambda: None),
            pump_service=pump,
        )
        service._cfg = SimpleNamespace(video_source_type="camera")
        service._state = SystemState.PAUSED
        service._pause_event.set()
        service._pump_control_enabled = True
        service._pump_state.connected = True
        service._pump_state.comm_established = True

        service.resume()
        self.assertEqual(service._state, SystemState.INITIALIZED)
        self.assertNotIn("start:[1, 2]", pump.calls)
        service.stop()

        self.assertEqual(service._state, SystemState.STOPPED)
        self.assertFalse(service._pump_state.running)
        self.assertNotEqual(service._state, SystemState.RUNNING)
        self.assertIn("stop", pump.calls)

    def test_partial_flow_update_stops_and_enters_error(self) -> None:
        pump = _PumpStub()
        pump.read_run_state = lambda: PumpOperationResult(
            ok=True,
            parsed_reply=RunState(0x03, 0x03, True, [True, True]),
        )
        pump.are_required_channels_running = lambda _channels, _state: (True, "ok")
        pump.get_current_q_state = lambda: (50.0, 20.0)
        pump.update_flow_while_running = lambda _q1, _q2: FlowUpdateResult(
            ok=False,
            q1_ok=True,
            q2_ok=False,
            still_running=True,
            reason="CH2 readback failed",
        )
        service = OrchestratorService(vision_service=SimpleNamespace(), pump_service=pump)
        service._cfg = SystemConfig(55.0, 1.0, "camera", "", 50.0, 20.0, 500)
        service._state = SystemState.RUNNING
        service._pump_control_enabled = True
        service._pump_state.comm_established = True
        service._pump_state.q1 = 50.0
        service._pump_state.q2 = 20.0
        token = service._safety.begin_session()
        service._safety.arm(token, heartbeat_timeout_s=5.0)
        service._run_token = token
        service._read_recognition = lambda: SimpleNamespace(
            control_period_id=1,
            frame_id=1,
            timestamp=__import__("time").time(),
            valid_for_control=True,
            reason="",
            control_reason="",
            frame_avg_diameter=50.0,
            avg_diameter=50.0,
            frame_droplet_count=1,
            frame_diameter_cv=0.0,
            frame_diameter_std=0.0,
            pixel_to_micron=1.0,
            measurement_sample_start=__import__("time").monotonic()-2,
            measurement_sample_end=__import__("time").monotonic()-1,
            scale_source="calibration_file",
            session_id=token.session_id,
            run_generation=token.generation,
            capture_monotonic=0.0,
        )
        service.disturbance_service = SimpleNamespace(
            build_and_submit_sample=lambda **_kwargs: SimpleNamespace(pump_response_delay_ms=0.0),
            predict=lambda _sample: None,
        )
        service._pid_controller.update_input = lambda _input: PIDCommand(
            q1=49.0,
            q2=20.0,
            diameter_error=1.0,
            adjustment=0.1,
            freeze_feedback=False,
            suggested_stop=False,
            reason="",
        )

        service.run_control_step()

        self.assertEqual(service._state, SystemState.ERROR)
        self.assertFalse(service._pump_control_enabled)
        self.assertFalse(service._pump_state.running)
        self.assertIn("stop", pump.calls)

    def test_flow_update_extends_watchdog_for_verified_serial_transaction(self) -> None:
        pump = _PumpStub()
        pump.update_flow_while_running = lambda _q1, _q2: FlowUpdateResult(
            ok=True,
            q1_ok=True,
            q2_ok=True,
            still_running=True,
        )
        service = OrchestratorService(vision_service=SimpleNamespace(), pump_service=pump)
        service._cfg = SimpleNamespace(control_interval_ms=1500, video_source_type="camera")
        service._state = SystemState.RUNNING
        service._pump_control_enabled = True
        heartbeat_timeouts: list[float] = []
        service._safety = SimpleNamespace(
            heartbeat=lambda _token, *, timeout_s: heartbeat_timeouts.append(timeout_s) or True,
        )
        token = object()
        service._run_token = token

        result = service._update_flow_with_lifecycle_guard(98.0, 11.0, service._lifecycle_generation)

        self.assertIsNotNone(result)
        self.assertEqual(heartbeat_timeouts, [15.0])

    def test_pause_invalidates_inflight_automatic_recovery(self) -> None:
        pump = _PumpStub()
        service = OrchestratorService(
            vision_service=SimpleNamespace(),
            vision_adapter=SimpleNamespace(stop=lambda: None),
            pump_service=pump,
        )
        service._cfg = SimpleNamespace(video_source_type="camera")
        service._state = SystemState.RUNNING
        service._pump_control_enabled = True
        service._pump_state.comm_established = True

        recovered, reason = service._try_resume_infusion("test")
        self.assertFalse(recovered)
        self.assertIn("disabled", reason)
        service.pause()

        self.assertEqual(service._state, SystemState.PAUSED)
        self.assertFalse(service._pump_state.running)
        self.assertNotIn("start:[1, 2]", pump.calls)

    def test_stop_invalidates_inflight_automatic_recovery(self) -> None:
        pump = _PumpStub()
        service = OrchestratorService(
            vision_service=SimpleNamespace(),
            vision_adapter=SimpleNamespace(stop=lambda: None),
            pump_service=pump,
        )
        service._cfg = SimpleNamespace(video_source_type="camera")
        service._state = SystemState.RUNNING
        service._pump_control_enabled = True
        service._pump_state.comm_established = True

        recovery_result = service._try_resume_infusion("test")
        service.stop()

        self.assertEqual(service._state, SystemState.STOPPED)
        self.assertFalse(recovery_result[0])
        self.assertFalse(service._pump_state.running)
        self.assertNotIn("start:[1, 2]", pump.calls)

    def test_start_failure_rolls_back_adapter_recorder_and_pump(self) -> None:
        pump = _PumpStub(start_ok=False)
        adapter = SimpleNamespace(start=lambda: None, stop=lambda: setattr(adapter, "stopped", True), stopped=False)
        service = OrchestratorService(vision_service=SimpleNamespace(), vision_adapter=adapter, pump_service=pump)
        service._cfg = SystemConfig(
            target_diameter=50.0,
            pixel_to_micron=1.0,
            video_source_type="camera",
            video_source="",
            initial_q1=50.0,
            initial_q2=20.0,
            control_interval_ms=500,
            calibration=_calibration(),
        )
        service._state = SystemState.INITIALIZED
        service._pump_control_enabled = True
        service._pump_state.connected = True
        service._pump_state.comm_established = True
        _authorize_generation_pid(service)

        with self.assertRaises(RuntimeError):
            service.start()

        self.assertTrue(adapter.stopped)
        self.assertIn("stop", pump.calls)
        self.assertFalse(service._pump_control_enabled)
        self.assertFalse(service._pid_data_recorder.status()["active"])
        self.assertFalse(service._pid_data_recorder.has_unsaved_data())

    def test_complete_test_writes_starts_and_stops_in_order(self) -> None:
        service = OrchestratorService(vision_service=SimpleNamespace(), pump_service=_PumpStub())
        self.addCleanup(service._safety.shutdown)
        self.addCleanup(service.close_background_services)

        def apply_params(q1: float, q2: float) -> PumpOperationResult:
            service.pump_service.calls.append(f"write:{q1}:{q2}")
            return PumpOperationResult(ok=True, verified=True)

        service._apply_init_flow_rates = apply_params
        result = service.run_pump_interaction_test(
            port="COM3", address=1, baudrate=1200, parity="N", q1=50.0, q2=20.0
        )

        self.assertTrue(result["ok"])
        self.assertEqual(
            service.pump_service.calls,
            ["disconnect", "connect", "write:50.0:20.0", "start:[1, 2]", "stop"],
        )
        self.assertTrue(all(step["ok"] for step in result["steps"]))


if __name__ == "__main__":
    unittest.main()
