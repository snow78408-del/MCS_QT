from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PySide6.QtGui import QCloseEvent

from backend.orchestrator.service import OrchestratorService
from backend.orchestrator.state import SystemState
from backend.pump_hardware.models import PumpConnectionState, PumpOperationResult, RunState
from frontend.qt_app import FrontendApp, PumpPage, QMessageBox


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("MCS_DATA_DIR", str(tmp_path))
    pump = SimpleNamespace(
        serial_config=SimpleNamespace(port="COM1", address=1, baudrate=1200, parity="E"),
        client=SimpleNamespace(connected_parity="E"),
        disconnect=Mock(),
        connect_and_probe=Mock(return_value=PumpConnectionState(comm_established=True)),
        read_rss=Mock(return_value=PumpOperationResult(ok=True)),
        read_rse=Mock(return_value=PumpOperationResult(ok=True)),
        read_rsp=Mock(return_value=PumpOperationResult(ok=True)),
        start_infusion_and_verify=Mock(return_value=PumpOperationResult(ok=True, verified=True)),
        stop_system_and_verify=Mock(return_value=PumpOperationResult(ok=True, verified=True)),
    )
    instance = OrchestratorService(vision_service=SimpleNamespace(stop=lambda: None), pump_service=pump)
    try:
        yield instance
    finally:
        instance._safety.shutdown()
        instance.close_background_services()


SERIAL_SETTINGS = dict(port="COM2", address=1, baudrate=1200, parity="E")


def test_pump_page_reads_through_public_orchestrator_interface():
    tasks = []
    reader = Mock(return_value={"recognized_as_pump": True})
    window = SimpleNamespace(
        values=lambda: dict(SERIAL_SETTINGS, q1=50., q2=20.), result=Mock(),
        app=SimpleNamespace(
            orchestrator=SimpleNamespace(read_pump_configuration=reader),
            task=lambda operation, success, failure: tasks.append(operation),
        ),
    )
    PumpPage.read_pump(window)
    assert len(tasks) == 1
    assert tasks[0]() == {"recognized_as_pump": True}
    reader.assert_called_once_with(**SERIAL_SETTINGS)


def test_pump_read_uses_read_only_protocol_and_releases_workflow(service):
    result = service.read_pump_configuration(**SERIAL_SETTINGS)

    assert result["recognized_as_pump"]
    assert result["connected_parity"] == "E"
    assert set(result["channels"]) == {"1", "2", "3", "4"}
    assert [call.args[0] for call in service.pump_service.read_rsp.call_args_list] == [1, 2, 3, 4]
    service.pump_service.start_infusion_and_verify.assert_not_called()
    service.pump_service.stop_system_and_verify.assert_not_called()
    assert not service._start_in_progress


def test_read_detects_running_pump_and_stop_works_before_system_configuration(service):
    service.pump_service.read_rse.return_value = PumpOperationResult(
        ok=True, parsed_reply=RunState(1, 0, True, [True, True, False, False]),
    )
    service.read_pump_configuration(**SERIAL_SETTINGS)
    assert service._pump_state.running
    service.pump_service.stop_system_and_verify.assert_not_called()

    service.stop()
    service.pump_service.stop_system_and_verify.assert_called()
    assert service.get_shutdown_status()["ready"]


@pytest.mark.parametrize("state", [
    SystemState.INITIALIZING, SystemState.CALIBRATING, SystemState.OPTIMIZING,
    SystemState.STABILIZING, SystemState.RUNNING, SystemState.STOPPING,
])
@pytest.mark.parametrize("method", ["read_pump_configuration", "run_pump_interaction_test"])
def test_pump_diagnostics_reject_active_state_before_mutating_device(service, state, method):
    service._state = state
    arguments = dict(SERIAL_SETTINGS)
    if method == "run_pump_interaction_test":
        arguments.update(q1=50., q2=20.)
    with pytest.raises(RuntimeError):
        getattr(service, method)(**arguments)

    assert service.pump_service.serial_config.port == "COM1"
    service.pump_service.disconnect.assert_not_called()
    service.pump_service.connect_and_probe.assert_not_called()


@pytest.mark.parametrize("flag", ["_start_in_progress", "_plant_calibration_in_progress"])
def test_pump_read_rejects_pending_workflow(service, flag):
    setattr(service, flag, True)
    with pytest.raises(RuntimeError):
        service.read_pump_configuration(**SERIAL_SETTINGS)
    service.pump_service.disconnect.assert_not_called()


@pytest.mark.parametrize("settings", [
    dict(port=""), dict(address=0), dict(address=32), dict(baudrate=0), dict(parity="X"),
])
def test_pump_read_rejects_invalid_serial_settings_before_io(service, settings):
    with pytest.raises(ValueError):
        service.read_pump_configuration(**(SERIAL_SETTINGS | settings))
    assert not service._start_in_progress
    service.pump_service.disconnect.assert_not_called()


def test_failed_pump_read_releases_workflow(service):
    service.pump_service.read_rsp.side_effect = OSError("simulated read timeout")
    with pytest.raises(OSError, match="timeout"):
        service.read_pump_configuration(**SERIAL_SETTINGS)
    assert not service._start_in_progress


def test_pump_read_excludes_start_and_discards_result_after_stop(service):
    entered, release = threading.Event(), threading.Event()
    errors = []

    def probe():
        entered.set()
        assert release.wait(3.)
        return PumpConnectionState(comm_established=True)

    def read():
        try:
            service.read_pump_configuration(**SERIAL_SETTINGS)
        except Exception as exc:
            errors.append(exc)

    service.pump_service.connect_and_probe.side_effect = probe
    worker = threading.Thread(target=read)
    worker.start()
    try:
        assert entered.wait(3.)
        with pytest.raises(RuntimeError, match="progress"):
            service.start()
        with pytest.raises(RuntimeError):
            service.read_pump_configuration(**SERIAL_SETTINGS)
        service.stop()
        assert not service.get_shutdown_status()["ready"]
    finally:
        release.set()
        worker.join(timeout=3.)
    assert not worker.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], RuntimeError)
    assert not service._start_in_progress
    assert service.get_shutdown_status()["ready"]


def test_interaction_cancelled_before_start_never_starts_pump(service, monkeypatch):
    def apply_flows(q1, q2):
        service.stop()
        return SimpleNamespace(ok=True)

    monkeypatch.setattr(service, "_apply_init_flow_rates", apply_flows)
    with pytest.raises(RuntimeError, match="取消"):
        service.run_pump_interaction_test(**SERIAL_SETTINGS, q1=50., q2=20.)
    service.pump_service.start_infusion_and_verify.assert_not_called()
    assert not service._start_in_progress


def test_interaction_cancelled_during_start_finishes_with_verified_stop(service, monkeypatch):
    monkeypatch.setattr(service, "_apply_init_flow_rates", lambda q1, q2: SimpleNamespace(ok=True))
    operations = []

    def stop():
        operations.append("stop")
        return PumpOperationResult(ok=True, verified=True)

    def start(channels):
        service.stop()
        assert not service.get_shutdown_status()["ready"]
        operations.append("late_start_reply")
        return PumpOperationResult(ok=True, verified=True)

    service.pump_service.stop_system_and_verify.side_effect = stop
    service.pump_service.start_infusion_and_verify.side_effect = start
    with pytest.raises(RuntimeError, match="变化"):
        service.run_pump_interaction_test(**SERIAL_SETTINGS, q1=50., q2=20.)
    assert operations[-2:] == ["late_start_reply", "stop"]
    assert service.get_shutdown_status()["ready"]


def test_failed_diagnostic_stop_latches_fault_before_configuration(service, monkeypatch):
    monkeypatch.setattr(service, "_apply_init_flow_rates", lambda q1, q2: SimpleNamespace(ok=True))
    service.pump_service.stop_system_and_verify.return_value = PumpOperationResult(ok=False, reason="timeout")
    result = service.run_pump_interaction_test(**SERIAL_SETTINGS, q1=50., q2=20.)

    assert not result["ok"]
    assert service._state == SystemState.ERROR
    assert service._pump_state.running
    assert not service._safety.snapshot().stop_verified
    assert not service.get_shutdown_status()["ready"]
    with pytest.raises(RuntimeError):
        service.read_pump_configuration(**SERIAL_SETTINGS)


@pytest.mark.parametrize("pending", ["_start_in_progress", "_plant_calibration_in_progress", "thread", "pump"])
def test_shutdown_waits_for_device_stop_and_worker_cleanup(service, pending):
    service.stop()
    assert service.get_shutdown_status()["ready"]
    if pending == "thread":
        service._loop_thread = SimpleNamespace(is_alive=lambda: True)
    elif pending == "pump":
        service._pump_state.running = True
    else:
        setattr(service, pending, True)
    status = service.get_shutdown_status()
    assert not status["ready"] and status["reasons"]


def test_shutdown_rejects_unverified_stop(service):
    service._cfg = SimpleNamespace(video_source_type="camera")
    service.pump_service.stop_system_and_verify.return_value = PumpOperationResult(ok=False, reason="timeout")
    service.stop()
    assert service._state == SystemState.ERROR
    assert not service.get_shutdown_status()["ready"]


def test_shutdown_rejects_failed_camera_cleanup(service):
    service.vision_adapter = SimpleNamespace(stop=Mock(side_effect=OSError("camera worker still active")))
    service.stop()
    assert service._state == SystemState.ERROR
    assert not service.get_shutdown_status()["ready"]


@pytest.mark.parametrize("scenario", ["verified", "unverified", "exception", "pending_worker"])
def test_window_close_requires_verified_shutdown(monkeypatch, scenario):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[1:]))
    orchestrator = SimpleNamespace(
        stop=Mock(side_effect=OSError("simulated stop failure") if scenario == "exception" else None),
        get_shutdown_status=Mock(return_value={
            "ready": scenario != "unverified", "reasons": ["stop unverified"] if scenario == "unverified" else [],
        }),
        has_unsaved_pid_session_data=Mock(return_value=False),
        close_background_services=Mock(),
    )
    window = SimpleNamespace(
        pages={}, orchestrator=orchestrator, current=None,
        workers={object()} if scenario == "pending_worker" else set(), runtime_logger=Mock(),
    )
    event = QCloseEvent()
    FrontendApp.closeEvent(window, event)

    assert event.isAccepted() == (scenario == "verified")
    assert bool(warnings) == (scenario != "verified")
    if scenario == "verified":
        orchestrator.close_background_services.assert_called_once()
    else:
        orchestrator.close_background_services.assert_not_called()
        orchestrator.has_unsaved_pid_session_data.assert_not_called()
