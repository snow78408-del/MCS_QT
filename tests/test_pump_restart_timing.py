from __future__ import annotations

import pytest

from backend.pump_hardware.models import PumpOperationResult, RunState
from backend.pump_hardware.service import PumpHardwareService


@pytest.mark.parametrize("start_ok", [True, False])
def test_stop_write_restart_call_boundaries_are_recorded_without_physical_response_claims(monkeypatch, start_ok):
    service = PumpHardwareService()
    service.runtime_config.inter_channel_update_delay = 0.0
    service.runtime_config.q2_update_retry_interval = 0.0
    running = RunState(1, 0x03, True, [True, True, False, False])
    monkeypatch.setattr(service, "read_run_state", lambda: PumpOperationResult(ok=True, parsed_reply=running))
    monkeypatch.setattr(
        service, "_channel_params_with_flow", lambda ch, q: service._default_channel_params_for_q(ch, q)
    )
    monkeypatch.setattr(service, "stop_system_and_verify", lambda: PumpOperationResult(ok=True, verified=True))
    monkeypatch.setattr(
        service, "write_wsp_and_verify", lambda ch, p: PumpOperationResult(ok=True, parsed_reply=p, verified=True)
    )
    monkeypatch.setattr(
        service, "start_infusion_and_verify", lambda _: PumpOperationResult(ok=start_ok, verified=start_ok)
    )
    result = service.update_flow_while_running(60.0, 20.0)
    assert result.ok == start_ok
    assert (
        result.command_started_monotonic
        <= result.stop_call_started_monotonic
        <= result.stop_verified_monotonic
        <= result.parameters_verified_monotonic
        <= result.restart_call_started_monotonic
        <= result.readback_completed_monotonic
    )
    if start_ok:
        assert (
            result.restart_call_started_monotonic
            <= result.restart_verified_monotonic
            <= result.readback_completed_monotonic
        )
    else:
        assert result.restart_verified_monotonic is None and result.safe_stop_verified
    assert result.physical_response_started_monotonic is None
    assert result.physical_response_stable_monotonic is None
