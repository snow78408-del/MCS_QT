from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.pump_hardware.models import PumpOperationResult, RunState
from backend.pump_hardware.service import PumpHardwareService
from tools.run_fixed_q2_survey import FixedQ2SurveySession
from tools import run_fixed_q2_survey as survey


@pytest.mark.parametrize("flows,cap,accepted", [
    ((60, 70, 80), 900., True), ((60, 70, 80), 880., False),
    ((100, 110), 900., True), ((100, 110), 890., False),
])
def test_group_budget_includes_each_stage_transaction_and_stop(monkeypatch, flows, cap, accepted):
    monkeypatch.setattr(survey.live, "validate_session_plan", lambda plan: [])
    plan = dict(private_context_key="test", flow_plan=dict(
        baseline_q1_ul_min=float(flows[0]), baseline_q2_ul_min=20., steps=[],
        max_cumulative_delivery_each_ul=cap, usable_confirmed_ul=dict(oil=1000., water=1000.)),
        identification_stages=[dict(q1_ul_min=float(q), q2_ul_min=20., duration_s=180.)
                               for q in flows])
    assert (not survey.validate(plan)) is accepted


def test_unrequested120_point_is_rejected(monkeypatch):
    monkeypatch.setattr(survey.live, "validate_session_plan", lambda plan: [])
    errors = survey.validate(dict(identification_stages=[dict(
        q1_ul_min=120., q2_ul_min=20., duration_s=180.)]))
    assert any("grid30..110" in error for error in errors)


@pytest.mark.parametrize("cap,accepted", [(800., True), (790., False)])
def test_bounded30_second_transaction_budget_with_remaining_liquid(monkeypatch, cap, accepted):
    monkeypatch.setattr(survey.live, "validate_session_plan", lambda plan: [])
    plan = dict(private_context_key="test", flow_plan=dict(
        baseline_q1_ul_min=100., baseline_q2_ul_min=20., steps=[], transaction_budget_s=30.,
        max_cumulative_delivery_each_ul=cap, usable_confirmed_ul=dict(oil=881., water=975.)),
        identification_stages=[dict(q1_ul_min=float(q), q2_ul_min=20., duration_s=180.) for q in (100, 110)])
    assert (not survey.validate(plan)) is accepted


@pytest.mark.parametrize("seconds,exceeds", [(29., False), (31., True)])
def test_initial_start_respects_the_planned_transaction_budget(monkeypatch, seconds, exceeds):
    now = [0.]
    session = object.__new__(FixedQ2SurveySession)
    session.plan = dict(flow_plan=dict(transaction_budget_s=30.))
    session._clock = lambda: now[0]
    monkeypatch.setattr(session, '_require_measurement_readiness', lambda: None)
    monkeypatch.setattr(survey.ResponseSession, "_start_infusion", lambda self: now.__setitem__(0, seconds))
    if exceeds:
        with pytest.raises(survey.CaptureLifecycleError, match="transaction budget"):
            session._start_infusion()
    else:
        session._start_infusion()


def test_first_group_has_three_complete_source_windows_and_verified_transitions(tmp_path):
    now = [0.]
    actual = [30., 20.]
    updates = []

    def update(q1, q2):
        updates.append((q1, q2))
        now[0] += 4.
        actual[:] = [q1, q2]
        return SimpleNamespace(ok=True, still_running=True, stop_verified_before_write=True,
                               restart_verified=True, readback_completed_monotonic=now[0])

    pump = SimpleNamespace(update_flow_while_running=update, get_current_q_state=lambda: tuple(actual))
    stages = [dict(label=f"Q1_{q}", q1_ul_min=float(q), q2_ul_min=20., duration_s=180.)
              for q in (30, 40, 50)]
    plan = dict(identification_stages=stages, flow_plan=dict(
        baseline_q1_ul_min=30., baseline_q2_ul_min=20., steps=[], max_cumulative_delivery_each_ul=900.))
    sink = SimpleNamespace(summary=lambda: {}, set_phase=lambda *args: None)
    session = FixedQ2SurveySession(plan=plan, pump=pump, camera=object(), locks=[], sink=sink,
                                  output_dir=tmp_path, log=lambda _: None, clock=lambda: now[0])
    session._geometry_registered = True
    session._require_measurement_readiness = lambda: None
    session._check_geometry = lambda: None
    session._delivery_last = 0.
    session._wait_segment = lambda seconds: now.__setitem__(0, now[0] + seconds)
    session._run_segments()
    assert updates == [(40., 20.), (50., 20.)]
    assert session.run_finished
    assert all(r["observation_finished_monotonic"] - r["observation_started_monotonic"] == 180.
               for r in session.segment_records)
    assert all(r["actual_q2"] == 20. for r in session.segment_records)


def test_30_over_20_reaches_existing_verified_pump_transaction(monkeypatch):
    service = PumpHardwareService()
    service.runtime_config.inter_channel_update_delay = 0.
    running = RunState(1, 3, True, [True, True, False, False])
    monkeypatch.setattr(service, "read_run_state", lambda: PumpOperationResult(ok=True, parsed_reply=running))
    monkeypatch.setattr(service, "stop_system_and_verify", lambda: PumpOperationResult(ok=True, verified=True))
    monkeypatch.setattr(service, "write_wsp_and_verify", lambda ch, p: PumpOperationResult(ok=True, parsed_reply=p, verified=True))
    monkeypatch.setattr(service, "start_infusion_and_verify", lambda channels: PumpOperationResult(ok=True, verified=True))
    result = service.update_flow_while_running(30., 20.)
    assert result.ok and result.stop_verified_before_write and result.restart_verified


@pytest.mark.parametrize("q1,q2", [(20., 20.), (19., 20.), (float("nan"), 20.), (30., 0.)])
def test_invalid_phase_flows_still_rejected_before_io(monkeypatch, q1, q2):
    service = PumpHardwareService()
    monkeypatch.setattr(service, "read_run_state", lambda: pytest.fail("invalid flow reached device"))
    assert not service.update_flow_while_running(q1, q2).ok
