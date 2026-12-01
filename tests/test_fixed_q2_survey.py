from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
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


def diagnostic_plan():
    return dict(private_context_key="test", capture_plan=dict(diagnostic_burst_s=1.), flow_plan=dict(
        baseline_q1_ul_min=60., baseline_q2_ul_min=20., steps=[], transaction_budget_s=30.,
        max_step_ul_min=10., q1_allowed_range_ul_min=[40., 70.], q2_allowed_range_ul_min=[10., 30.],
        max_cumulative_delivery_each_ul=600., usable_confirmed_ul=dict(oil=1000., water=1000.)),
        identification_stages=[dict(label=kind, stage_kind=kind, q1_ul_min=q1, q2_ul_min=20., duration_s=180.)
                               for kind, q1 in [("reference", 60.), ("adaptation", 50.)]])


def test_diagnostic_plan_validates_descending_step_and_apparatus_limit(monkeypatch):
    monkeypatch.setattr(survey.live, "validate_session_plan", lambda _: [])
    plan = diagnostic_plan()
    assert not survey.validate(plan)
    plan['flow_plan']['max_step_ul_min'] = 9.
    assert any('step limit' in error for error in survey.validate(plan))
    del plan['capture_plan']['diagnostic_burst_s']
    assert any('ascend' in error for error in survey.validate(plan))


@pytest.mark.parametrize('flows,cap,accepted', [
    ([55.], 230., True),
    ([55., 60.], 400., False),
    ([75.], 350., False),
    ([55.], 220., False),
])
def test_interior_point_requires_single_observation_within_limits(monkeypatch, flows, cap, accepted):
    monkeypatch.setattr(survey.live, 'validate_session_plan', lambda _: [])
    plan = diagnostic_plan()
    plan['capture_plan'] = {}
    plan.update(interior_point=True, capture_intent='online_identification')
    plan['flow_plan'].update(baseline_q1_ul_min=flows[0], max_cumulative_delivery_each_ul=cap)
    plan['identification_stages'] = [dict(label=f'node_{i}', q1_ul_min=q1, q2_ul_min=20., duration_s=180.)
                                    for i, q1 in enumerate(flows)]
    assert (not survey.validate(plan)) is accepted


def test_diagnostic_burst_persists_consecutive_frames_with_decimated_observer(tmp_path):
    recorder = survey.OnlineSurveyRecorder(directory=tmp_path, interval_s=1., walls=[],
                                            diagnostic_bursts=survey.diagnostic_bursts(diagnostic_plan()))
    received = []
    recorder.observer = SimpleNamespace(submit=lambda frame: received.append(frame.hardware_frame_id),
                                        close=lambda: None, check=lambda: None)
    image = np.arange(36, dtype=np.uint8).reshape(6, 6)
    recorder.prepare(SimpleNamespace(image=image))
    recorder.set_phase('adaptation', 5.)
    for i in range(14):
        recorder.submit(SimpleNamespace(image=image, host_monotonic_timestamp=5.90 + i / 100.,
                                         hardware_frame_id=i + 1))
    recorder.close()

    rows = [json.loads(line) for line in (tmp_path / 'frame_manifest.ndjson').read_text().splitlines()]
    assert [row['hardware_frame_id'] for row in rows if row['burst']] == list(range(1, 11))
    assert received == [1, 6, 11]
    assert all((tmp_path / row['image']).is_file() for row in rows)
    assert recorder.full_rate('reference', 174.) and not recorder.full_rate('reference', 175.)


@pytest.mark.parametrize('stable_reference', [False, True])
def test_diagnostic_step_requires_stable_reference_before_actuating(tmp_path, monkeypatch, stable_reference):
    now = [1.]
    actual = [60., 20.]
    updates = []
    periods = [dict(index=i, epoch=1, complete=True, invalid_fraction=0., mean_um=72., mean_length_px=65.,
                    q1=60., q2=20., cv_percent=1., valid_frames=5, frames=5)
               for i in range(6 if stable_reference else 0)]

    def update(q1, q2):
        assert stable_reference and not periods
        updates.append((q1, q2))
        actual[:] = [q1, q2]
        return SimpleNamespace(ok=True, still_running=True, stop_verified_before_write=True, restart_verified=True,
                               restart_call_started_monotonic=now[0] + 2., readback_completed_monotonic=now[0] + 4.)

    pump = SimpleNamespace(get_current_q_state=lambda: tuple(actual), update_flow_while_running=update)
    observer = SimpleNamespace(periods=lambda: list(periods), suspend_feedback=periods.clear,
                               set_workpoint=lambda *_: None)
    sink = SimpleNamespace(observer=observer, set_phase=lambda *_: None)
    session = FixedQ2SurveySession(plan=diagnostic_plan(), pump=pump, camera=object(), locks=[], sink=sink,
                                  output_dir=tmp_path, log=lambda _: None, clock=lambda: now[0])
    session._geometry_registered = True
    monkeypatch.setattr(session, '_require_measurement_readiness', lambda: None)
    monkeypatch.setattr(session, '_check_geometry', lambda: None)
    monkeypatch.setattr(survey.ResponseSession, '_record', lambda self, event: None)
    monkeypatch.setattr(session, '_record_command', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(session, '_wait_segment', lambda seconds: now.__setitem__(0, now[0] + seconds))
    if stable_reference:
        session._run_segments()
        assert updates == [(50., 20.)]
        timing = session.segment_records[-1]['pump_transaction_monotonic']
        assert timing['readback_completed_monotonic'] - timing['restart_call_started_monotonic'] == 2.
    else:
        with pytest.raises(survey.CaptureLifecycleError, match='six stable reference windows'):
            session._run_segments()
        assert not updates
    assert json.loads((tmp_path / 'step_reference_gate.json').read_text())['qualified'] == stable_reference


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
