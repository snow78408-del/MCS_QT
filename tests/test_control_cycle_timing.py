from __future__ import annotations

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from backend.orchestrator.cycle_timing import ControlCycleTiming, require_dispatch_time
from backend.orchestrator.mpc_target import MPCTargetTracker, TargetTrackingSettings
from backend.orchestrator.service import OrchestratorService
from backend.orchestrator.state import SystemState
from test_cycle_model_review import CycleModel
from test_online_model_review import make_observer
from test_online_historical_trial import transaction_session


def test_complete_cycle_reserves_every_phase_and_pump_readback():
    plan = ControlCycleTiming.for_period(10.)
    deadlines = plan.deadlines(100.)
    assert deadlines == dict(control_cycle_start=100., acquisition_deadline=101.,
        review_deadline=102.5, solve_deadline=103., actuation_deadline=109.5,
        control_cycle_deadline=110., pump_budget_s=6.5)
    require_dispatch_time(deadlines, 102.9)
    with pytest.raises(ValueError, match='Insufficient time'):
        require_dispatch_time(deadlines, 103.1)
    with pytest.raises(ValueError):
        ControlCycleTiming(10., 2., 3., 1., 5., 1.)


def test_sampling_stops_early_and_review_capacity_spans_original_window(tmp_path):
    clock = [100.]
    worker, image = make_observer(tmp_path, model=CycleModel(), clock=lambda: clock[0])
    worker.set_workpoint(50., 20., 100.)
    for i in range(30):
        worker._process(100. + i * .05, i + 1, image)
    assert len(worker._cycles[0]) == 20
    # Later frames still get candidates but cannot shift the measurement window.
    audit = worker._process(102., 31, image)
    assert audit['control_sample'] is False and len(worker._cycles[0]) == 20
    clock[0] = 101.
    rows, period = worker._review_cycle(*worker._take_closed_cycle())
    assert len(rows) == worker.maximum_review_frames == 5
    assert period['candidate_frames'] == 20 and period['reviewed_frames'] == 5
    assert period['source_start'] == 100. and period['source_end'] == 100.95
    assert period['window_end'] == 101. and period['complete']
    assert period['review_completed_monotonic'] < period['solve_deadline'] < period['control_cycle_deadline']


@pytest.mark.parametrize('late', [False, True])
def test_desktop_cycle_withholds_overdue_measurements_before_solver(monkeypatch, late):
    import backend.orchestrator.service as module

    clock = [100.]
    monkeypatch.setattr(module.time, 'monotonic', lambda: clock[0])
    service = object.__new__(OrchestratorService)
    service._cfg = SimpleNamespace(control_capture_frames=5, control_analysis_frames=5)
    service._lock = threading.RLock()
    service._stop_event = threading.Event()
    service._pause_event = threading.Event()
    service._lifecycle_generation = 1
    service._state = SystemState.RUNNING
    service._safety = SimpleNamespace(heartbeat=lambda *a, **kw: True)
    service._log = lambda message: None
    called = []

    def wait(*args, **kwargs):
        clock[0] = 104.1 if late else 102.5
        return SimpleNamespace(control_batch_id=1, valid_for_control=True)

    def control():
        called.append('solve')
        clock[0] += .1
        require_dispatch_time(service._active_control_cycle, clock[0])
        called.append('pump_readback')
        service._active_control_cycle['actuation_on_time'] = True
        service._active_control_cycle['pump_started_monotonic'] = clock[0]
        clock[0] += 2.

    service.vision_service = SimpleNamespace(request_control_batch=lambda *a: 1,
        wait_for_control_batch=wait, configure_control_cycle=lambda row: called.append(row),
        cancel_control_batch=lambda: called.append('cancel'))
    service.run_control_step = control
    service._run_frame_control_cycle(object(), 1, 10.)
    assert called[0]['control_cycle_deadline'] == 110.
    assert service._last_control_cycle['complete'] is (not late)
    assert ('solve' in called) is (not late)


def test_real_transaction_entry_rejects_late_dispatch_without_hardware_call(transaction_session):
    from tools.run_live_historical_mpc_trial import CaptureLifecycleError

    session, clock = transaction_session
    clock[0] = 16.
    session.pump.update_flow_while_running = lambda *args: pytest.fail('Late command reached the pump')
    evidence = dict(source_period=ControlCycleTiming.for_period(10.).deadlines(10.))
    with pytest.raises(CaptureLifecycleError, match='Insufficient time'):
        session._apply_mpc_transaction(object(), (50., 20.), (51., 20.), evidence)
    assert evidence['cycle_complete'] is False and session.transactions == 0


@pytest.mark.parametrize('duration', [2., 8.])
def test_transaction_acknowledgement_is_required_within_its_deadline(transaction_session, duration):
    from tools.run_live_historical_mpc_trial import CaptureLifecycleError

    session, clock = transaction_session
    clock[0] = 12.

    def update(*q):
        clock[0] += duration
        return SimpleNamespace(ok=True, reason='', verified_q1=q[0], verified_q2=q[1])

    session.pump.update_flow_while_running = update
    evidence = dict(source_period=ControlCycleTiming.for_period(10.).deadlines(10.))
    if duration == 2.:
        session._apply_mpc_transaction(object(), (50., 20.), (51., 20.), evidence)
        assert evidence['cycle_complete']
    else:
        with pytest.raises(CaptureLifecycleError, match='actuation deadline'):
            session._apply_mpc_transaction(object(), (50., 20.), (51., 20.), evidence)
        assert evidence['cycle_complete'] is False
    assert evidence['transaction_committed'] and session.transactions == 1


@pytest.mark.parametrize('missing', [False, True])
def test_target_tracking_accepts_complete_sampled_windows_and_retains_missing_slots(missing):
    tracker = MPCTargetTracker(72.5, 75., 100., TargetTrackingSettings(hold_s=60.))
    tracker.record_transaction('offline-pump', 100., (60., 22.), (61., 22.))
    for i in range(12):
        start = 100. + i * 10.
        period = dict(window_start=start, window_end=start+1., source_start=start+.01,
            source_end=start+.9, mean_um=72.5, cv_percent=2., invalid_fraction=0., valid_frames=3,
            max_source_gap_s=.4, complete=True, q1=61., q2=22., **ControlCycleTiming.for_period(10.).deadlines(start))
        if missing and i == 7:
            period.update(mean_um=None, complete=False)
        tracker.observe(period, now=start+2.5)
    assert tracker.phase == ('tracking' if missing else 'succeeded') and tracker.active_arrival_proven
    assert tracker.last_hold['observed_window_s'] == (5. if missing else 6.)
    assert tracker.last_hold['valid_windows'] == (5 if missing else 6)
    assert tracker.last_hold['observation_scope'] == 'periodically_sampled_control_cycles'


def test_sampled_windows_reach_existing_private_model_baseline_validation():
    from backend.pid_control.settled_response import _window
    from tools.run_live_historical_mpc_trial import qualify

    periods = []
    for i in range(6):
        start = 100. + i * 10.
        periods.append(dict(index=i, epoch=1, q1=60., q2=22., window_start=start, window_end=start+1.,
            source_start=start+.01, source_end=start+.9, complete=True, mean_um=72.5,
            cv_percent=2., invalid_fraction=0., valid_frames=3, max_source_gap_s=.4, mean_length_px=60.,
            **ControlCycleTiming.for_period(10.).deadlines(start)))
    window = qualify(periods)
    values, _ = _window(window, (60., 22.))
    np.testing.assert_allclose(values, [72.5] * 6)
    periods[2]['source_end'] -= 1.
    with pytest.raises(ValueError, match='incomplete'):
        _window(window, (60., 22.))


def test_desktop_hardware_boundary_enforces_pump_reserve(monkeypatch):
    import backend.orchestrator.service as module

    service = OrchestratorService()
    service._cfg = SimpleNamespace(control_interval_ms=10000)
    service._state = SystemState.RUNNING
    service._lifecycle_generation = 1
    service._run_token = None
    service._active_control_cycle = ControlCycleTiming.for_period(10.).deadlines(100.)
    service._log = lambda message: None
    service._log_command_event = lambda *a, **kw: None
    service.pump_service = SimpleNamespace(update_flow_while_running=lambda *args: pytest.fail('Late hardware dispatch'))
    monkeypatch.setattr(module.time, 'monotonic', lambda: 106.)
    with pytest.raises(ValueError, match='Insufficient time'):
        service._execute_flow_with_lifecycle_guard(50., 20., 1, 1)
    assert service._active_control_cycle['actuation_on_time'] is False
