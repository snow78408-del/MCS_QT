from __future__ import annotations

from backend.optimization import BayesianOptimizationConfig, OptimizationObservation, SafeBayesianOptimizer
from backend.orchestrator.state import SystemState
from backend.pid_control.mpc import DiameterMPCController
from test_mpc_integration import mpc_service


def test_confirmed_bo_hands_off_to_real_mpc_and_commits_mock_transaction(monkeypatch):
    service, clock, writes, rec = mpc_service(monkeypatch)
    config = BayesianOptimizationConfig(target_diameter_um=64., q1_min=40., q1_max=60.,
        q2_min=10., q2_max=25., measured_response_delay_ms=1000., settling_time_ms=2000.,
        response_delay_source="synthetic_test_only")
    optimizer = SafeBayesianOptimizer(config, initial_point=(50., 20.))
    for _ in range(config.confirmation_count):
        candidate = optimizer.ask()
        optimizer.tell(OptimizationObservation(candidate.candidate_id, candidate.q1, candidate.q2,
            64., 10., 2., 10, period_count=3, diameter_standard_error_um=0.))
    assert optimizer.status().completed
    service._optimizer = optimizer
    service._state = SystemState.STABILIZING
    service._optimization_review_required = False
    service._stabilizing_until_monotonic = 90.
    rec.frame_diameters = rec.raw_frame_diameters = [64.]*10
    rec.frame_diameter_cv = 2.
    service._run_stabilizing_step(rec=rec, now=1000., monotonic_now=100.)
    assert service._state == SystemState.RUNNING
    assert isinstance(service._pid_controller, DiameterMPCController)
    assert not writes  # Handoff itself does not resend flow.
    before = service._pid_controller
    rec.frame_id = rec.control_period_id = 2
    rec.frame_diameters = rec.raw_frame_diameters = [61.]*10
    rec.frame_avg_diameter = rec.avg_diameter = 61.
    for frame in range(2, 7):
        clock[0] = rec.capture_monotonic = 100.+10*frame
        rec.frame_id = rec.control_period_id = frame
        rec.measurement_window_start = rec.measurement_sample_start = clock[0]-10
        rec.measurement_window_end = clock[0]
        rec.measurement_sample_end = clock[0]-1
        service.run_control_step()
        if writes:
            break
        assert service._pid_controller is before
    assert len(writes) == 1, (service._state, service._control.reason)
    assert service._pid_controller is not before
    assert service._control.control_owner == "MPC"
    assert service._feedback_hold.completed_at == clock[0]
