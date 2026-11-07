from __future__ import annotations
import threading
import numpy as np
from backend.optimization import BayesianOptimizationConfig, OptimizationObservation, SafeBayesianOptimizer
from backend.orchestrator.models import SystemConfig
from backend.orchestrator.service import OrchestratorService
from backend.orchestrator.target_workflow import target_workflow_status
from backend.pid_control.config import PIDConfig
from backend.pid_control.mpc import DiameterMPCController
from test_mpc_controller import record, measurement


def test_mock_bo_identification_mpc_route_never_promotes_unvalidated_model():
    cfg=BayesianOptimizationConfig(target_diameter_um=62.,q1_min=40.,q1_max=60.,q2_min=10.,q2_max=25.,
        measured_response_delay_ms=1000.,settling_time_ms=2000.,response_delay_source='synthetic_fixture')
    optimizer=SafeBayesianOptimizer(cfg,initial_point=(50.,20.))
    for _ in range(3):
        c=optimizer.ask()
        optimizer.tell(OptimizationObservation(c.candidate_id,c.q1,c.q2,62.,10.,2.,10,
            period_count=3,diameter_standard_error_um=0.))
    assert optimizer.status().completed
    svc=object.__new__(OrchestratorService);svc._lock=threading.RLock();svc._optimizer=optimizer
    svc._cfg=SystemConfig(62.,1.,'file','mock',50.,20.,10000);svc._plant_calibration=None
    plan=svc.get_target_workflow_status()
    assert plan['stage']=='identification_required' and plan['baseline_q1']==50.
    assert plan['require_mpc_validation'] and not plan['hardware_started']
    svc._plant_calibration=record(validated_for_mpc=False)
    assert svc.get_target_workflow_status()['stage']=='identification_required'
    svc._plant_calibration=record()
    assert svc.get_target_workflow_status()['stage']=='mpc_model_ready'
    svc._cfg.feedback_controller='MPC'
    assert svc.get_target_workflow_status()['stage']=='mpc_configured'
    ctl=DiameterMPCController(PIDConfig(control_mode='MPC'),svc._plant_calibration,7.5)
    q=np.array([50.,20.]);y=60.
    for frame in range(1,21):
        cmd=ctl.update_input(measurement(frame_id=frame,current_q1=q[0],current_q2=q[1],current_diameter_um=y))
        assert not cmd.freeze_feedback
        q=np.array([cmd.q1,cmd.q2]);y+=.7*(ctl.steady_diameter(q)-y)
    assert abs(y-62.)<.5


def test_best_point_or_old_target_cannot_authorize_identification():
    best={'q1':50.,'q2':20.}
    for bo in [{'completed':False,'best_operating_point':best,'target_diameter_um':72.},
               {'completed':True,'confirmed_operating_point':best,'target_diameter_um':75.}]:
        assert target_workflow_status(72.,bo,None,'PID')['stage']=='search_required'


def confirmed_service():
    from types import SimpleNamespace
    from backend.orchestrator.state import SystemState
    svc=object.__new__(OrchestratorService);svc._lock=threading.RLock()
    svc._state=SystemState.STABILIZING;svc._cfg=SystemConfig(62.,1.,'file','mock',50.,20.,10000)
    bo=SafeBayesianOptimizer(BayesianOptimizationConfig(target_diameter_um=62.,q1_min=40.,q1_max=60.,q2_min=10.,q2_max=25.,
        measured_response_delay_ms=1000.,settling_time_ms=2000.,response_delay_source='synthetic_fixture'),initial_point=(50.,20.))
    for _ in range(3):
        c=bo.ask();bo.tell(OptimizationObservation(c.candidate_id,c.q1,c.q2,62.,10.,2.,10,period_count=3,diameter_standard_error_um=0.))
    svc._optimizer=bo;svc._plant_calibration=None
    svc._safety=SimpleNamespace(snapshot=lambda:SimpleNamespace(stop_verified=svc._state==SystemState.STOPPED))
    return svc


def test_identification_preparation_checks_silent_stop_failure_and_target_change():
    import pytest
    from backend.orchestrator.state import SystemState
    svc=confirmed_service();svc.stop=lambda:setattr(svc,'_state',SystemState.ERROR)
    with pytest.raises(RuntimeError,match='not verified'):svc.prepare_bo_identification()
    svc=confirmed_service()
    def stale():
        svc._state=SystemState.STOPPED;svc._cfg.target_diameter=75.
    svc.stop=stale
    with pytest.raises(RuntimeError,match='changed while stopping'):svc.prepare_bo_identification()


def test_identification_preparation_returns_only_verified_stop():
    from backend.orchestrator.state import SystemState
    svc=confirmed_service();svc.stop=lambda:setattr(svc,'_state',SystemState.STOPPED)
    plan=svc.prepare_bo_identification()
    assert plan['stop_verified'] and plan['baseline_q1']==50.


def test_qualified_model_outside_confirmed_point_requires_local_identification():
    bo=dict(completed=True,target_diameter_um=62.,confirmed_operating_point=dict(q1=70.,q2=20.))
    plan=target_workflow_status(62.,bo,record(),'MPC')
    assert plan['stage']=='identification_required'
    assert '不覆盖' in plan['reason']


def test_stopped_state_without_stop_readback_does_not_prepare_identification():
    import pytest
    from types import SimpleNamespace
    from backend.orchestrator.state import SystemState
    svc=confirmed_service();svc.stop=lambda:setattr(svc,'_state',SystemState.STOPPED)
    svc._safety=SimpleNamespace(snapshot=lambda:SimpleNamespace(stop_verified=False))
    with pytest.raises(RuntimeError,match='not verified'):svc.prepare_bo_identification()


def test_changed_confirmed_point_cannot_be_prepared_after_stop():
    import pytest
    from dataclasses import replace
    from backend.orchestrator.state import SystemState
    svc=confirmed_service()
    def changed():
        svc._state=SystemState.STOPPED
        svc._optimizer._confirmed_point=replace(svc._optimizer.status().confirmed_operating_point,q1=55.)
    svc.stop=changed
    with pytest.raises(RuntimeError,match='changed while stopping'):svc.prepare_bo_identification()
