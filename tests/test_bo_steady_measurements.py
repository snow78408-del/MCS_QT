from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.optimization import BayesianOptimizationConfig, OptimizationObservation, SafeBayesianOptimizer
from backend.orchestrator.service import OrchestratorService


def config(**changes):
    values=dict(target_diameter_um=75.,q1_min=40.,q1_max=100.,q2_min=10.,q2_max=25.,
        measured_response_delay_ms=1000.,settling_time_ms=2000.,response_delay_source='test')
    values.update(changes)
    return BayesianOptimizationConfig(**values)


def test_defer_breaks_confirmation_without_training_on_transient():
    bo=SafeBayesianOptimizer(config(),initial_point=(50,20))
    p=bo.ask();bo.tell(OptimizationObservation(p.candidate_id,p.q1,p.q2,75.,10.,2.,10,
        period_count=3,diameter_standard_error_um=0.))
    assert bo.status().confirmation_count==1
    current=bo.ask();history=list(bo.status().objective_history)
    bo.defer_until_settled('transient drift')
    assert bo.ask()==current and bo.status().confirmation_count==0
    assert bo.status().objective_history==history
    assert not bo.status().failed


def test_service_does_not_learn_or_change_flow_until_period_means_settle():
    bo=SafeBayesianOptimizer(config(),initial_point=(50,20));p=bo.ask()
    service=object.__new__(OrchestratorService)
    service._optimizer=bo;service._optimization_candidate=p
    service._optimization_candidate_applied_monotonic=0.;service._optimization_candidate_period_id=0
    service._optimization_window_observations=[]
    service._pump_state=SimpleNamespace(q1_actual=50.,q2_actual=20.)
    service._optimization_snapshot=lambda *a:a;service._update_control_snapshot=lambda s:None
    service._log=lambda s:None
    next_points=[];service._apply_next_optimization_candidate=lambda *a:next_points.append(True)
    for period,value in enumerate([65.,70.,75.,75.2,75.1],1):
        rec=SimpleNamespace(control_period_id=period,raw_frame_diameters=[value]*10,frame_diameters=[value]*10,
            droplet_generation_rate_hz=10.,frame_diameter_cv=1.,valid_for_control=True,reason='',control_reason='',
            measurement_window_start=period*10.-5,measurement_sample_start=period*10.-5,
            measurement_sample_end=period*10.-1,measurement_window_end=period*10.)
        service._run_optimization_step(rec=rec,current_diameter_um=value,generation=0,token=None,
            now=period*10.,monotonic_now=period*10.)
        if period<5:
            assert not bo.status().objective_history and not next_points
            assert service._optimization_candidate_applied_monotonic==0.
    assert len(bo.status().objective_history)==1 and len(next_points)==1
    assert bo.status().last_observation['minimum_period_diameter_um']==75.


@pytest.mark.parametrize('value',[0.,-1.,float('nan'),True])
def test_invalid_drift_threshold_rejected(value):
    with pytest.raises(ValueError):config(maximum_settled_drift_um=value)


def test_candidate_wait_origin_is_after_verified_flow_transaction(monkeypatch):
    from test_feedback_hold import make_service
    service,clock,_,rec=make_service(monkeypatch)
    bo=SafeBayesianOptimizer(config(),initial_point=(50.,20.))
    service._apply_optimizer_flow=lambda *a:clock.__setitem__(0,104.)
    service._apply_next_optimization_candidate(bo,0,None,1000.,100.,rec)
    assert service._optimization_candidate_applied_monotonic==104.


@pytest.mark.parametrize('timing',[(1.,1.,9.,10.),(3.,1.,9.,10.),(None,None,None,None)])
def test_mixed_or_unknown_source_time_does_not_train_bo(timing):
    bo=SafeBayesianOptimizer(config(),initial_point=(50.,20.));point=bo.ask()
    service=object.__new__(OrchestratorService);service._optimizer=bo;service._optimization_candidate=point
    service._optimization_candidate_applied_monotonic=0.;service._optimization_candidate_period_id=0
    service._optimization_window_observations=[];service._optimization_snapshot=lambda *a:a
    snapshots=[];service._update_control_snapshot=snapshots.append
    rec=SimpleNamespace(control_period_id=1,**dict(zip(
        ['measurement_window_start','measurement_sample_start','measurement_sample_end','measurement_window_end'],timing)))
    service._run_optimization_step(rec=rec,current_diameter_um=75.,generation=0,token=None,now=10.,monotonic_now=10.)
    assert not bo.status().objective_history and not service._optimization_window_observations
    assert bo.ask()==point and snapshots


def test_stationary_bounded_fluctuation_can_be_learned_without_being_confirmed():
    bo=SafeBayesianOptimizer(config(),initial_point=(50,20));p=bo.ask()
    service=object.__new__(OrchestratorService);service._optimizer=bo;service._optimization_candidate=p
    service._optimization_candidate_applied_monotonic=0.;service._optimization_candidate_period_id=0
    service._optimization_window_observations=[];service._pump_state=SimpleNamespace(q1_actual=50.,q2_actual=20.)
    service._optimization_snapshot=lambda *a:a;service._update_control_snapshot=lambda s:None
    service._log=lambda s:None;service._apply_next_optimization_candidate=lambda *a:None
    for period,value in enumerate([73.,77.,73.],1):
        rec=SimpleNamespace(control_period_id=period,raw_frame_diameters=[value]*10,frame_diameters=[value]*10,
            droplet_generation_rate_hz=10.,frame_diameter_cv=1.,valid_for_control=True,reason='',control_reason='',
            measurement_window_start=period*10.-5,measurement_sample_start=period*10.-5,
            measurement_sample_end=period*10.-1,measurement_window_end=period*10.)
        service._run_optimization_step(rec=rec,current_diameter_um=value,generation=0,token=None,
            now=period*10.,monotonic_now=period*10.)
    assert len(bo.status().objective_history)==1  # Four-um span is still bounded stationary fluctuation.
    assert not bo.status().completed  # Stable does not mean the +/-1um target criterion passed.
    assert bo.status().last_observation['diameter_cv_percent']>1.
