import hashlib
import math

import pytest
import numpy as np

from backend.pid_control.model_library.steady_specialization import (
    OfflineSteadyMPC, SteadyNode, predict, specialize, train_framework,
)


def task(chip='a', *, offset=0., q2=20.):
    return [SteadyNode(chip, 'normalized-complete-length', (q, q2),
        math.exp(.8+.25*((q-65)/25)**2+offset), .005,
        (hashlib.sha256(f'{chip}-{q}'.encode()).hexdigest(),), 'synthetic')
        for q in (40.,50.,60.,70.,80.,90.)]


def test_static_data_specializes_without_fabricating_dynamic_identification():
    framework = train_framework([task('a'), task('b',offset=.2)])
    private = specialize(framework,task('new',offset=-.1))
    assert private['dynamics_status'] == 'unidentified_time_constant_prior'
    assert not private['live_control_ready']
    assert predict(private,65)[0] < predict(private,40)[0]
    assert abs(predict(private,65)[0]-math.exp(.7)) < .06
    with pytest.raises(ValueError,match='hull'):
        predict(private,30)
    with pytest.raises(ValueError,match='private model'):
        predict(framework,50)


def test_feedback_controls_independent_dynamics_and_private_offset():
    framework = train_framework([task()])
    model = specialize(framework,task('new'))
    controller = OfflineSteadyMPC(model)
    q, y, target = 85., math.exp(.8+.25*((85-65)/25)**2+.025), 2.4
    for _ in range(160):
        command = controller.plan(target,y,q)
        assert abs(command['flow'][0]-q) <= 4.+1e-12
        assert command['flow'][1] == 20.
        assert command['execute'] is False
        q = command['flow'][0]
        actual = math.exp(.8+.25*((q-65)/25)**2+.025)
        y += (1.-math.exp(-5./43.))*(actual-y)
    assert abs(y/target-1.) < .01


def test_framework_evolution_retains_records_and_protects_validation():
    first = train_framework([task()])
    second = train_framework([task(),task('b')],parent=first)
    assert second['parent_generation'] == first['generation']
    with pytest.raises(ValueError,match='unchanged parent'):
        train_framework([task('b')],parent=first)
    with pytest.raises(ValueError,match='reserved'):
        train_framework([task()],reserved_sources=task()[0].source_sha256)
    with pytest.raises(ValueError,match='multiple steady nodes'):
        specialize(first,[task()[0],task()[1],SteadyNode('a','normalized-complete-length',
            (80.,20.),2.5,.01,task()[0].source_sha256,'synthetic')])


@pytest.mark.parametrize('target',[-1.,float('nan'),100.])
def test_controller_rejects_invalid_and_unsupported_targets(target):
    framework = train_framework([task()])
    controller = OfflineSteadyMPC(specialize(framework,task('new')))
    with pytest.raises(ValueError):
        controller.plan(target,2.4,80.)


def test_reserved_images_are_not_reintroduced_by_private_specialization():
    framework = train_framework([task()],reserved_sources=task('validation')[0].source_sha256)
    with pytest.raises(ValueError,match='reserved'):
        specialize(framework,task('validation'))


def test_private_mean_cannot_invent_unobserved_lower_steady_targets():
    framework = train_framework([task()])
    nodes = task('new')
    model = specialize(framework,nodes)
    assert min(predict(model,q)[0] for q in range(40,91)) >= min(n.mean_ratio for n in nodes)-1e-12
    controller = OfflineSteadyMPC(model)
    target = 2.4
    controller.plan(target,2.5,80.)
    controller.bias=.29
    plan=controller.plan(target,2.5,80.)
    assert not plan['target_feasible_in_updated_estimate']
    assert plan['execute'] is False
    assert abs(plan['flow'][0]-80.) <= 4.


def test_model_payload_mutation_and_cross_chip_controller_state_are_isolated():
    framework = train_framework([task()])
    model = specialize(framework,task('new'))
    controller = OfflineSteadyMPC(model)
    model['q2']=99.
    assert controller.model['q2'] == 20.
    with pytest.raises(ValueError,match='generation'):
        OfflineSteadyMPC(model)


def test_repeated_settings_evolve_without_rewriting_parent_observations():
    original=task()
    parent=train_framework([original])
    extra=[SteadyNode(n.chip,n.domain,n.flow,n.mean_ratio*1.01,n.standard_error,
        (hashlib.sha256(('repeat'+n.source_sha256[0]).encode()).hexdigest(),),n.quality_scope) for n in original]
    child=train_framework([original+extra],parent=parent)
    assert len(child['training_records']) == 12
    assert child['training_records'][:6] == parent['training_records']
    assert child['training_chips'] == ['a']


def test_mpc_plans_across_a_nonmonotonic_barrier_instead_of_holding_local_minimum():
    q_values=[40.,50.,60.,70.,80.,90.]
    y_values=[2.2,2.4,2.1,2.45,2.3,2.5]
    nodes=[SteadyNode('multi','L/W',(q,20.),y,.005,
        (hashlib.sha256(str(q).encode()).hexdigest(),),'synthetic') for q,y in zip(q_values,y_values)]
    controller=OfflineSteadyMPC(specialize(train_framework([nodes]),nodes))
    q,y,target=80.,2.3,2.15
    visited=[]
    for _ in range(160):
        proposal=controller.plan(target,y,q)
        previous=q
        q=proposal['flow'][0]
        assert abs(q-previous)<=4.+1e-12
        y+=(1.-math.exp(-5./25.))*(float(np.interp(q,q_values,y_values))-y)
        visited.append(q)
    assert min(visited)<65.
    assert abs(y/target-1.)<.01


def test_two_nodes_support_private_linear_control_without_claiming_curvature():
    nodes=task('two')[:2]
    model=specialize(train_framework([nodes]),nodes)
    assert model['shape_evidence']=='two_node_linear_only'
    proposal=OfflineSteadyMPC(model).plan_for_flow(2.5,2.6,[45.,20.])
    assert proposal['controlled_channel']==1
    assert 40.<=proposal['flow'][0]<=50.


def test_water_axis_model_controls_actual_water_setting_and_preserves_oil():
    nodes=[SteadyNode('water','L/W',(70.,q2),3.-.025*q2,.01,
        (hashlib.sha256(str(q2).encode()).hexdigest(),),'synthetic') for q2 in (18.,20.,25.,30.)]
    model=specialize(train_framework([nodes]),nodes)
    assert model['control_axis']==1 and model['q1']==[70.]
    controller=OfflineSteadyMPC(model,maximum_step=1.)
    q,y=20.,2.5
    for _ in range(160):
        command=controller.plan_for_flow(2.35,y,[70.,q])
        assert command['flow'][0]==70.
        assert abs(command['flow'][1]-q)<=1.+1e-12
        q=command['flow'][1]
        y+=(1.-math.exp(-5./25.))*((3.-.025*q)-y)
    assert abs(y/2.35-1.)<.01
    with pytest.raises(ValueError,match='fixed-channel'):
        controller.plan_for_flow(2.35,y,[80.,q])


def test_diameter_target_uses_explicit_geometry_and_existing_inverse_conversion():
    from backend.vision.plug_geometry import equivalent_sphere_diameter_px
    private=specialize(train_framework([task()]),task('new'))
    controller=OfflineSteadyMPC(private)
    target_um=equivalent_sphere_diameter_px(2.4*50.,50.,50.)
    measured_um=equivalent_sphere_diameter_px(2.5*50.,50.,50.)
    result=controller.plan_for_diameter(target_um,measured_um,[80.,20.],width_um=50.,depth_um=50.)
    assert result['diameter_conversion']['target_length_width_ratio']==pytest.approx(2.4)
    assert result['execute'] is False


def test_crossing_oil_water_slices_share_one_immutable_node_without_double_counting():
    oil=task('cross')
    crossing=next(n for n in oil if n.flow[0]==70.)
    water=[crossing,SteadyNode('cross',crossing.domain,(70.,25.),2.2,.01,
        (hashlib.sha256(b'water25').hexdigest(),),crossing.quality_scope)]
    parent=train_framework([oil])
    child=train_framework([oil,water],parent=parent)
    assert len(child['training_records'])==7
    assert len(child['training_tasks'])==2
    assert len(set(child['training_tasks'][0])&set(child['training_tasks'][1]))==1


def test_two_channel_changes_plan_along_observed_segment_with_per_channel_step_limit():
    from backend.pid_control.model_library.steady_specialization import flow_coordinate
    nodes=[SteadyNode('two-input','L/W',flow,y,.01,
        (hashlib.sha256(str(flow).encode()).hexdigest(),),'synthetic')
        for flow,y in [((50.,20.),2.2),((58.,25.),2.8)]]
    model=specialize(train_framework([nodes]),nodes)
    controller=OfflineSteadyMPC(model,maximum_step=1.)
    flow=[50.,20.]
    y=2.2
    for _ in range(160):
        command=controller.plan_for_flow(2.6,y,flow)
        assert max(abs(a-b) for a,b in zip(flow,command['flow']))<=1.+1e-12
        assert command['controlled_channels']==[1,2]
        flow=command['flow']
        coordinate=flow_coordinate(model,flow)
        y+=(1.-math.exp(-5./25.))*((2.2+.6*coordinate/8.)-y)
    assert abs(y/2.6-1.)<.01
    with pytest.raises(ValueError,match='segment'):
        controller.plan_for_flow(2.6,y,[55.,20.])


def test_narrow_water_slice_crosses_local_maximum_before_precision_trim():
    qs=[19.455252918287936,20.,20.491803278688522]
    ys=[1.7785004219008838,1.937178868625501,1.909630735492678]
    nodes=[SteadyNode('water-turn','L/W',(51.0204081632653,q),value,.005,
        (hashlib.sha256(str(q).encode()).hexdigest(),),'synthetic') for q,value in zip(qs,ys)]
    controller=OfflineSteadyMPC(specialize(train_framework([nodes]),nodes))
    q,y=qs[-1],ys[-1]
    for _ in range(160):
        command=controller.plan_for_flow(1.862,y,[51.0204081632653,q])
        q=command['flow'][1]
        y+=(1.-math.exp(-5./25.))*(float(np.interp(q,qs,ys))-y)
    assert q<20.
    assert abs(y/1.862-1.)<.01
