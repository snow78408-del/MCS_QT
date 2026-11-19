from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
import math

import numpy as np
import pytest

from backend.optimization.wide_range import FlowDomain
from backend.pid_control.model_library import differentiated_dynamics as dd
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from backend.pid_control.model_library.models import digest
from backend.pid_control.model_library.private_goal import plan_goal, steady_prediction
from test_trajectory_learning import sequence


def ideal_model(*, fixed_water=False):
    # Exact numeric fixture isolates inverse planning; no model-training claim.
    points = [[90.,20.],[110.,20.]] if fixed_water else [[90.,18.],[90.,22.],[110.,18.],[110.,22.]]
    projector = [[1.,0.],[0.,0.]] if fixed_water else np.eye(2).tolist()
    model = dict(schema=dd.PRIVATE_SCHEMA,chip_id='unit',measurement_domain='synthetic-test-domain',
        quality_scope='registered_candidate',control_authorized=False,
        adaptation_ids=['cal'],adaptation_sessions=['cal-session'],shared_training_sessions=['shared-session'],
        private_support_flows=points,shared_support_flows=points,
        excited_directions=[[1.,0.]] if fixed_water else np.eye(2).tolist(),
        selected_index=0,maximum_parameter_std_log=.03,
        candidates=[dict(spec=asdict(DynamicsSpec(tau_s=7.)),basis_taus=[],mean=[-.7,.4],
            covariance=(np.eye(2)*1e-8).tolist(),feature_projector=projector)])
    model['version'] = digest(model)
    validation = dict(model_version=model['version'],passed=True,validation_sessions=['validation'],
        changed_sessions=['validation'],validated_directions=[[1.,0.]] if fixed_water else np.eye(2).tolist())
    history = replace(sequence('unit','control'),initial_flow=(100.,20.),inputs=())
    return model, validation, history


def test_exact_private_steady_limit_matches_dynamic_prediction():
    model, _, history = ideal_model()
    flow = [103.,21.]
    query = replace(history,inputs=(dict(at_s=10.,flow=flow),))
    dynamic = dd.predict(model,query,1000.,known_through_s=10.)
    static = steady_prediction(model,history,flow)
    assert static['supported']
    assert math.exp(static['log_length']) == pytest.approx(dynamic['predicted_length_px'],rel=1e-10)


def test_target_center_precedes_moves_and_ratio_and_model_is_immutable():
    model, validation, history = ideal_model()
    original = deepcopy(model)
    domain = FlowDomain(90.,110.,18.,22.,132.,5.)
    target = 50.*math.exp(.015)
    result = plan_goal(model,validation,history,target,[100.,20.],domain)
    assert result['nominal_minimum_moves'] == 1
    assert result['predicted_length_px'] == pytest.approx(target,rel=1e-7)
    assert result['goal'][1] == pytest.approx(22.,abs=1e-5)
    assert result['q1_over_q2'] < 4.8
    assert result['priorities']==['target_center','nominal_move_count','q1_over_q2']
    assert model == original


def test_fewer_required_moves_precedes_lower_ratio_at_equal_target():
    model, validation, history = ideal_model()
    domain = FlowDomain(90.,110.,18.,22.,132.,1.)
    result = plan_goal(model,validation,history,50.*math.exp(.015),[100.,20.],domain)
    assert result['nominal_minimum_moves'] == 1
    assert result['goal'][1] == pytest.approx(21.)
    assert result['predicted_length_px'] == pytest.approx(50.*math.exp(.015))


def test_stays_at_current_target_even_if_another_root_lowers_ratio():
    model, validation, history = ideal_model()
    goal = plan_goal(model,validation,history,50.,[100.,20.],FlowDomain(90.,110.,18.,22.,132.,5.))
    assert goal['goal'] == [100.,20.]
    assert goal['nominal_minimum_moves'] == 0


def test_contour_refinement_recovers_a_one_move_solution_between_grid_lines():
    model, validation, history = ideal_model()
    current = [100.4,20.]
    domain = FlowDomain(90.,110.,18.,22.,132.,.16)
    target = 50.*math.exp(-.7*math.log(current[0]/100.)+.0035)
    goal = plan_goal(model,validation,history,target,current,domain)
    assert goal['nominal_minimum_moves'] == 1
    assert goal['predicted_length_px'] == pytest.approx(target)
    assert max(abs(a-b) for a,b in zip(goal['goal'],current)) <= .16+1e-8


def test_private_goal_accepts_sub_two_ratio_inside_current_flow_gap():
    model, validation, history = ideal_model(fixed_water=True)
    model.update(private_support_flows=[[28.,20.],[39.,20.]], shared_support_flows=[[28.,20.],[39.,20.]])
    model.pop('version')
    model['version'] = digest(model)
    validation.update(model_version=model['version'])
    history = replace(history, initial_flow=(35.,20.))
    target = 50.*(32./35.)**-.7
    result = plan_goal(model,validation,history,target,[35.,20.],FlowDomain(28.,39.,20.,20.,59.,2.))
    assert result['goal'] == pytest.approx([32.,20.])
    assert result['q1_over_q2'] == pytest.approx(1.6)


def test_one_input_model_cannot_invent_water_phase_authority():
    model, validation, history = ideal_model(fixed_water=True)
    result = plan_goal(model,validation,history,49.,[100.,20.],FlowDomain(90.,110.,18.,22.,132.,5.))
    assert result['goal'][1] == 20.
    assert result['predicted_length_px'] == pytest.approx(49.,rel=1e-7)


def test_target_outside_model_band_is_explicit_and_boundary_band_is_preserved():
    model, validation, history = ideal_model(fixed_water=True)
    domain = FlowDomain(90.,110.,20.,20.,130.,5.)
    assert plan_goal(model,validation,history,40.,[100.,20.],domain)['goal'] is None
    minimum = 50.*(110./100.)**-.7
    near = plan_goal(model,validation,history,minimum-.01,[100.,20.],domain,
                     length_interval=(minimum-.02,minimum+.02))
    assert near['goal'][0] == pytest.approx(110.) and not near['target_center_exact']


def test_failed_or_changed_private_validation_cannot_plan():
    model, validation, history = ideal_model()
    with pytest.raises(ValueError,match='validation'):
        plan_goal(model,dict(validation,passed=False),history,51.,[100.,20.],FlowDomain(90.,110.,18.,22.,132.,5.))


def test_encoded_target_accuracy_precedes_the_lower_ratio():
    model,validation,history = ideal_model()
    target = 50.*math.exp(.015)
    def encode(q):
        return [104.,22.] if q[1]>21.5 else [100.,20.8]
    result = plan_goal(model,validation,history,target,[100.,20.],FlowDomain(90.,110.,18.,22.,132.,5.),
        length_interval=(target*.99,target*1.01),encode=encode)
    assert result['goal'] == [100.,20.8]
    assert result['q1_over_q2'] > 104./22.


def test_encoded_one_move_wins_over_a_lower_ratio_at_equal_target():
    model,validation,history = ideal_model()
    current = [100.,20.]
    target = 50.*math.exp(.015)

    def encode(flow):
        q2 = 22. if flow[1]>21.5 else 21.
        return [100.*math.exp((.4*math.log(q2/20.)-.015)/.7),q2]

    result = plan_goal(model,validation,history,target,current,FlowDomain(90.,110.,18.,22.,132.,1.),
        length_interval=(target*.99,target*1.01),encode=encode)
    assert result['goal'] == pytest.approx(encode([100.,21.]))
    assert result['nominal_minimum_moves'] == 1
