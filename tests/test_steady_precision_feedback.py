from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace

import numpy as np
import pytest

from backend.pid_control.model_library.models import valid_flows
from backend.pid_control.model_library.steady_specialization import (
    OfflineSteadyMPC,
    SteadyNode,
    specialize,
    train_framework,
)
from tools.build_remeasured_private_models import simulated_targets


def test_optical_uncertainty_reaches_observer_and_keeps_flow_and_hold_constraints():
    nodes=[SteadyNode('quality','L/W',(q,20.),2.+.01*q,.005,
        (hashlib.sha256(str(q).encode()).hexdigest(),),'synthetic') for q in (40.,60.,80.)]
    private=specialize(train_framework([nodes]),nodes)
    controller=OfflineSteadyMPC(private,response_delays_s=(0.,10.))
    command=controller.plan_for_flow(2.65,2.6,[60.,20.],measurement_std_log=.08)
    evidence=command['online_identification']
    assert evidence['supplied_optical_std_log']==.08
    assert evidence['effective_observation_noise_log']==.08
    assert abs(command['flow'][0]-60.)<=controller.maximum_step
    assert not command['execute'] and not command['live_control_ready']
    held=controller.hold_for_flow(command['flow'])
    assert held['flow']==command['flow']
    assert not held['measurement_available']
    for invalid in (True,0.,.51,float('nan')):
        with pytest.raises(ValueError,match='standard deviation'):
            controller.plan_for_flow(2.65,2.6,command['flow'],measurement_std_log=invalid)
    static=OfflineSteadyMPC(private,adaptive=False)
    with pytest.raises(ValueError,match='adaptive observer'):
        static.plan_for_flow(2.65,2.6,[60.,20.],measurement_std_log=.08)


def test_offline_target_exploration_stays_inside_measured_input_bounds_and_holds_missing_vision():
    nodes=[SteadyNode('exploration','L/W',(q,20.),2.+.01*q,.005,
        (hashlib.sha256(str(q).encode()).hexdigest(),),'synthetic') for q in (40.,60.,80.)]
    private=specialize(train_framework([nodes]),nodes)
    strict=OfflineSteadyMPC(private)
    with pytest.raises(ValueError,match='Target outside'):
        strict.plan_for_flow(3.,2.6,[60.,20.])
    controller=OfflineSteadyMPC(private,allow_target_exploration=True,response_delays_s=(0.,10.))
    command=controller.plan_for_flow(3.,2.6,[60.,20.])
    assert not command['target_feasible_in_initial_estimate']
    assert command['target_exploration_enabled']
    assert 40.<=command['flow'][0]<=80.
    assert abs(command['flow'][0]-60.)<=controller.maximum_step
    held=controller.hold_for_flow(command['flow'])
    assert held['flow']==command['flow']
    assert held['feedback_mode']=='hold_no_valid_measurement'
    assert not held['execute'] and not held['live_control_ready']
    assert controller.online.updates==0
    assert controller.previous is None


def test_precision_feedback_converges_for_attainable_noisy_targets():
    # Rounded dimensionless observations reproduce the slow precision-feedback
    # regression without loading image files, model weights or hardware.
    calibration = [
        (40.0, 2.08971103, 0.01691632, 3),
        (50.0, 2.07663324, 0.03421502, 4),
        (60.0, 2.08615448, 0.01742420, 3),
        (70.0, 2.04345798, 0.14316143, 3),
        (80.0, 1.93949506, 0.04205771, 3),
        (90.0, 2.04079971, 0.05120834, 3),
        (100.0, 2.08315990, 0.09320172, 4),
    ]
    reference = {
        40.0: [
            1.94848887,
            1.87010138,
            1.96528618,
            2.26343858,
            2.27323701,
            2.18365131,
            2.25084059,
            2.29003432,
            2.16685400,
            2.22284506,
            2.01987746,
            2.18925042,
            2.16125489,
        ],
        50.0: [
            2.00439195,
            2.05464121,
            2.00160025,
            2.15234839,
            2.01835001,
            1.99880860,
            2.26680535,
            2.24447218,
            2.14955677,
            2.09930740,
            2.12722363,
            2.11605720,
        ],
        60.0: [1.96142654, 2.24400486, 2.41022759, 1.92818204, 2.14427131, 1.99467101, 1.97804877],
        90.0: [1.92752201, 2.14546511, 2.13131296, 1.95299605, 2.10583928, 2.19641301],
        80.0: [2.09384019, 1.93874091, 1.97197647],
    }
    nodes = [
        SteadyNode(
            "precision-regression",
            "normalized-length",
            (q, 20.0),
            mean,
            se,
            tuple(hashlib.sha256(f"{q}-{index}".encode()).hexdigest() for index in range(count)),
            "synthetic",
        )
        for q, mean, se, count in calibration
    ]
    model = specialize(train_framework([nodes]), nodes)
    plant = [dict(flow=(q, 20.0), ratio=value) for q, values in reference.items() for value in values]
    result = simulated_targets(model, 20261114, plant_records=plant, recorded_noise=True)
    attainable = [row for row in result["rounds"] if row["attainable_in_assumed_plant"]]
    assert len(attainable) == 13
    assert all(row["failure"] is None for row in result["rounds"])
    assert all(row["passed"] for row in attainable)
    assert not result["physical_control_verified"]


@pytest.mark.parametrize("step_s", [1.0, 5.0, 10.0])
def test_precision_feedback_gain_preserves_elapsed_time_response(step_s):
    nodes = [
        SteadyNode(
            "interval-regression",
            "normalized-length",
            (q, 20.0),
            ratio,
            0.01,
            (hashlib.sha256(str(q).encode()).hexdigest(),),
            "synthetic",
        )
        for q, ratio in [(40.0, 2.2), (90.0, 2.8)]
    ]
    model = specialize(train_framework([nodes]), nodes)
    command = OfflineSteadyMPC(model, step_s=step_s).plan_for_flow(2.5, 2.4, [60.0, 20.0])
    assert command["precision_feedback_gain"] == pytest.approx(1.0 - 0.92 ** (step_s / 5.0))


def narrow_two_input_model():
    observations = [
        ((55.86592178770949, 24.154589371980673), 1.9696843310710872),
        ((57.142857142857146, 25.0), 2.095814248488341),
    ]
    nodes = [
        SteadyNode(
            "narrow-path",
            "normalized-length",
            flow,
            mean,
            0.04066133546042946 * mean,
            (hashlib.sha256(str(flow).encode()).hexdigest(),),
            "synthetic",
        )
        for flow, mean in observations
    ]
    return specialize(train_framework([nodes]), nodes)


def test_narrow_two_input_path_tracks_complete_range_without_rapid_full_path_switching():
    model = narrow_two_input_model()
    result = simulated_targets(model, 20261142, target_scope="complete")
    assert result["target_scope"] == "complete"
    assert len(result["rounds"]) == 21
    assert result["rounds"][0]["target_ratio"] == pytest.approx(result["range_ratio"][0])
    assert result["rounds"][-1]["target_ratio"] == pytest.approx(result["range_ratio"][1])
    assert all(row["passed"] for row in result["rounds"])


@pytest.mark.parametrize("requested", [0.01, 4.0])
def test_input_step_respects_requested_limit_and_private_support_fraction(requested):
    model = narrow_two_input_model()
    controller = OfflineSteadyMPC(model, maximum_step=requested)
    command = controller.plan_for_flow(2.05, 1.97, model["flow_path"][0])
    expected = min(requested, 0.15 * model["input_values"][-1])
    assert command["maximum_input_step"] == pytest.approx(expected)
    assert max(abs(a - b) for a, b in zip(command["flow"], model["flow_path"][0])) <= expected + 1e-12


def test_target_scope_rejects_unknown_ranges():
    with pytest.raises(ValueError, match="target range"):
        simulated_targets(None, 0, target_scope="unknown")


@pytest.mark.parametrize(
    "flows,accepted",
    [
        ((30.0, 20.0), True),
        ((20.2, 20.0), True),
        ((20.1, 20.0), False),
        ((20.0, 20.0), False),
        ((19.0, 20.0), False),
        ((30.0, 0.0), False),
        ((float("nan"), 20.0), False),
    ],
)
def test_library_uses_current_pump_flow_relation(flows, accepted):
    assert valid_flows(flows) is accepted


def test_private_specialization_and_planning_include_thirty_twenty():
    nodes = [
        SteadyNode(
            "low-oil",
            "normalized-length",
            (q, 20.0),
            ratio,
            0.01,
            (hashlib.sha256(str(q).encode()).hexdigest(),),
            "synthetic",
        )
        for q, ratio in [(30.0, 3.5), (60.0, 2.9)]
    ]
    model = specialize(train_framework([nodes]), nodes)
    controller = OfflineSteadyMPC(model)
    command = controller.plan_for_flow(3.45, 3.5, [30.0, 20.0])
    assert min(model["q1"]) == 30.0
    assert 20.2 <= command["flow"][0] < 40.0
    assert not command["execute"]


def test_nonmonotonic_minimum_recovers_through_causal_extremum_probes():
    calibration = [
        (30.030030030030026, 2.5435549170527, 0.04354369316610827, 19),
        (40.0, 2.000224740143858, 0.007190970311246379, 10),
        (50.0, 1.9900170242235133, 0.0075174696469499985, 10),
        (59.880239520958085, 1.9035054702359353, 0.021481189536462112, 10),
        (69.93006993006993, 2.009096761171044, 0.019425285455899145, 10),
        (80.0, 1.9890035046676584, 0.024365888578939093, 19),
        (90.09009009009007, 1.8971690278890732, 0.01950570504995591, 9),
        (100.0, 2.9683723257797956, 0.04375465748247133, 9),
        (109.8901098901099, 2.4776676360293832, 0.12491168404099517, 8),
    ]
    nodes = [
        SteadyNode(
            "nonmonotonic-minimum",
            "normalized-length",
            (q, 20.0),
            mean,
            se,
            tuple(hashlib.sha256(f"{q}-{index}".encode()).hexdigest() for index in range(count)),
            "synthetic",
        )
        for q, mean, se, count in calibration
    ]
    model = specialize(train_framework([nodes]), nodes)
    result = simulated_targets(model, 20261143, target_scope="complete")
    assert all(row["passed"] for row in result["rounds"])
    assert any(row["target_recovery"]["probes"] for row in result["rounds"])
    assert all(row["online_identification"] is not None for row in result["rounds"])
    assert all(row["shape_update_fallback"] is None for row in result["rounds"])


@pytest.mark.parametrize("acknowledged", [False, True])
def test_recovery_requires_continuous_acknowledged_feedback(acknowledged):
    model = narrow_two_input_model()
    controller = OfflineSteadyMPC(model, time_constants_s=(10.0,), step_s=5.0)
    status = (
        "updated_from_actual_input_and_next_measurement"
        if acknowledged
        else "actual_input_differs_from_pending_command"
    )
    controller.online = SimpleNamespace(
        active=True,
        observe=lambda *args: None,
        curve=lambda grid: controller._initial_values.copy(),
        filtered_measurement=1.97,
        last_status=status,
        weights=np.array([1.0]),
        remember=lambda *args: None,
        evidence={"status": status},
        q=np.array([controller._grid[0],controller._grid[-1]]),
        steady_log_distribution=lambda q: (math.log(2.), .02**2),
    )
    flow = model["flow_path"][0]
    for _ in range(3):
        command = controller.plan_for_flow(2.09, 1.97, flow)
    assert bool(command["target_recovery"]["probes"]) is acknowledged
    if acknowledged:
        assert command["target_recovery"]["eligible_s"] == 10.0
        assert controller.online is not None
    else:
        assert command["target_recovery"]["eligible_s"] == 0.0


@pytest.mark.parametrize("recorded_noise", [False, True])
def test_local_posterior_peak_recovers_supported_targets_through_bounded_probes(recorded_noise):
    calibration = [
        (30., 3.3279919611501088, .16833442848136881),
        (40., 3.2628054086592915, .042965021601057744),
        (50., 3.1214166677860185, .013648796378473714),
        (60., 3.177020743791355, .007813961750537501),
        (70., 3.171842895609001, .08978788035239993),
        (80., 3.206613049710615, .06961828885459087),
        (90., 3.2194091044517457, .01043554335958885),
    ]
    nodes = [
        SteadyNode(
            "posterior-peak", "normalized-length", (q, 20.), mean, se,
            tuple(hashlib.sha256(f"{q}-{index}".encode()).hexdigest() for index in range(2)),
            "synthetic",
        )
        for q, mean, se in calibration
    ]
    reference = [2.927839166358184, 3.0234444397987286, 3.1919169360299358,
        2.9773988389967183, 3.1201701335758947, 3.3301579331817703, 2.95026064407912]
    plant = [dict(flow=(q, 20.), ratio=value)
        for (q, _, _), value in zip(calibration, reference)]
    model = specialize(train_framework([nodes]), nodes)
    result = simulated_targets(model, 20261116, plant_records=plant, recorded_noise=recorded_noise,duration_s=1200)
    assert all(row["passed"] for row in result["rounds"])
    assert result['simulation_duration_s'] == 1200
    assert all(60<=row['terminal_qualified_window_end_s']<=1200 for row in result['rounds'])
    probes = [probe for row in result["rounds"] for probe in row["target_recovery"]["probes"]]
    assert probes
    assert all(30. <= probe["goal"] <= 90. for probe in probes)
    assert all(probe["goal_flow"][1] == 20. for probe in probes)
    assert all(probe.get("held_s", 0.) <= 180. for probe in probes)


@pytest.fixture
def recovering_controller():
    controller = OfflineSteadyMPC(narrow_two_input_model(), time_constants_s=(60.,))
    controller.online = SimpleNamespace(
        active=True, observe=lambda *args: None,
        curve=lambda grid: controller._initial_values * .9,
        filtered_measurement=2.05,
        last_status='updated_from_actual_input_and_next_measurement',
        weights=np.array([1.]), remember=lambda *args: None,
        evidence={}, q=np.array([controller._grid[0], controller._grid[-1]]),
        steady_log_distribution=lambda q: (math.log(2.), .02 ** 2),
    )
    return controller


def test_improving_transient_does_not_trigger_an_identification_excursion(recovering_controller):
    controller = recovering_controller
    current = controller.model['flow_path'][0]
    for index in range(40):
        measured = 2.09 * math.exp(-.08 * .98 ** index)
        controller.online.filtered_measurement = measured
        command = controller.plan_for_flow(2.09, measured, current)
        assert command['feedback_mode'] != 'bounded_uncertainty_probe'
    assert not command['target_recovery']['probes']


def test_probe_cancels_on_unacknowledged_input_and_resets_for_a_new_target(recovering_controller):
    controller = recovering_controller
    current = controller.model['flow_path'][0]
    measured = 2.09 * math.exp(-.02)
    controller.online.filtered_measurement = measured
    for _ in range(13):
        command = controller.plan_for_flow(2.09, measured, current)
    assert command['feedback_mode'] == 'bounded_uncertainty_probe'
    controller.online.last_status = 'actual_input_differs_from_pending_command'
    command = controller.plan_for_flow(2.09, measured, current)
    assert command['target_recovery']['goal'] is None
    assert command['target_recovery']['probes'][-1]['outcome'] == 'input_acknowledgement_mismatch'
    command = controller.plan_for_flow(2.085, measured, current)
    assert not command['target_recovery']['probes']


def test_current_calibrated_extremum_is_confirmed_before_exploring_the_opposite_endpoint(recovering_controller):
    controller = recovering_controller
    current = controller.model['flow_path'][0]
    controller.online.filtered_measurement = 2.0
    for _ in range(14):
        command = controller.plan_for_flow(1.97,2.0,current)
    probe = command['target_recovery']['probes'][0]
    assert probe['calibration_extremum']
    assert command['target_recovery']['goal'] == 0.
    assert command['flow'] == current
    assert command['feedback_mode'] == 'bounded_uncertainty_probe'


@pytest.mark.parametrize('noise,recovers',[(.003,True),(.03,False)])
def test_recovery_precision_margin_uses_current_observed_noise(recovering_controller,noise,recovers):
    controller = recovering_controller
    controller.online.noise = noise
    controller.online.filtered_measurement = 1.985
    for _ in range(13):
        command = controller.plan_for_flow(2.0,1.985,controller.model['flow_path'][0])
    assert bool(command['target_recovery']['probes']) is recovers
    assert command['target_recovery']['trigger_log_error'] == pytest.approx(min(.01,2*noise))


def test_completed_unresolved_probe_continues_to_another_supported_node(recovering_controller):
    controller = recovering_controller
    controller._recovery_target = 2.08
    controller._recovery_goal = 0.
    controller._recovery_held_s = 60.
    controller._recovery_history = [dict(goal=0.,calibration_extremum=False,outcome='in_progress')]
    controller.online.filtered_measurement = 2.0
    controller.online.held_response_stationary = True
    command = controller.plan_for_flow(2.08,2.0,controller.model['flow_path'][0])
    assert command['target_recovery']['probes'][0]['outcome'] == 'probe_hold_completed'
    assert len(command['target_recovery']['probes']) == 2
    assert command['target_recovery']['goal'] > 0.
    assert command['feedback_mode'] == 'bounded_uncertainty_probe'


def test_stationary_local_gain_supports_precision_feedback_and_preserves_internal_evidence():
    nodes = [SteadyNode('observed-gain','L/W',(q,20.),ratio,.005,
        (hashlib.sha256(str(q).encode()).hexdigest(),),'synthetic')
        for q,ratio in [(40.,3.),(90.,2.)]]
    controller = OfflineSteadyMPC(specialize(train_framework([nodes]),nodes),adaptive=False)
    controller._steady_observations = [dict(input=q,log_ratio=math.log(ratio),noise_log=.003,samples=6)
        for q,ratio in [(70.,2.6),(75.,2.4)]]
    command = controller.plan_for_flow(2.5,2.48,[73.,20.])
    assert command['feedback_mode'] == 'local_integral_precision_trim'
    assert command['flow'][0] < 73.
    assert command['observed_local_gain']['log_size_per_input'] < 0.
    command['observed_local_gain']['left']['log_ratio'] = 0.
    assert controller._steady_observations[0]['log_ratio'] == math.log(2.6)
    controller._steady_observations[-1]['input'] = 85.
    assert controller._observed_local_gain(73.) is None


@pytest.mark.parametrize('duration',[True,0,59,61,7201,1200.])
def test_simulation_duration_is_an_explicit_bounded_five_second_budget(duration):
    with pytest.raises(ValueError,match='Simulation duration'):
        simulated_targets(None,0,duration_s=duration)


@pytest.mark.parametrize('ratio,noise,protected',[(2.,.003,True),(1.98,.003,False),(2.,.03,False)])
def test_stationary_tolerance_guard_requires_both_error_and_noise_margin(
    recovering_controller,ratio,noise,protected
):
    controller = recovering_controller
    controller.online.stationary_observation = dict(
        input=0.,input_span=0.,log_ratio=math.log(ratio),noise_log=noise,samples=6)
    controller.online.filtered_measurement = 2.
    flow = controller.model['flow_path'][0]
    for _ in range(15):
        command = controller.plan_for_flow(2.009,2.,flow)
    evidence = command['target_recovery']['stationary_tracking']
    assert (evidence is not None) is protected
    if protected:
        assert not command['target_recovery']['probes']
        assert command['target_recovery']['status'] == 'stationary_tracking_within_one_percent'
        assert evidence['error_log']+evidence['heuristic_noise_margin_log'] < evidence['tolerance_log']
        evidence['observation']['log_ratio'] = 0.
        assert controller._stationary_tracking_evidence['observation']['log_ratio'] == math.log(ratio)
        controller.online.last_status = 'actual_input_differs_from_pending_command'
        command = controller.plan_for_flow(2.009,2.,flow)
        assert command['target_recovery']['stationary_tracking'] is None
    assert not command['execute']


def test_stationary_tolerance_guard_does_not_cancel_an_active_probe(recovering_controller):
    controller = recovering_controller
    controller.online.stationary_observation = dict(
        input=0.,input_span=0.,log_ratio=math.log(2.),noise_log=.003,samples=6)
    controller.online.filtered_measurement = 2.
    controller._recovery_target = 2.009
    controller._recovery_goal = 0.
    controller._recovery_history = [dict(goal=0.,calibration_extremum=False,outcome='in_progress')]
    command = controller.plan_for_flow(2.009,2.,controller.model['flow_path'][0])
    assert command['feedback_mode'] == 'bounded_uncertainty_probe'
    assert command['target_recovery']['stationary_tracking'] is None


def test_continuous_narrow_targets_avoid_a_late_unnecessary_identification_excursion():
    nodes = [SteadyNode('continuous-regression','L/W',(q,20.),ratio,.02,
        (hashlib.sha256(str(q).encode()).hexdigest(),),'synthetic')
        for q,ratio in [(40.,2.1314143145),(50.,2.0586866328)]]
    controller = OfflineSteadyMPC(specialize(train_framework([nodes]),nodes))
    rng = np.random.default_rng(2026111502)
    fractions = rng.uniform([.15,.4,.65],[.35,.6,.85])
    rng.shuffle(fractions)
    targets = 2.0586866328+(2.1314143145-2.0586866328)*fractions
    q = float(rng.uniform(40.,50.))
    noises = rng.normal(0.,.002,720)
    y = float(np.interp(q,[40.,50.],[2.1314143145,2.0586866328]))
    errors = []
    for index,noise in enumerate(noises):
        target = float(targets[index//240])
        command = controller.plan_for_flow(target,y*(1.+noise),[q,20.])
        errors.append(abs(y/target-1.))
        q = command['flow'][0]
        steady = float(np.interp(q,[40.,50.],[2.1314143145,2.0586866328]))
        y += -math.expm1(-5./7.)*(steady-y)
    assert np.mean(errors[480+108:480+120]) < .01
    assert np.mean(errors[-12:]) < .01


def test_exhausted_recovery_keeps_the_closest_confirmed_response(recovering_controller):
    controller=recovering_controller
    lower,upper=controller._grid[0],controller._grid[-1]
    midpoint=(lower+upper)/2.
    controller._recovery_target=2.08
    controller._recovery_used=[lower,upper]
    controller._recovery_observations=[dict(input=q,log_ratio=math.log(ratio),noise_log=.003,samples=12)
        for q,ratio in [(lower,1.9),(midpoint,1.95),(upper,2.01)]]
    controller.online.filtered_measurement=1.9
    for _ in range(14):
        command=controller.plan_for_flow(2.08,1.9,controller._flow(lower))
    assert command['feedback_mode']=='closest_observed_response_hold'
    best=command['target_recovery']['closest_observed_response']
    assert best['input']==upper
    assert 0. < command['flow'][0]-controller._flow(lower)[0] <= controller.maximum_step
    best['log_ratio']=0.
    assert controller._closest_observed_response['log_ratio']==math.log(2.01)
    controller.online.stationary_observation=dict(input=upper,input_span=0.,log_ratio=math.log(1.8),noise_log=.003,samples=6)
    controller.online.filtered_measurement=1.8
    command=controller.plan_for_flow(2.08,1.8,controller._flow(upper))
    assert command['target_recovery']['closest_observed_response'] is None
    assert not command['execute']


def test_recovery_does_not_hold_a_worse_point_before_both_extrema_are_observed(recovering_controller):
    controller=recovering_controller
    lower,upper=controller._grid[0],controller._grid[-1]
    span=upper-lower
    controller._recovery_target=2.08
    controller._recovery_used=[lower,upper]
    controller._recovery_observations=[dict(input=q,log_ratio=math.log(1.9),noise_log=.003,samples=12)
        for q in (lower+.3*span,lower+.6*span,upper)]
    controller.online.filtered_measurement=1.8
    for _ in range(15):
        command=controller.plan_for_flow(2.08,1.8,controller._flow(lower))
    assert command['target_recovery']['closest_observed_response'] is None
    assert command['feedback_mode']!='closest_observed_response_hold'


def test_probe_uses_a_complete_low_noise_hold_mean_to_avoid_unnecessary_wait(recovering_controller):
    controller=recovering_controller
    controller._recovery_target=2.08
    controller._recovery_goal=0.
    controller._recovery_held_s=60.
    controller._recovery_history=[dict(goal=0.,calibration_extremum=False,outcome='in_progress')]
    upper=controller._grid[-1]
    controller._recovery_observations=[dict(input=q,log_ratio=math.log(1.95),noise_log=.003,samples=12)
        for q in (0.,upper/2.,upper)]
    controller.online.held_response_stationary=False
    controller.online.held_observation=dict(input=0.,input_span=0.,log_ratio=math.log(2.),noise_log=.003,
        samples=12,drift_log=.001,drift_allowance_log=.003)
    controller.online.filtered_measurement=2.
    command=controller.plan_for_flow(2.08,2.,controller.model['flow_path'][0])
    assert command['target_recovery']['probes'][0]['outcome']=='probe_hold_completed'
    assert command['target_recovery']['observed_responses'][0]['samples']==12
