from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from backend.pid_control.measured_search import MeasuredResponseSearchController
from tools.run_live_historical_mpc_trial import make_controller,trial_upper_rates,valid_trial_duration
from test_commissioning_mpc import controller,measurement
from test_settled_response import window


def search():
    old=controller()
    return MeasuredResponseSearchController(old.config,old.adapter,old.anchor,10.,
        experiment_id='synthetic-test',model_source='synthetic-test-only',experimental_authorized=True)


def observe(c,q0,q1,d0,d1,start=0.):
    return c.observe_settled_response(window(q0,d0,start,1),window(q1,d1,start+155.,2),q0,q1,
        transaction_started=start+61.,transaction_completed=start+65.,not_before=start+155.)


def test_unknown_gain_explores_without_historical_sign_and_preserves_speculation():
    c=search()
    candidate,cmd=c.propose_input(measurement(target_diameter_um=90.))
    assert cmd.control_mode=='MEASURED_EXPLORATION' and (cmd.q1,cmd.q2)==(61.,22.)
    assert c._last_frame_id is None and c.last_search=={}
    assert candidate.last_search['historical_gain_used'] is False
    assert c._gradient(np.array([60.,22.]))[0]<0 # deliberately opposite historical sign
    assert not cmd.target_feedforward_active and not cmd.mpc_prediction_um


def test_unresolved_responses_increase_excursion_one_bounded_step_at_a_time():
    c=search()
    a=observe(c,(60.,22.),(61.,22.),75.,75.05)
    assert not a['search_learning']['accumulated_resolved']
    cmd=c.update_input(measurement(current_q1=61.,current_diameter_um=75.05,target_diameter_um=90.))
    assert (cmd.q1,cmd.q2)==(62.,22.) and cmd.control_mode=='MEASURED_EXPLORATION'
    b=observe(c,(61.,22.),(62.,22.),75.05,75.1,300.)
    assert b['search_learning']['accumulated_delta_um']==pytest.approx(.1)
    assert b['search_learning']['accumulated_flow_ul_min']==2.
    assert not c._gains[0]


def test_cumulative_signal_can_be_resolved_but_one_secant_never_enables_feedback():
    c=search()
    observe(c,(60.,22.),(61.,22.),75.,76.)
    r=observe(c,(61.,22.),(62.,22.),76.,78.,300.)
    assert r['search_learning']['accumulated_resolved']
    assert len(c._gains[0])==1
    assert c._empirical_gain(0,np.array([62.,22.])) is None


def test_two_resolved_same_sign_nonoverlapping_spans_enable_actual_measured_feedback():
    c=search()
    observe(c,(60.,22.),(61.,22.),75.,78.)
    observe(c,(61.,22.),(62.,22.),78.,81.,300.)
    cmd=c.update_input(measurement(current_q1=62.,current_diameter_um=81.,target_diameter_um=78.))
    assert cmd.control_mode=='MEASURED_FEEDBACK'
    assert cmd.q1==pytest.approx(61.5) and cmd.q2==22.
    assert cmd.mpc_prediction_um==(79.5,)
    assert c._gradient(np.array([62.,22.]))[0]<0 # measured direction overrides prior
    assert not c.evidence['formal_mpc_qualified']


def test_inconsistent_or_transferred_gain_does_not_authorize_feedback():
    c=search()
    observe(c,(60.,22.),(61.,22.),75.,78.)
    observe(c,(61.,22.),(62.,22.),78.,75.,300.)
    assert c._empirical_gain(0,np.array([62.,22.])) is None
    c=search()
    observe(c,(60.,22.),(61.,22.),75.,78.)
    observe(c,(61.,22.),(62.,22.),78.,81.,300.)
    assert c._empirical_gain(0,np.array([62.,23.])) is None
    assert c._empirical_gain(0,np.array([65.,22.])) is None


def test_mixed_steps_and_flow_reset_or_reversal_cannot_accumulate_channel_gain():
    c=search()
    r=observe(c,(60.,22.),(61.,22.2),75.,79.)
    assert r['search_learning']['learning_kind']=='mixed_input_not_used_for_channel_gain'
    assert c._gains==[[],[]]
    c=search()
    observe(c,(60.,22.),(61.,22.),75.,75.05)
    r=observe(c,(61.,22.),(60.,22.),75.05,75.,300.)
    assert r['search_learning']['accumulated_flow_ul_min']==-1.
    assert len(r['search_learning']['source_transactions'])==1


def test_maximum_excursion_switches_channel_and_never_increases_per_command_limit():
    c=search()
    for i in range(4):observe(c,(60.+i,22.),(61.+i,22.),75.+i*.01,75.+(i+1)*.01,300.*i)
    cmd=c.update_input(measurement(current_q1=64.,current_diameter_um=75.04,target_diameter_um=90.))
    assert cmd.q1==64. and cmd.q2==23.
    assert max(abs(cmd.q1-64.),abs(cmd.q2-22.))<=1.
    c._excursion[1]=4.
    cmd=c.update_input(measurement(current_q1=64.,current_diameter_um=75.04,target_diameter_um=90.,frame_id=2))
    assert cmd.control_mode=='MEASURED_SEARCH_HOLD' and (cmd.q1,cmd.q2)==(64.,22.)


@pytest.mark.parametrize('changes',[dict(vision_valid=False),dict(pump_communication_ok=False),
    dict(measurement_noise_est=6.),dict(frame_id=0),dict(dt=float('nan')),dict(system_running=False)])
def test_invalid_measurement_never_explores(changes):
    assert search().update_input(measurement(**changes)).freeze_feedback


def test_deadband_freshness_flow_context_and_domain_are_preserved():
    c=search()
    cmd=c.update_input(measurement(target_diameter_um=75.))
    assert (cmd.q1,cmd.q2)==(60.,22.)
    assert c.update_input(measurement()).freeze_feedback
    observe(c,(60.,22.),(61.,22.),75.,75.05)
    assert c.update_input(measurement(frame_id=2)).freeze_feedback
    assert search().update_input(measurement(current_q1=40.)).freeze_feedback


def test_live_factory_selects_search_and_budget_covers_quantized_multi_step():
    c=controller()
    result=make_controller('measured-search',c.config,c.adapter,c.anchor,10.,
        experiment_id='test',model_source='synthetic',experimental_authorized=True)
    assert isinstance(result,MeasuredResponseSearchController)
    assert trial_upper_rates(6)==(59.5,25.5)
    with pytest.raises(ValueError):trial_upper_rates(7)
    assert valid_trial_duration('measured-search',720.)
    assert not valid_trial_duration('prediction-feedback',720.)
    assert not valid_trial_duration('measured-search',1201.)
    assert not valid_trial_duration('measured-search',float('nan'))


def test_bounded_synthetic_chain_escapes_historical_boundary_and_hits_target():
    c=search();q=np.array([50.,20.]);d=68.;modes=[]
    # This artificial plant is explicitly different from historical gradients.
    # Settled source windows are supplied, not simulated as zero-time live IO.
    for i in range(6):
        candidate,cmd=c.propose_input(measurement(current_q1=q[0],current_q2=q[1],
            current_diameter_um=d,target_diameter_um=72.5,frame_id=i+1))
        after=np.array([cmd.q1,cmd.q2]);d1=68.+.1*(after[0]-50.)+2.*(after[1]-20.)
        assert np.max(abs(after-q))<=1.+1e-8 and c.adapter.supports(after)
        modes.append(cmd.control_mode)
        observe(candidate,q,after,d,d1,300.*i)
        c=candidate;q=after;d=d1
    assert abs(d-72.5)<=1.
    assert q[0]==54. and q[1]==22.
    assert set(modes)=={'MEASURED_EXPLORATION'} # do not rename exploration as feedback
    assert not c.evidence['historical_gain_used']
