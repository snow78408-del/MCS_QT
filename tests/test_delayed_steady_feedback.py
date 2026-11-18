from __future__ import annotations

from collections import deque
import hashlib
import json
import math

import numpy as np
import pytest

from backend.pid_control.model_library.online_steady import OnlineSteadyBelief
from backend.pid_control.model_library.steady_specialization import OfflineSteadyMPC,SteadyNode,specialize,train_framework


def model():
    nodes=[SteadyNode('delay-test','L/W',(q,20.),ratio,.005,
        (hashlib.sha256(str(q).encode()).hexdigest(),),'synthetic')
        for q,ratio in ((40.,2.),(65.,2.5),(90.,3.))]
    return specialize(train_framework([nodes]),nodes)


def warm_hold(belief,ratio=2.5,q=65.):
    belief.observe(ratio,q)
    for _ in range(30):
        belief.remember(ratio,q)
        belief.observe(ratio,q)


def test_isolated_spike_preserves_raw_evidence_without_adapting_to_it():
    belief=OnlineSteadyBelief(model(),(7.,25.,60.),5.)
    warm_hold(belief)
    updates=belief.updates
    belief.remember(2.5,65.)
    belief.observe(3.25,65.)
    assert belief.measurement_rejected and belief.updates==updates
    assert not belief.held_response_stationary
    assert belief.filtered_measurement < 2.6
    assert belief.measurement_review['records'][0]['raw_ratio']==pytest.approx(3.25)
    belief.remember(3.25,65.)
    belief.observe(2.5,65.)
    assert not belief.measurement_rejected and belief.updates==updates+1
    event=belief.measurement_review['records'][0]
    assert event['classification']=='isolated_response_spike_cause_unresolved'
    assert not event['used_for_adaptation']
    event['raw_ratio']=0.
    assert belief.measurement_review['records'][0]['raw_ratio']==pytest.approx(3.25)


def test_persistent_response_change_is_confirmed_instead_of_rejected_forever():
    belief=OnlineSteadyBelief(model(),(25.,),5.)
    warm_hold(belief)
    rejected=[]
    for _ in range(3):
        belief.remember(2.875,65.)
        belief.observe(2.875,65.)
        rejected.append(belief.measurement_rejected)
    assert rejected==[True,True,False]
    assert belief.measurement_review['confirmed_persistent_changes']==1
    assert all(r['classification']=='persistent_response_change_confirmed' for r in belief.measurement_review['records'])


def test_alternating_spikes_do_not_bypass_pending_review():
    belief=OnlineSteadyBelief(model(),(25.,),5.)
    warm_hold(belief)
    for ratio in (3.25,1.75):
        belief.remember(ratio,65.)
        belief.observe(ratio,65.)
        assert belief.measurement_rejected
    belief.remember(1.75,65.)
    belief.observe(2.5,65.)
    assert not belief.measurement_rejected


def test_input_changes_do_not_get_classified_using_an_old_held_baseline():
    belief=OnlineSteadyBelief(model(),(25.,),5.)
    warm_hold(belief)
    belief.remember(2.5,90.)
    belief.observe(2.8,90.)
    assert not belief.measurement_rejected
    assert not belief.measurement_review['records']


def test_delayed_identification_uses_only_acknowledged_past_inputs():
    belief=OnlineSteadyBelief(model(),(25.,),5.,response_delays_s=(0.,10.,20.))
    y=2.
    belief.observe(y,40.)
    history=deque([40.]*5,maxlen=5)
    for q in np.tile(np.repeat([40.,90.],6),30):
        belief.remember(y,float(q))
        history.append(float(q))
        steady=2.+(history[0]-40.)/50.
        y=math.exp(math.log(y)+(1.-math.exp(-5./25.))*(math.log(steady)-math.log(y)))
        belief.observe(y,float(q))
    weights=belief.evidence['response_delay_weights']
    assert weights[2]>.8
    assert belief.evidence['input_history_fully_acknowledged']
    assert not belief.evidence['independently_validated']


def test_planner_waits_for_the_queued_input_before_predicting_a_new_action():
    controller=OfflineSteadyMPC(model(),time_constants_s=(25.,),response_delays_s=(20.,))
    controller.online.observe(2.4,60.)
    controller.online._input_history=deque([40.,45.,50.,55.,60.],maxlen=5)
    expected=math.log(2.4)+(1.-math.exp(-5./25.))*(math.log(2.1)-math.log(2.4))
    predictions=[]
    for q in (40.,90.):
        predictions.append(controller._next_prediction(q,2.4,np.ones(1),1.-controller.online.decay))
    assert predictions==pytest.approx([expected,expected],abs=.0003)


def test_reviewed_spike_holds_the_actual_input_instead_of_driving_the_pump():
    controller=OfflineSteadyMPC(model())
    for _ in range(40):
        command=controller.plan_for_flow(2.5,2.5,[65.,20.])
    command=controller.plan_for_flow(2.5,3.25,[65.,20.])
    assert command['flow']==[65.,20.]
    assert command['feedback_mode']=='measurement_review_hold'
    assert not command['measurement_review']['current_measurement_accepted']
    assert not command['execute']


@pytest.mark.parametrize('delays',[(),(-5.,),(2.,),(0.,0.),(125.,),(float('nan'),)])
def test_delay_profiles_reject_unknown_or_unbounded_timing(delays):
    with pytest.raises(ValueError,match='delay'):
        OfflineSteadyMPC(model(),response_delays_s=delays)


def test_delay_and_review_evidence_can_be_persisted_as_json():
    controller=OfflineSteadyMPC(model(),response_delays_s=(0.,10.,20.))
    command=controller.plan_for_flow(2.5,2.5,[65.,20.])
    encoded=json.dumps(command,allow_nan=False)
    assert json.loads(encoded)['online_identification']['input_history_fully_acknowledged'] is False


def test_delayed_feedback_recovers_from_a_plant_disturbance_and_isolated_optical_spike():
    controller=OfflineSteadyMPC(model(),response_delays_s=(0.,10.,20.,30.),disturbance_std_log=.001)
    q=40.
    y=2.
    queue=deque([q]*5,maxlen=5)
    tail=[]
    reviewed=False
    for step in range(180):
        measured=y*(1.3 if step==110 else 1.)
        command=controller.plan_for_flow(2.7,measured,[q,20.])
        reviewed=reviewed or not command['measurement_review']['current_measurement_accepted']
        q=command['flow'][0]
        queue.append(q)
        steady=(2.+.02*(queue[0]-40.))*(.98 if step>=50 else 1.)
        y+=(1.-math.exp(-5./25.))*(steady-y)
        tail.append(abs(y/2.7-1.))
    assert reviewed
    assert np.mean(tail[-12:]) < .01
    assert not command['live_control_ready']
