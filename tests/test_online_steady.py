import hashlib
import math

import numpy as np
import pytest

from backend.pid_control.model_library.online_steady import OnlineSteadyBelief
from backend.pid_control.model_library.steady_specialization import SteadyNode, specialize, train_framework


def model():
    nodes=[SteadyNode('chip','L/W',(q,20.),2.5+.002*q,.005,
        (hashlib.sha256(str(q).encode()).hexdigest(),),'synthetic') for q in (40.,50.,60.,70.,80.,90.)]
    return specialize(train_framework([nodes]),nodes)


def test_supplied_optical_uncertainty_reduces_updates_without_disappearing_on_quiet_holds():
    precise=OnlineSteadyBelief(model(),(25.,),5.,review_outliers=False)
    uncertain=OnlineSteadyBelief(model(),(25.,),5.,review_outliers=False)
    for belief in (precise,uncertain):
        belief.observe(2.62,60.)
        belief.remember(2.62,60.)
    precise.observe(2.72,60.)
    uncertain.observe(2.72,60.,measurement_std_log=.1)
    assert uncertain.filtered_measurement < precise.filtered_measurement
    for _ in range(40):
        uncertain.remember(2.72,60.)
        uncertain.observe(2.72,60.,measurement_std_log=.1)
    assert uncertain.evidence['effective_observation_noise_log']==.1
    assert all(b.noise_variance==pytest.approx(.01) for b in uncertain.beliefs)
    assert uncertain.held_observation is None
    assert uncertain.stationary_observation['noise_log']==.1
    uncertain.remember(2.72,60.)
    uncertain.observe(2.72,60.)
    assert uncertain.evidence['supplied_optical_std_log'] is None
    assert uncertain.effective_noise==uncertain.noise


@pytest.mark.parametrize('uncertainty',[True,0.,-.1,.501,float('nan'),float('inf')])
def test_invalid_optical_uncertainty_does_not_mutate_observer(uncertainty):
    belief=OnlineSteadyBelief(model(),(25.,),5.)
    with pytest.raises(ValueError,match='standard deviation'):
        belief.observe(2.7,60.,measurement_std_log=uncertainty)
    assert not belief.initialized and belief.updates==0


def test_constant_input_never_claims_excited_dynamic_identification():
    belief=OnlineSteadyBelief(model(),(7.,25.,60.),5.)
    for _ in range(30):
        belief.observe(2.7,60.)
        belief.remember(2.7,60.)
    assert belief.updates==29
    assert belief.active
    assert not belief.input_excited
    assert not belief.evidence['independently_validated']


def test_causal_response_updates_learn_changed_private_gain():
    belief=OnlineSteadyBelief(model(),(7.,25.,60.),5.)
    y=2.7
    for q in np.tile([40.,90.,50.,80.,60.,70.],15):
        belief.remember(y,float(q))
        y+=(1.-math.exp(-5./25.))*((3.-.004*q)-y)
        belief.observe(y,float(q))
    assert belief.active
    prediction=belief.curve(np.array([50.,70.,80.]))
    np.testing.assert_allclose(prediction,3.-.004*np.array([50.,70.,80.]),rtol=.015)


def test_unacknowledged_action_is_not_used_to_train_and_states_are_independent():
    a=OnlineSteadyBelief(model(),(7.,25.,60.),5.)
    b=OnlineSteadyBelief(model(),(7.,25.,60.),5.)
    a.remember(2.7,60.)
    a.observe(2.8,65.)
    assert a.updates==0
    assert a.last_status=='actual_input_differs_from_pending_command'
    assert b.evidence['status']=='no_acknowledged_transition'
    with pytest.raises(ValueError,match='hull'):
        a.observe(2.8,100.)


def test_missing_measurements_advance_delays_without_learning_or_stationary_samples():
    belief=OnlineSteadyBelief(model(),(7.,25.,60.),5.,response_delays_s=(0.,10.,20.))
    for _ in range(25):
        belief.observe(2.62,60.)
        belief.remember(2.62,60.)
    before=belief.updates
    losses=belief.likelihood_loss.copy()
    for _ in range(4):
        belief.observe_missing(60.)
    assert belief.updates==before
    np.testing.assert_array_equal(belief.likelihood_loss,losses)
    assert belief.measurement_review['missing_samples']==4
    assert not belief.measurement_review['current_measurement_available']
    assert belief.stationary_observation is None
    assert belief.acknowledged_input_history==(60.,)*5
    belief.observe(2.62,60.)
    assert belief.updates==before+1
    assert belief.measurement_review['current_measurement_available']


def test_missing_measurement_with_different_acknowledged_input_resets_delay_history():
    belief=OnlineSteadyBelief(model(),(25.,),5.,response_delays_s=(0.,10.))
    belief.observe(2.6,50.)
    belief.remember(2.6,60.)
    belief.observe_missing(70.)
    assert belief.updates==0
    assert belief.acknowledged_input_history==(70.,)*3
    assert not belief._held_samples


def test_steady_distribution_includes_time_constant_disagreement():
    belief = OnlineSteadyBelief(model(), (7., 25., 60.), 5.)
    mean, variance = belief.steady_log_distribution(60.)
    assert math.exp(mean) == pytest.approx(2.62)
    assert variance > 0
    belief.beliefs[0].mean[3] += .1
    changed_mean, changed_variance = belief.steady_log_distribution(60.)
    assert changed_mean > mean
    assert changed_variance > variance
    with pytest.raises(ValueError, match='hull'):
        belief.steady_log_distribution(100.)


def test_held_feedback_estimates_measurement_noise_from_acknowledged_observations():
    private = model()
    private['noise_log'] = .15
    belief = OnlineSteadyBelief(private, (7.,25.,60.), 5.)
    for _ in range(30):
        belief.observe(2.7,60.)
        belief.remember(2.7,60.)
    assert belief.noise == pytest.approx(.003)
    assert belief.evidence['calibration_noise_log'] == .15
    assert belief.evidence['held_input_noise_estimates'] > 0
    assert not belief.input_excited


def test_changing_or_unacknowledged_inputs_do_not_supply_a_held_noise_estimate():
    belief = OnlineSteadyBelief(model(), (7.,25.,60.), 5.)
    for index in range(30):
        q = 50. if index%2 else 70.
        belief.remember(2.7,q)
        belief.observe(2.7,q)
    assert belief.evidence['held_input_noise_estimates'] == 0
    belief.remember(2.7,60.)
    belief.observe(2.7,65.)
    assert not belief._held_samples and belief._held_input is None


def test_actual_held_measurement_variation_keeps_a_positive_noise_estimate():
    belief = OnlineSteadyBelief(model(), (7.,25.,60.), 5.)
    rng = np.random.default_rng(44)
    measured = 2.7
    for _ in range(80):
        previous = measured
        measured = 2.7*math.exp(float(rng.normal(0.,.05)))
        belief.remember(previous,60.)
        belief.observe(measured,60.)
    assert .015 < belief.noise < .1
    assert belief.evidence['held_input_noise_estimates'] > 0


def test_small_acknowledged_input_jitter_preserves_bounded_stationary_evidence():
    belief = OnlineSteadyBelief(model(), (7.,25.,60.), 5.)
    for index in range(30):
        q = 60.+(.01 if index%2 else -.01)
        belief.remember(2.7,q)
        belief.observe(2.7,q)
    observation = belief.stationary_observation
    assert observation is not None
    assert observation['input'] == pytest.approx(60.)
    assert observation['input_span'] <= belief.evidence['held_input_tolerance']
    belief.remember(2.7,60.)
    belief.observe(2.7,60.01)
    assert belief.last_status == 'actual_input_differs_from_pending_command'
    assert belief.stationary_observation is None


def test_held_mean_retains_a_drift_check_and_acknowledged_input_window():
    belief=OnlineSteadyBelief(model(),(7.,25.,60.),5.,response_delays_s=(0.,10.,20.))
    rng=np.random.default_rng(13)
    for _ in range(50):
        measured=2.7*math.exp(float(rng.normal(0.,.002)))
        belief.remember(measured,60.)
        belief.observe(measured,60.)
    observed=belief.held_observation
    assert observed is not None and observed['samples']==12
    assert observed['drift_log']<=observed['drift_allowance_log']
    belief.remember(2.7,65.)
    belief.observe(2.7,65.)
    assert belief.held_observation is None
