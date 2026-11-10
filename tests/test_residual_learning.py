from __future__ import annotations

import numpy as np
import pytest

from backend.pid_control.residual_learning import ResidualHistory,LearnedResidual,fit_residual
from tools.train_control_residual import samples
from test_predictive_feedback import predictive
from test_commissioning_mpc import measurement


def test_features_only_use_completed_residuals_and_actual_time_spacing():
    h=ResidualHistory()
    for t,r in [(0.,1.),(10.,2.),(30.,4.)]:h.add(t,r)
    x=h.features(nominal_change=.3,horizon_s=30.)
    assert x[0]==4. and x[2]==1. and x[3]==1. and x[-1]==3.
    with pytest.raises(ValueError):h.add(30.,9.)


@pytest.mark.parametrize('width',[0,4])
def test_training_and_safe_numeric_export_preserve_predictions(width):
    rng=np.random.default_rng(7);x=rng.normal(size=(80,7));y=.2*x[:,0]-.1*x[:,1]
    model=fit_residual(x,y,np.ones(80),ridge=.1,width=width,epochs=10)
    restored=LearnedResidual.from_dict(model.to_dict())
    np.testing.assert_allclose(model.predict_increment(x),restored.predict_increment(x),atol=1e-12)
    assert np.mean(abs(model.predict_increment(x)-y))<np.mean(abs(y))
    bad=model.to_dict();bad['output_unit']='pixels'
    with pytest.raises(ValueError):LearnedResidual.from_dict(bad)


def test_future_label_changes_do_not_modify_past_query_features():
    records=[dict(uid='trial',date='20261030',training_dates=['20261026'],time_s=5.+10*i,
        predicted_conditional_um=70.+.1*i,observed_conditional_um=70.+.2*i) for i in range(8)]
    before=samples(records)
    records[-1]['observed_conditional_um']+=3.
    after=samples(records)
    key=lambda r:(r['time_s'],r['horizon_s'])
    a={key(r):r for r in after}
    for row in before:
        assert row['x']==a[key(row)]['x']
    assert any(row['y']!=a[key(row)]['y'] for row in before)
    records[0]['training_dates']=['20261030']
    with pytest.raises(ValueError):samples(records)


def test_learned_dynamic_increment_is_bounded_and_optional_in_mpc():
    c=predictive()
    model=LearnedResidual(np.zeros(7),np.ones(7),100.,1.,np.zeros(7),nominal_kind='steady_diameter_fopdt')
    c.learned_residual=model
    for i in range(3):
        start=60.+10*i;end=start+10.
        c,command=c.propose_at(measurement(current_diameter_um=76.,frame_id=i+1),
            window_start=start,window_end=end,decision_at=end)
        assert not command.freeze_feedback,command.reason
    assert max(abs(np.array(c.last_feedback['learned_horizon_increment_um'])))<=.1+1e-9
    learned=np.array(c.last_feedback['learned_horizon_increment_um'])
    assert learned[0]>0 and learned[2]>0
    np.testing.assert_array_equal(learned[[1,3,4,5,6,7]],0.)
    assert c.update_input(measurement()).freeze_feedback


def test_learned_forecast_is_relative_to_ema_not_a_second_pi_bias():
    c=predictive(proportional=0.,integral_per_second=0.)
    c.integral_bias=1.
    c.learned_residual=LearnedResidual(np.zeros(7),np.ones(7),0.,1.,np.zeros(7),
        nominal_kind='steady_diameter_fopdt')
    for i in range(3):
        start=60.+10*i
        c,command=c.propose_at(measurement(current_diameter_um=76.,frame_id=i+1),
            window_start=start,window_end=start+10.,decision_at=start+10.)
        assert not command.freeze_feedback,command.reason
    np.testing.assert_allclose(c.last_feedback['learned_horizon_increment_um'],0.,atol=1e-10)


def test_long_mpc_time_grid_does_not_treat_third_sample_as_a_trained30_second_query():
    c=predictive(minimum_prediction_horizon_s=200.)
    c.learned_residual=LearnedResidual(np.zeros(7),np.ones(7),100.,1.,np.zeros(7),nominal_kind='steady_diameter_fopdt')
    for i in range(3):
        start=60.+10*i
        c,command=c.propose_at(measurement(current_diameter_um=76.,frame_id=i+1),
            window_start=start,window_end=start+10.,decision_at=start+10.)
        assert not command.freeze_feedback
    learned=np.array(c.last_feedback['learned_horizon_increment_um'])
    assert learned[0]>0
    np.testing.assert_array_equal(learned[1:],0.)
