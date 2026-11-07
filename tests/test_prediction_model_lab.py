from __future__ import annotations

import numpy as np
import pytest
from tools.prediction_model_lab import curve,fit_dynamic,rolling,forecast_from_history


def test_fit_recovers_known_grid_response():
    model=dict(kind='fopdt',gain=-.3,tau_s=20.,delay_s=10.)
    blocks=[dict(role='training',base=70.,q_before=a,q_after=b,post=curve(model,70,a,b).tolist()) for a,b in [(20,25),(25,20)]]
    fitted=fit_dynamic(blocks)
    assert fitted['gain']==pytest.approx(-.3)
    assert fitted['tau_s']==20 and fitted['delay_s']==10


def test_fitting_validation_role_rejected():
    with pytest.raises(ValueError,match='training'): fit_dynamic([dict(role='prospective_validation')])


def test_future_outcomes_cannot_change_already_issued_predictions():
    y=np.arange(30.)+70;p=np.ones(30)*70
    for h in (1,3,6):
        for mode in ('open','last','residual','clipped_residual'):
            original=rolling(y,p,70,h,mode);altered=y.copy();altered[8:]+=1000
            assert np.array_equal(original[:9],rolling(altered,p,70,h,mode)[:9])


def test_missing_observation_holds_state_and_clipping_limits_spike():
    y=np.full(30,np.nan);y[0]=170;p=np.full(30,70.)
    r=rolling(y,p,70,1,'clipped_residual')
    assert r[0]==70 and np.all(r[1:]==70.5)


def test_zero_step_has_no_directional_response_and_scope_guard():
    m=dict(kind='directional',up=dict(kind='fopdt',gain=-.2,tau_s=10),down=dict(kind='fopdt',gain=-.4,tau_s=20))
    assert np.all(curve(m,70,20,20)==70)
    with pytest.raises(ValueError):curve(m,70,20,30)


def test_callable_history_matches_replay_without_future_observations():
    model=dict(kind='fopdt',gain=-.3,tau_s=20.,delay_s=10.)
    package=dict(schema='local-q2-prediction-candidates-v1',q1_fixed=70,models={'m':model})
    completed=[70.,69.,None,68.]
    result=forecast_from_history(package,model_name='m',base=70,q_before=20,q_after=25,completed_bins=completed,horizon_s=30,mode='residual')
    y=np.full(30,np.nan);y[:4]=completed
    assert result['predicted_length_px']==rolling(y,curve(model,70,20,25),70,3,'residual')[4]
    assert result['target_interval_s']==[60,70] and result['missing_completed_bins']==1
    with pytest.raises(ValueError,match='outside'):
        forecast_from_history(package,model_name='m',base=70,q_before=20,q_after=25,completed_bins=[70.]*29,horizon_s=30)
