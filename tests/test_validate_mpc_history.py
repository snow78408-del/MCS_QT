from __future__ import annotations
import numpy as np
import pytest
from backend.pid_control.mpc import output_bias_update
from tools.validate_mpc_history import observer_forecast, scores


def test_kernel_preserves_previous_kalman_update_when_cv_is_off():
    result=output_bias_update(61.,60.,0.,1.,measured_std=0.,validation_error=.1,noise_floor=.25,process_variance=.1)
    gain=1.1/(1.1+.25**2)
    assert result==pytest.approx((gain,(1-gain)*1.1,gain,1.))


def test_observer_cannot_read_future_measurements_or_future_noise():
    planned=np.full(30,60.)
    a=observer_forecast(planned,[61.,62.],[.5,.5],5,.5,noise_aware=True)
    # Future values are not an argument: only completed slices are passed.
    values=[61.,62.]+[1000.]*28;noise=[.5,.5]+[1000.]*28
    b=observer_forecast(planned,values[:2],noise[:2],5,.5,noise_aware=True)
    assert a==b
    with pytest.raises(ValueError):observer_forecast(planned,values,noise,5,.5,noise_aware=True)


def test_missing_past_noise_is_not_replaced_with_future_evidence():
    a=observer_forecast(np.full(30,60.),[61.,62.],[None,None],5,.5,noise_aware=True)
    assert a==60.


def test_group_weighting_does_not_overweight_long_record():
    r=[dict(group='short',error_px=2.)]+[dict(group='long',error_px=0.)]*100
    assert scores(r)['group_weighted_rmse_px']==pytest.approx(np.sqrt(2))
