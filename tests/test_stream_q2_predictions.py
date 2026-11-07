from __future__ import annotations

from copy import deepcopy
import numpy as np
import pytest
from tools.stream_q2_predictions import OfflineStepPredictor
from tools.prediction_model_lab import rolling


def package():
    return dict(schema='local-q2-prediction-candidates-v1',q1_fixed=70,sample_period_s=10,
                rolling=dict(alpha=.25,clipped_innovation_px=2.),models={name:dict(kind='fopdt',gain=-.3,tau_s=20.)
                for name in ('plateau_directional','frozen_first_order','frozen_fir')})


@pytest.mark.parametrize('q0,q1',[(20,25),(25,20),(20,20)])
def test_stream_matches_batch_with_missing_and_spikes(q0,q1):
    e=OfflineStepPredictor(package(),base=70,q_before=q0,q_after=q1)
    y=np.linspace(70,74,30);y[5:8]=np.nan;y[15]=95
    rows=[]
    for i,v in enumerate(y):
        rows.extend(e.forecasts());e.observe(i,None if np.isnan(v) else float(v))
    assert e.forecasts()==[]
    for h,(name,mode) in e.policy.items():
        assert np.allclose([r['predicted_length_px'] for r in rows if r['horizon_s']==h],rolling(y,e.planned[name],70,h//10,mode))


def test_invalid_update_does_not_advance_or_mutate():
    e=OfflineStepPredictor(package(),base=70,q_before=20,q_after=25);old=e.forecasts()
    for index,value in [(1,70),(0,-1),(0,float('nan')),(True,70),(0,True)]:
        with pytest.raises(ValueError):e.observe(index,value)
        assert e.forecasts()==old


def test_missing_flags_and_recovery():
    e=OfflineStepPredictor(package(),base=70,q_before=25,q_after=20)
    e.observe(0,None);e.observe(1,None)
    assert e.forecasts()[0]['consecutive_missing_bins']==2
    assert e.forecasts()[0]['observation_status']=='missing_recent'
    e.observe(2,73)
    assert e.forecasts()[0]['predicted_length_px']==73
    assert e.forecasts()[0]['consecutive_missing_bins']==0


def test_caller_cannot_mutate_model_and_sessions_are_isolated():
    p=package();e=OfflineStepPredictor(p,base=70,q_before=20,q_after=25);old=deepcopy(e.forecasts())
    p['models']['plateau_directional']['gain']=100
    assert e.forecasts()==old
    other=OfflineStepPredictor(package(),base=70,q_before=20,q_after=25)
    e.observe(0,90)
    assert other.forecasts()==old


def test_rejects_incompatible_runtime_configuration():
    p=package();p['rolling']['alpha']=.5
    with pytest.raises(ValueError):OfflineStepPredictor(p,base=70,q_before=20,q_after=25)
    with pytest.raises(ValueError):OfflineStepPredictor(package(),base=70,q_before=20,q_after=25,q1=60)
