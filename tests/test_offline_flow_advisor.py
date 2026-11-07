import pytest
from tools.offline_flow_advisor import advise,check_image,METRICS


def bundle():
    d=dict(q1=70,q2=20,window='tail',context='all',support=[65.,70.,75.],mass=[.25,.5,.25],
           mean=70.,p05=65.,p95=75.,coverage=.9,blocks=2)
    return dict(schema='offline-flow-advisor-v1',domain='chip',distribution={'distributions':[d]},
                stages=[dict(d,block='a'),dict(d,block='b')],
                prediction=dict(schema='comprehensive-offline-v1',selected={str(h):dict(name='last',model=None,error_radius=.03) for h in (10,30,60)},flow_model=None,flow_min=[70,20],flow_max=[70,25]),
                image_reference=dict(shape=[5,5],ranges={k:[0.,10.] for k in METRICS}))


def test_missing_image_does_not_create_preferred_setting():
    r=advise(bundle(),domain='chip',target_px=[65,70])
    assert r['preferred_observed_setting'] is None
    assert r['candidates'][0]['probability_given_detected']==.75
    assert r['status']=='state_review_required'


def test_new_domain_and_outside_image_suppress_preference():
    assert advise(bundle(),domain='new',target_px=[65,70])['candidates']==[]
    metrics=dict(shape=[5,5],**{k:20. for k in METRICS})
    r=advise(bundle(),domain='chip',target_px=[65,70],current_metrics=metrics)
    assert r['preferred_observed_setting'] is None
    assert r['image_support']['status']=='outside_reference'
    assert check_image(bundle()['image_reference'],dict(metrics,shape=[6,5]))['status']=='unsupported_shape'


def test_current_forecast_is_separate_from_alternative_rankings():
    metrics=dict(shape=[5,5],**{k:5. for k in METRICS})
    r=advise(bundle(),domain='chip',target_px=[65,70],current_metrics=metrics,
             pre_bins=[70.]*30,completed_bins=[69.,None],q_before=[70,20],q_current=[70,25])
    assert r['preferred_observed_setting']==dict(q1=70,q2=20)
    assert len(r['current_step_forecasts'])==3
    assert all(v['predicted_length_px']==69. for v in r['current_step_forecasts'])
    assert not r['control_authorized']


def test_invalid_interval_and_partial_forecast_inputs_fail():
    with pytest.raises(ValueError):advise(bundle(),domain='chip',target_px=[75,65])
    with pytest.raises(ValueError):advise(bundle(),domain='chip',target_px=[65,70],pre_bins=[70.]*30)
