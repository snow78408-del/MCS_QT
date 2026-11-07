from copy import deepcopy

import numpy as np
import pytest

from tools.comprehensive_model_lab import features, fit, predict_row, predict_package, FAMILIES


def context() -> dict:
    return dict(pre=np.linspace(69.,70.,30),base=70.,q0=np.array([70.,20.]),q1=np.array([70.,25.]),pre_quality=.8)


def test_all_features_are_invariant_to_pixel_scale():
    p=context();history=np.array([69.,np.nan,68.])
    scaled=dict(p,pre=p['pre']*2,base=140.)
    for family in FAMILIES:
        np.testing.assert_allclose(features(p,history,[.8,.0,.7],30,family),features(scaled,history*2,[.8,.0,.7],30,family),atol=1e-12)


def test_feature_api_ignores_future_outcome_even_if_context_contains_it():
    p=context();p['post']=np.full(30,70.)
    before=features(p,np.array([69.,68.]),[.9,.8],60,'quality')
    p['post'][:]=9999.
    np.testing.assert_array_equal(before,features(p,np.array([69.,68.]),[.9,.8],60,'quality'))


def test_group_weighting_is_not_changed_by_duplicating_one_group():
    rows=[dict(group=g,actual=y,base=70.,anchor=70.,x={'separate':np.array([1.,x,0.])})
          for g,x,y in [('a',-.2,72.),('a',-.1,71.),('b',.1,69.),('b',.2,68.)]]
    first=fit(rows,'separate','relative',1.)
    second=fit(rows+deepcopy(rows[:2]),'separate','relative',1.)
    np.testing.assert_allclose(first['coefficients'],second['coefficients'],atol=1e-12)
    assert predict_row(first,rows[0])==pytest.approx(predict_row(second,rows[0]))


def test_unseen_hierarchical_group_predicts_shared_component_only():
    p=context();x=features(p,np.array([69.]),[.8],10,'hierarchical')
    rows=[dict(group=g,actual=y,base=70.,anchor=70.,x={'hierarchical':x}) for g,y in [('a',65.),('b',75.)]]
    model=fit(rows,'hierarchical','relative',1.)
    assert 65 < predict_row(model,rows[0]) < 75


def test_interface_domain_and_missing_baseline_validation():
    package=dict(schema='comprehensive-offline-v1',selected={'10':dict(name='last',model=None,error_radius=.03)},flow_model=None,flow_min=[50,15],flow_max=[100,30])
    result=predict_package(package,q_before=[70,20],q_after=[110,20],pre_bins=[70.]*30,completed_bins=[69.,None])
    assert result['predicted_length_px']==69.
    assert result['outside_training_flow_bounds']
    assert result['target_interval_s']==[20,30]
    with pytest.raises(ValueError):
        predict_package(package,q_before=[70,20],q_after=[70,25],pre_bins=[None]*30,completed_bins=[])
