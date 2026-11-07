import numpy as np
import pytest

from tools.research_local_vision import texture_features,standardized,balanced_ridge


def test_texture_blank_and_low_contrast_are_finite():
    f=texture_features(np.full((24,720),100,dtype=np.uint8))
    assert f.shape==(142,) and np.isfinite(f).all()
    assert not f.any()
    with pytest.raises(ValueError):texture_features(np.full((24,720),np.nan))


def test_scaling_uses_training_only_and_does_not_mutate_inputs():
    train=np.array([[1.,2],[3.,4]])
    before=train.copy()
    x,a=standardized(train,np.array([[2.,3]]))
    y,b=standardized(train,np.array([[2.,3],[1e9,1e9]]))
    np.testing.assert_equal(x,y);np.testing.assert_equal(a,b[:1]);np.testing.assert_equal(train,before)


def test_balanced_ridge_does_not_bias_symmetric_query_to_larger_class():
    train=np.array([[1.,0]]*10+[[0.,1]])
    classes,scores=balanced_ridge(train,['a']*10+['b'],np.array([[1.,1.]]))
    assert classes==['a','b']
    np.testing.assert_allclose(scores[0,0],scores[0,1],atol=1e-8)


def test_invalid_training_data_rejected():
    with pytest.raises(ValueError):balanced_ridge(np.ones((2,3)),['a'],np.ones((1,3)))
