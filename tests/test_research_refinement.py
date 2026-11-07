import numpy as np
import pytest

from tools.research_refinement import class_scores, trailing_median, robust_damped_trend


def test_median_is_causal_and_does_not_fill_missing_bins():
    x=np.arange(30,dtype=float)+50
    x[10]=np.nan
    original=x.copy();a=trailing_median(x)
    x[20:]=1000;b=trailing_median(x)
    np.testing.assert_equal(a[:20],b[:20])
    assert np.isnan(a[10]) and a[5]==54
    assert np.isnan(original[10])


def test_constant_history_stays_constant_and_bad_coverage_rejected():
    np.testing.assert_allclose(robust_damped_trend(np.full(30,80.)),80.)
    p=np.full(30,80.);p[-3:]=np.nan
    with pytest.raises(ValueError):robust_damped_trend(p)


def test_class_prototypes_do_not_weight_repeated_majority_samples():
    x=np.array([[1.,0],[0,1]])
    classes,a=class_scores(x,['a','b'],np.array([[.5,.5]]),'prototype')
    other,b=class_scores(np.repeat(x,[10,1],axis=0),['a']*10+['b'],np.array([[.5,.5]]),'prototype')
    assert classes==other
    np.testing.assert_allclose(a,b)


def test_classifier_rejects_nonfinite_features():
    with pytest.raises(ValueError):class_scores(np.array([[np.nan,1]]),['a'],np.ones((1,2)),'prototype')
