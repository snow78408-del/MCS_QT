import numpy as np

from tools.research_followup import group_nearest, horizon_errors


def test_nearest_excludes_same_group_even_when_identical():
    assert group_nearest([[1,0],[1,0],[0,1]],['a','a','b'],['x','x','y']) == ['y','y','x']


def test_horizons_use_common_valid_bins_and_keep_bias():
    actual=np.ones(30)
    first=np.ones(30)*3
    second=np.ones(30);second[0]=np.nan
    r=horizon_errors(actual,dict(first=first,second=second))
    assert r['first']['early']==dict(n=9,rmse=2.,bias=2.)
    assert r['second']['early']['n']==9
    assert r['first']['late']['n']==10
