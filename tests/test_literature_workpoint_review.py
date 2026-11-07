import pytest

from tools.literature_workpoint_review import window_quality, rank_measured_points, compare_forecasts


def test_small_cv_does_not_hide_sustained_drift():
    q=window_quality([100+i for i in range(12)])
    assert q['temporal_cv_percent']<10
    assert not q['accepted'] and 'drift' in q['reason']


def test_missing_time_slots_are_not_compressed():
    q=window_quality([100,None,None,103,None,None,106],minimum_coverage=.4,maximum_drift_percent_min=100)
    assert q['drift_percent_min']==pytest.approx(6/103*100)
    assert not window_quality([100]*6+[None]*6)['accepted']


def test_bad_measurements_do_not_become_zero_size():
    assert window_quality([None]*12)['center'] is None
    with pytest.raises(ValueError): window_quality([100,0,100])


def point(name,center,domain='a',flow=(70,20),boundary=False):
    return dict(id=name,domain=domain,unit='candidate_px',flow=flow,boundary=boundary,
                quality=window_quality([center]*12))


def test_ranking_rejects_different_domain_boundary_and_invalid_ratio():
    result=rank_measured_points([point('other',100,'b'),point('thread',100,boundary=True),
                                point('bad',100,flow=(39,20)),point('best',101)],
                               target=100,domain='a',unit='candidate_px')
    assert result['best_measured']['id']=='best' and len(result['rejected'])==3
    assert result['control_authorized'] is False and result['confirmed_target'] is False


def test_quality_precedes_merely_matching_the_target():
    p=point('unstable',100)
    p['quality']=window_quality([95+i for i in range(12)])
    result=rank_measured_points([p,point('steady',103)],target=100,domain='a',unit='candidate_px')
    assert result['best_measured']['id']=='steady'


def test_same_workpoint_score_is_order_independent():
    points=[point('a',100),point('b',103)]
    kwargs=dict(target=100,domain='a',unit='candidate_px')
    assert rank_measured_points(points,**kwargs)==rank_measured_points(points[::-1],**kwargs)


def test_all_forecast_methods_share_targets_and_do_not_cross_stages():
    stages=[dict(date='20261030',block='a',bins={'main':[dict(value=70)]*30}),
            dict(date='20261030',block='b',bins={'main':[dict(value=90)]*30})]
    rows=compare_forecasts(stages)
    assert len(rows)==12 and all(r['group_equal_rmse_px']==0 for r in rows)
    for h in (10,30,60):assert len({r['targets'] for r in rows if r['horizon_s']==h})==1
