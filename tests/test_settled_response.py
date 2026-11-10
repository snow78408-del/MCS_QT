from __future__ import annotations

import copy

import numpy as np
import pytest

from backend.pid_control.settled_response import assess_settled_response
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter
from test_prediction_feedback import hybrid


def window(flows, mean, start, epoch):
    periods = []
    for i in range(6):
        value = mean + (.02 if i % 2 else -.02)
        periods.append(dict(index=i, epoch=epoch, q1=flows[0], q2=flows[1],
            complete=True, mean_um=value, cv_percent=1.5, invalid_fraction=0., valid_frames=1000,
            mean_length_px=plug_length_px_from_equivalent_diameter(value,50.,50.)/1.5,
            window_start=start+i*10, window_end=start+(i+1)*10,
            source_start=start+i*10+.01, source_end=start+(i+1)*10-.01, max_source_gap_s=.011))
    values=np.array([p['mean_um'] for p in periods])
    sd=float(np.sqrt(np.mean((values*.015)**2+(values-values.mean())**2)))
    return dict(periods=periods, mean_length_px=float(np.mean([p['mean_length_px'] for p in periods])),
        metrics=dict(mean_um=float(values.mean()),combined_cv_percent=100*sd/values.mean()))


@pytest.fixture
def pair():
    return dict(before=window((60.,22.),75.,0.,1), after=window((61.,22.),75.13,155.,2),
        before_flows=(60.,22.), after_flows=(61.,22.), transaction_started=61.,
        transaction_completed=65., not_before=155.)


def test_weak_mixed_response_is_retained_without_fitting_channel_gains(pair):
    result=assess_settled_response(**pair)
    assert result['observed_delta_um']==pytest.approx(.13)
    assert not result['response_resolved']
    assert result['input_excitation_rank']==1
    assert not result['separate_channel_gains_identifiable']
    assert result['independent_droplet_count'] is None
    assert not result['resolution_is_confidence_interval']


def test_even_a_resolved_single_step_cannot_identify_two_gains(pair):
    pair['after']=window((61.,22.),79.,155.,2)
    result=assess_settled_response(**pair)
    assert result['response_resolved'] and not result['separate_channel_gains_identifiable']


@pytest.mark.parametrize('cv,accepted', [(9., True), (10., True), (10.01, False)])
def test_experimental_controller_window_shares_ten_percent_cv_limit(cv, accepted):
    from backend.pid_control.settled_response import _window
    evidence=window((60.,22.),75.,0.,1)
    for p in evidence['periods']:
        p.update(mean_um=75.,cv_percent=cv)
    if accepted:
        values,sd=_window(evidence,(60.,22.))
        assert values.mean()==75.
        assert sd/values.mean()*100==pytest.approx(cv)
    else:
        with pytest.raises(ValueError,match='has not settled'):
            _window(evidence,(60.,22.))


@pytest.mark.parametrize('problem', ['wait','preoverlap','flow','gaps','cv','drift','nan','incomplete','no_step','length'])
def test_invalid_or_noncausal_windows_do_not_change_controller(pair,problem):
    c=hybrid()
    old=copy.deepcopy(c.anchor)
    if problem=='wait':pair['not_before']=156.
    if problem=='preoverlap':pair['transaction_started']=58.
    if problem=='flow':pair['after']['periods'][2]['q1']=60.
    if problem=='gaps':pair['after']['periods'][2]['max_source_gap_s']=1.
    if problem=='cv':pair['after']['periods'][2]['cv_percent']=30.
    if problem=='drift':
        for i,p in enumerate(pair['after']['periods']):p['mean_um']=70.+i
    if problem=='nan':pair['after']['periods'][2]['mean_um']=float('nan')
    if problem=='incomplete':pair['after']['periods'].pop()
    if problem=='no_step':
        pair['after_flows']=pair['before_flows']
        for p in pair['after']['periods']:p['q1']=60.
    if problem=='length':pair['after']['mean_length_px']+=5.
    with pytest.raises(ValueError):c.observe_settled_response(**pair)
    assert c.anchor==old and c.last_response=={}


def test_valid_settled_response_reanchors_at_readback_without_changing_gains_or_timing(pair):
    c=hybrid()
    coefficients=c.adapter.coefficients.copy()
    c._target_revision=78.
    c.feedback_integral[:]=.5
    result=c.observe_settled_response(**pair)
    assert result['anchor_updated'] and not result['gains_updated'] and not result['timing_updated']
    assert (c.anchor.q1,c.anchor.q2)==(61.,22.)
    assert c.anchor.length_px==pair['after']['mean_length_px']
    assert c.steady_diameter(np.array([61.,22.]))==pytest.approx(75.13, abs=.001)
    assert np.array_equal(c.adapter.coefficients,coefficients)
    assert c.adapter.tau==30. and c.adapter.delay==0.
    assert c._target_revision is None and np.array_equal(c.feedback_integral,[0.,0.])
    assert not c.evidence['formal_mpc_qualified']
    with pytest.raises(ValueError,match='repeated'):
        c.observe_settled_response(**pair)
