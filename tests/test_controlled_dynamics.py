from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from backend.pid_control.model_library.controlled_dynamics import (
    DynamicsSpec,calibrate_private,candidate_specs,dynamic_features,fit_dynamic_prior,isolated_step,predict_private,
)
from test_trajectory_learning import sequence


def recorded(chip,uid,after=(70.,20.),gain=.1):
    seq=sequence(chip,uid,after)
    seq=replace(seq,inputs=(dict(at_s=0.,flow=list(after),kind='isolated_recorded_step'),))
    values=tuple(50.*math.exp(gain*dynamic_features(seq,t,DynamicsSpec())[0]) for t in seq.end_times_s)
    return replace(seq,lengths_px=values)


def shared():
    return [recorded(f'chip{i}',f'capture{i}-{j}',after=(60.+j*10,20.+j)) for i in range(3) for j in range(2)]


def test_effective_rc_averages_completed_windows_and_is_causal():
    seq=recorded('x','x')
    x=dynamic_features(seq,10.,DynamicsSpec())
    expected=np.log(70/50)*(1-3*(1-math.exp(-10/30)))
    assert x[0]==pytest.approx(expected,abs=1e-12)
    assert not np.any(dynamic_features(seq,10.,DynamicsSpec(delay_s=10)))
    assert not np.any(dynamic_features(seq,10.,DynamicsSpec(),known_through_s=-1))
    assert dynamic_features(seq,300.,DynamicsSpec(order=2))[0]>x[0]


def test_block_placement_and_nonlinearity_are_distinct():
    seq=recorded('x','x')
    a=dynamic_features(seq,10.,DynamicsSpec(quadratic=True))
    b=dynamic_features(seq,10.,DynamicsSpec(placement='wiener',quadratic=True))
    np.testing.assert_allclose(a[:2],b[:2])
    assert a[2]>b[2]
    assert len(candidate_specs())==36
    with pytest.raises(ValueError):
        DynamicsSpec(tau_s=-1)


def test_nonisolated_or_unqualified_reference_is_not_forced_into_step_model():
    assert not isolated_step(sequence())
    with pytest.raises(ValueError,match='isolated'):
        fit_dynamic_prior([sequence()],DynamicsSpec())
    with pytest.raises(ValueError):
        dynamic_features(recorded('x','x'),5.,DynamicsSpec())


def test_shared_fit_preserves_lineage_and_covariance():
    model=fit_dynamic_prior(shared(),DynamicsSpec())
    np.linalg.cholesky(np.asarray(model['covariance']))
    assert len(model['training_chips'])==3
    assert not model['physical_flow_measured'] and not model['control_authorized']
    with pytest.raises(ValueError,match='unique'):
        fit_dynamic_prior(shared()+[shared()[0]],DynamicsSpec())


def test_private_fit_rejects_shared_chip_and_repeated_source():
    model=fit_dynamic_prior(shared(),DynamicsSpec())
    with pytest.raises(ValueError,match='leaked'):
        calibrate_private(model,[shared()[0]])
    cal=recorded('private','cal')
    with pytest.raises(ValueError,match='distinct'):
        calibrate_private(model,[cal,replace(cal,sequence_id='duplicate')])
    with pytest.raises(ValueError,match='three completed'):
        calibrate_private(model,[replace(cal,lengths_px=(None,)*6+cal.lengths_px[6:])])


def test_private_prefix_cannot_access_later_calibration_or_query_labels():
    model=fit_dynamic_prior(shared(),DynamicsSpec())
    cal=recorded('private','cal',gain=-.2)
    changed=replace(cal,lengths_px=cal.lengths_px[:6]+(500.,)*24)
    a=calibrate_private(model,[cal],seconds=60)
    b=calibrate_private(model,[changed],seconds=60)
    assert a==b and a['observed_windows']==6 and a['information_weight']==pytest.approx(1.)
    query=recorded('private','query',after=(60.,20.))
    assert predict_private(a,query,30)==predict_private(a,replace(query,lengths_px=(None,)*30),30)


def test_query_capture_cannot_appear_in_private_calibration():
    model=fit_dynamic_prior(shared(),DynamicsSpec())
    cal=recorded('private','cal')
    state=calibrate_private(model,[cal])
    with pytest.raises(ValueError,match='entire query'):
        predict_private(state,replace(cal,sequence_id='renamed'),30)


def test_single_input_calibration_does_not_certify_second_input_direction():
    state=calibrate_private(fit_dynamic_prior(shared(),DynamicsSpec()),[recorded('private','cal')])
    supported=predict_private(state,recorded('private','query',after=(60.,20.)),30)
    assert supported['model_supported'] and supported['private_direction_supported']
    unsupported=predict_private(state,recorded('private','other',after=(60.,21.)),30)
    assert not unsupported['model_supported'] and not unsupported['private_direction_supported']
    assert unsupported['query_post_step_observations']==0


def test_private_update_can_recover_opposite_gain_without_averaging_experts():
    model=fit_dynamic_prior(shared(),DynamicsSpec())
    cal=recorded('private','cal',gain=-.2)
    query=recorded('private','query',after=(60.,20.))
    before=predict_private(calibrate_private(model,[]),query,60)['prediction_log_ratio']
    after=predict_private(calibrate_private(model,[cal]),query,60)['prediction_log_ratio']
    assert before>0 and after<0
