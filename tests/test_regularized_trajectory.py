from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from backend.pid_control.model_library.regularized_trajectory import (
    RegularizedSettings, default_candidates, equal_chip_rmse, fit_regularized_prior,
    persistence_validation_rows, split_training_captures, validate_partition, validation_predictions, zero_nominal_reference,
)
from backend.pid_control.model_library.trajectory_learning import KernelPrior, NeuralTrajectoryPrior, fit_kernel_prior, replay_sequence
from test_trajectory_learning import sequence


@pytest.fixture
def torch_single_thread():
    torch=pytest.importorskip('torch')
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    yield torch
    torch.set_num_threads(old)


def corpus():
    return [sequence(f'chip{i}',f'capture{i}-{j}',(55.+j*5,20.+j)) for i in range(3) for j in range(3)]


def settings(**kwargs):
    return RegularizedSettings(maximum_iterations=4,checkpoints=(1,2,4),**kwargs)


def test_inner_selection_preserves_entire_captures_and_all_outer_training_chips():
    train,valid=split_training_captures(corpus(),seed=7)
    assert len(train)==6 and len(valid)==3
    assert {s.chip_group for s in train}=={s.chip_group for s in valid}
    assert not {s.source_session for s in train}&{s.source_session for s in valid}
    assert (train,valid)==split_training_captures(corpus(),seed=7)
    with pytest.raises(ValueError,match='three distinct'):
        split_training_captures(corpus()[:2],seed=7)


def test_capture_overlap_and_cross_domain_inner_validation_are_rejected():
    train,valid=split_training_captures(corpus(),seed=7)
    with pytest.raises(ValueError,match='leaked'):
        validate_partition(train,train[:1])
    with pytest.raises(ValueError,match='domains'):
        validate_partition(train,[replace(valid[0],measurement_domain='another')])
    with pytest.raises(ValueError,match='outer training'):
        validate_partition(train,[sequence('outer-test','never-use-this')])


def test_early_stop_is_repeatable_and_selected_state_refits_exactly(torch_single_thread):
    train,valid=split_training_captures(corpus(),seed=7)
    state=torch_single_thread.get_rng_state().clone()
    payload,evidence=fit_regularized_prior(train,settings=settings(),seed=9,validation=valid)
    assert torch_single_thread.equal(state,torch_single_thread.get_rng_state())
    repeated=fit_regularized_prior(train,settings=settings(),seed=9,validation=valid)
    assert (payload,evidence)==repeated
    refit,_=fit_regularized_prior(train,settings=settings(),seed=9,iterations=payload['iterations'])
    for key in ('w1','b1','w2','b2','mean','covariance','loss'):
        assert payload[key]==refit[key]
    assert evidence['selected_iterations'] in {1,2,4}
    assert not evidence['outer_test_used_for_selection'] and not payload['control_authorized']


def test_flow_only_weights_cannot_respond_to_restart_coordinates(torch_single_thread):
    train,valid=split_training_captures(corpus(),seed=3)
    payload,_=fit_regularized_prior(train,settings=settings(flow_only=True),seed=9,validation=valid)
    assert not np.any(np.asarray(payload['w1'])[:,6:])
    model=NeuralTrajectoryPrior(payload)
    a=np.arange(8,dtype=float)/10
    b=a.copy()
    b[6:]=[20.,-30.]
    np.testing.assert_array_equal(model.features(a),model.features(b))


def test_inner_capture_api_does_not_weaken_outer_chip_guard(torch_single_thread):
    train,valid=split_training_captures(corpus(),seed=3)
    payload,_=fit_regularized_prior(train,settings=settings(),seed=9)
    assert validation_predictions(valid[0],payload,method='bayesian_private')
    with pytest.raises(ValueError,match='leaked'):
        replay_sequence(valid[0],NeuralTrajectoryPrior(payload),method='bayesian_private')
    with pytest.raises(ValueError,match='capture-disjoint'):
        validation_predictions(train[0],payload,method='residual_ema')


@pytest.mark.parametrize('method',['bayesian_private','residual_ema'])
def test_validation_is_causal_to_future_commands_and_values(torch_single_thread,method):
    train,valid=split_training_captures(corpus(),seed=3)
    payload,_=fit_regularized_prior(train,settings=settings(),seed=9)
    seq=valid[0]
    changed=replace(seq,lengths_px=seq.lengths_px[:10]+(None,130.,150.)+seq.lengths_px[13:],
                    inputs=seq.inputs+(dict(at_s=115.,flow=[70.,24.]),))
    a=validation_predictions(seq,payload,method=method)
    b=validation_predictions(changed,payload,method=method)
    assert [r['prediction_log_ratio'] for r in a if r['available_through_s']<=100.] == [
        r['prediction_log_ratio'] for r in b if r['available_through_s']<=100.]


def test_equal_chip_weighting_and_regularization_bounds():
    rows=[dict(chip_group='one',sequence_id='s1',error=1.),dict(chip_group='two',sequence_id='s2',error=3.)]
    assert equal_chip_rmse(rows)==equal_chip_rmse(rows+[rows[0]]*10)
    assert equal_chip_rmse(rows)==pytest.approx(np.sqrt(5))
    with pytest.raises(ValueError):
        RegularizedSettings(weight_decay=-1)
    with pytest.raises(ValueError):
        RegularizedSettings(checkpoints=(40,20))
    candidates=default_candidates()
    assert candidates['flow_only'].flow_only
    assert candidates['early_stop'].learning_rate==.008


def test_inner_scoring_numerically_matches_strict_outer_replay():
    train,_=split_training_captures(corpus(),seed=3)
    payload=fit_kernel_prior(train)
    payload['training_sessions']=[s.source_session for s in train]
    seq=sequence('unseen-chip','unseen-capture')
    for mode in ('bayesian_private','residual_ema'):
        inner=validation_predictions(seq,payload,method=mode)
        outer=[r for r in replay_sequence(seq,KernelPrior(payload),method=mode) if r['horizon_s']==30.]
        assert [(r['prediction_log_ratio'],r['error']) for r in inner]==[(r['prediction_log_ratio'],r['error']) for r in outer]
    persisted=persistence_validation_rows(seq)
    outer=[r for r in replay_sequence(seq,KernelPrior(payload),method='persistence') if r['horizon_s']==30.]
    assert [r['error'] for r in persisted]==[r['error'] for r in outer]
    reference=zero_nominal_reference(train)
    assert not np.any(reference['mean'])
    smooth=validation_predictions(seq,reference,method='residual_ema')
    last=0.
    expected=[]
    for i,value in enumerate(seq.lengths_px):
        last=.75*last+.25*np.log(value/seq.baseline_px)
        if i+3<len(seq.lengths_px):
            expected.append(last)
    np.testing.assert_allclose([r['prediction_log_ratio'] for r in smooth],expected,rtol=0,atol=1e-15)
