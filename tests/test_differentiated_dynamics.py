from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from backend.pid_control.model_library import differentiated_dynamics as dd
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from test_trajectory_learning import sequence


def record(chip,uid,before=(100.,20.),after=(110.,20.),gain=-.3,spec=DynamicsSpec(tau_s=3.)):
    s=replace(sequence(chip,uid,after),initial_flow=before)
    values=tuple(50*math.exp(gain*dd.features(s,t,spec,known_through_s=t)[0]) for t in s.end_times_s)
    return replace(s,lengths_px=values)


def shared():
    rows=[record(f'old{i}',f'old{i}-{j}',before=(55.,20.),after=(q,20.),gain=.1+.1*i)
          for i in range(3) for j,q in enumerate([50.,60.])]
    return dd.train_framework(rows,[DynamicsSpec(tau_s=3.)])


def test_absolute_quadratic_features_distinguish_workpoint_and_keep_history_causal():
    a=record('new','a',before=(50.,20.),after=(60.,20.))
    b=record('new','b',before=(100.,20.),after=(120.,20.))
    spec=DynamicsSpec(tau_s=3.,quadratic=True)
    xa=dd.features(a,30,spec,known_through_s=0);xb=dd.features(b,30,spec,known_through_s=0)
    assert xa[0]==pytest.approx(xb[0]) and xa[2]!=pytest.approx(xb[2])
    later=replace(a,inputs=a.inputs+(dict(at_s=15.,flow=[55.,20.]),))
    np.testing.assert_array_equal(dd.features(later,30,spec,known_through_s=0),xa)


def test_short_measurement_window_averages_the_actual_source_interval():
    spec = DynamicsSpec(tau_s=3.)
    source = record('new', 'short-window', before=(60., 20.), after=(66., 20.), spec=spec)
    feature = dd.features(source, 10., spec, known_through_s=10., window_s=1.5)
    expected = math.log(1.1) * (1 - 3 * (math.exp(-8.5 / 3) - math.exp(-10 / 3)) / 1.5)
    assert feature[0] == pytest.approx(expected, abs=1e-9)
    np.testing.assert_array_equal(dd.features(source, 10., spec, known_through_s=10.),
                                  dd.features(source, 10., spec, known_through_s=10., window_s=10.))


def test_private_identified_region_can_differ_from_shared_prior_region():
    m=dd.specialize(shared(),[record('new','a',after=(90.,20.)),record('new','b')])
    q=record('new','independent',after=(105.,20.))
    p=dd.predict(m,q,60,known_through_s=0)
    assert not p['support_details']['shared_prior_in_range']
    assert p['model_supported'] and p['prediction_log_ratio']<0
    assert p==dd.predict(m,replace(q,lengths_px=(None,)*30),60,known_through_s=0)
    assert dd.validate(m,[q])['passed']
    assert not dd.predict(m,record('new','out',after=(120.,20.)),60,known_through_s=0)['model_supported']
    assert not dd.predict(m,record('new','second',after=(105.,21.)),60,known_through_s=0)['model_supported']


def test_private_fit_is_invariant_to_conflicting_shared_numeric_priors():
    from backend.pid_control.model_library.models import digest

    parent = shared()
    conflicting = {key: value for key, value in parent.items() if key != 'version'}
    conflicting['models'] = [dict(m, mean=[-20., 50.], covariance=[[30., 1.], [1., 40.]],
                                 noise_variance=.25, whole_chip_log_rmse=10.) for m in parent['models']]
    conflicting['version'] = digest(conflicting)
    adaptation = [record('new', 'a', after=(90.,20.)), record('new', 'b')]
    validation = record('new', 'validation', after=(105.,20.))
    original = dd.specialize(parent, adaptation)
    refitted = dd.specialize(conflicting, adaptation)

    assert original['candidates'] == refitted['candidates']
    assert original['parameter_source'] == refitted['parameter_source'] == dd.PRIVATE_PARAMETER_SOURCE
    assert dd.predict(original, validation, 60, known_through_s=0) == dd.predict(refitted, validation, 60, known_through_s=0)
    history = record('new', 'control', after=(100., 20.))
    actions = []
    for model in (original, refitted):
        evidence = dd.validate(model, [validation])
        assert evidence['passed']
        result = dd.propose(model, evidence, history, now_s=30., measured_length_px=50.,
                            target_length_px=49., candidates=[[100., 20.], [105., 20.]])
        actions.append(result['selected']['flow'])
    assert actions == [[105., 20.], [105., 20.]]


def test_compatible_history_changes_the_fitted_prediction_when_enabled():
    parent = shared()
    adaptation = [record('new', 'a', after=(90., 20.)), record('new', 'b')]
    local = dd.specialize(parent, adaptation)
    assisted = dd.specialize(parent, adaptation, use_historical_parameters=True)
    probe = record('new', 'test', after=(105., 20.))
    assert assisted['parameter_source'] == dd.SHARED_ADAPTED_PARAMETER_SOURCE
    assert assisted['historical_source_versions'] == parent['source_versions']
    assert (dd.predict(assisted, probe, 60., known_through_s=60.)['predicted_length_px'] !=
            dd.predict(local, probe, 60., known_through_s=60.)['predicted_length_px'])


def test_saved_sample_duration_is_used_during_dynamic_fit():
    spec = DynamicsSpec(tau_s=3.)
    source = record('new', 'short', before=(60., 20.), after=(66., 20.), spec=spec)
    shortened = replace(source, window_duration_s=1.)
    config = dict(spec=vars(spec))
    x, _ = dd.model_arrays(shortened, config)
    end = source.end_times_s[0]
    np.testing.assert_allclose(x[0], dd.features(source, end, spec, known_through_s=end, window_s=1.))
    assert shortened.version != source.version


def test_reference_hold_never_certifies_action_control():
    parent=shared()
    with pytest.raises(ValueError,match='nonconstant'):
        dd.specialize(parent,[record('new','hold',after=(100.,20.))])
    m=dd.specialize(parent,[record('new','a',after=(90.,20.)),record('new','b')])
    v=dd.validate(m,[record('new','hold',after=(100.,20.))])
    assert not v['passed'] and v['reason']=='no_independent_changed_response'
    with pytest.raises(ValueError,match='changed-response'):
        dd.propose(m,v,record('new','live',after=(100.,20.)),now_s=30,measured_length_px=50,
                   target_length_px=49,candidates=[[105,20]])


def test_private_strength_selection_uses_no_future_windows_or_query_labels():
    parent=shared();cal=[record('new','a',after=(90.,20.)),record('new','b')]
    changed=[replace(s,lengths_px=s.lengths_px[:6]+(500.,)*24) for s in cal]
    a=dd.specialize(parent,cal,through_s=60);b=dd.specialize(parent,changed,through_s=60)
    assert a['candidates']==b['candidates']


def test_nonzero_mpc_proposal_requires_independent_changed_response():
    m=dd.specialize(shared(),[record('new',f'c{i}',after=((90. if i%2==0 else 110.),20.)) for i in range(6)])
    v=dd.validate(m,[record('new','v',after=(105.,20.))])
    p=dd.propose(m,v,record('new','live',after=(100.,20.)),now_s=30,measured_length_px=50,
                 target_length_px=49,candidates=[[100,20],[105,20],[100,21],[120,20]])
    assert p['selected']['flow']==[105,20] and not p['execute']


def test_uncertain_response_sign_keeps_the_current_action():
    m=dd.specialize(shared(),[record('new','a',after=(90.,20.),gain=-.1),record('new','b',gain=-.1)])
    v=dd.validate(m,[record('new','v',after=(105.,20.),gain=-.1)])
    p=dd.propose(m,v,record('new','live',after=(100.,20.)),now_s=30,measured_length_px=50,
                 target_length_px=49,candidates=[[100,20],[105,20]])
    assert p['selected']['flow']==[100,20]


def test_v2_feedback_preserves_absolute_feature_schema_and_frozen_private_model():
    from backend.pid_control.model_library.framework_evolution import evolve_framework
    rows=[record(f'old{i}',f'old{i}-{j}',before=(55.,20.),after=(q,20.),gain=.1+.1*i)
          for i in range(3) for j,q in enumerate([50.,60.])]
    parent=dd.train_framework(rows,[DynamicsSpec(tau_s=3.)])
    calibration=[record('new','a',after=(90.,20.)),record('new','b')]
    m=dd.specialize(parent,calibration);version=m['version']
    result=evolve_framework(parent,rows,calibration)
    assert result['framework']['schema']==dd.SHARED_SCHEMA
    assert result['framework']['feature_schema']=='absolute-log-flow-block-v2'
    assert m['version']==version and m['parent_version']==parent['version']


def test_common_baseline_error_prevents_unbounded_information_from_duplicate_windows():
    prior=dict(mean=[0.],covariance=[[1.]],noise_variance=.01)
    a=dd._fit_observations(prior,[(np.ones((30,1)),np.ones(30))],1.)
    b=dd._fit_observations(prior,[(np.ones((3000,1)),np.ones(3000))],1.)
    assert a.information_weight<2 and b.information_weight<2
    assert b.covariance[0,0]>.0049


def test_reference_windows_and_unvalidated_actuator_direction_do_not_certify_actions():
    m=dd.specialize(shared(),[record('new',f'c{i}',after=((90. if i%2==0 else 110.),20.)) for i in range(6)])
    missing=replace(record('new','missing',after=(105.,20.)),lengths_px=(None,)*29+(50.,))
    assert dd.validate(m,[missing])['reason']=='insufficient_changed_windows'
    v=dd.validate(m,[record('new','v',after=(105.,20.))])
    assert dd.validated_input_direction(v,record('new','same_axis',after=(95.,20.)))
    assert not dd.validated_input_direction(v,record('new','other_axis',after=(100.,21.)))


def test_prediction_horizon_covers_identified_slow_dynamics_without_changing_explicit_budget():
    spec=DynamicsSpec(tau_s=90.)
    rows=[record(f'old{i}',f'old{i}-{j}',before=(55.,20.),after=(q,20.),spec=spec)
          for i in range(3) for j,q in enumerate([50.,60.])]
    parent=dd.train_framework(rows,[spec])
    cal=[record('new',f'c{i}',after=((90. if i%2==0 else 110.),20.),spec=spec) for i in range(6)]
    model=dd.specialize(parent,cal);v=dd.validate(model,[record('new','v',after=(105.,20.),spec=spec)])
    context=dict(now_s=30,measured_length_px=50,target_length_px=49,candidates=[[100.,20.],[105.,20.]])
    history=record('new','live',after=(100.,20.),spec=spec)
    assert dd.propose(model,v,history,**context)['horizon_steps']==27
    assert dd.propose(model,v,history,**context,horizon_steps=6)['horizon_steps']==6


def test_different_measurement_definition_transfers_structure_and_relearns_numeric_gains():
    parent=shared()
    generator=dd.structural_transfer(parent,'new-optical-extractor','reviewed_optical_candidate')
    assert generator['training_chips']==[] and generator['structure_source_version']==parent['version']
    assert not generator['direct_mpc_supported']
    assert all(not np.any(m['mean']) for m in generator['models'])
    calibration=[replace(record('new',f'new-{i}',after=((90. if i%2==0 else 110.),20.),gain=-.8),
                         measurement_domain='new-optical-extractor',quality_scope='reviewed_optical_candidate') for i in range(6)]
    model=dd.specialize(generator,calibration)
    check=replace(record('new','new-v',after=(105.,20.),gain=-.8),measurement_domain='new-optical-extractor',quality_scope='reviewed_optical_candidate')
    validation=dd.validate(model,[check])
    assert validation['passed'] and model['transfer_mode']=='dynamic_structure_only_no_cross_domain_numeric_gains'
    history=replace(check,sequence_id='control',source_session='control',inputs=())
    result=dd.propose(model,validation,history,now_s=30,measured_length_px=50,target_length_px=49,
                      candidates=[[100.,20.],[105.,20.]])
    assert result['selected']['flow']==[105.,20.]


def test_chip_that_contributed_to_shared_framework_uses_chip_excluded_prior():
    rows=[record(f'old{i}',f'old{i}-{j}',before=(55.,20.),after=(q,20.),gain=.1+.1*i)
          for i in range(3) for j,q in enumerate([50.,60.])]
    parent=dd.train_framework(rows,[DynamicsSpec(tau_s=3.)])
    calibration=[record('old0','fresh-a',after=(90.,20.)),record('old0','fresh-b')]
    model=dd.specialize(parent,calibration)
    assert model['shared_prior_excluded_current_chip']
    assert 'old0' not in model['shared_training_chips']
    assert not set(model['shared_training_sessions'])&{'old0-0','old0-1'}
