from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from backend.optimization.level_set import ActiveRangeLearner,RangeEvidence,disconnected_components
from tools.range_noisy_search_lab import config


def row(q1=60.,q2=20.,name='a',**kwargs):
    return RangeEvidence(q1,q2,70.,2.,.02,.02,.1,.002,name,'synthetic',**kwargs)


def test_empty_range_is_unknown_and_never_certified_as_unreachable():
    learner=ActiveRangeLearner(config(),domain_id='synthetic')
    result=learner.predict([[60.,20.],[70.,20.]])
    assert result['labels']==['unresolved']*2 and not result['mpc_authorized']
    assert learner.suggest([[60.,20.]])['next_point']==[60.,20.]


def test_bad_measurement_and_nonindependent_windows_cannot_become_physical_negative_labels():
    learner=ActiveRangeLearner(config(),domain_id='synthetic')
    learner.add(row(measurement_valid=False));learner.add(row(name='b',independent_window=False))
    assert not learner.evidence and len(learner.rejected_evidence)==2
    assert learner.predict([[60.,20.]])['labels']==['unresolved']


def test_one_dimensional_scan_does_not_authorize_other_q2_regions():
    learner=ActiveRangeLearner(config(),domain_id='synthetic')
    for i,q in enumerate([50.,60.,70.,80.]):learner.add(row(q1=q,name=str(i)))
    result=learner.predict([[60.,20.],[60.,21.]])
    assert result['input_excitation_rank']==1
    assert result['labels'][1]=='unresolved' and not result['mpc_authorized']


def test_supported_and_negative_direct_measurements_have_separate_model_labels():
    learner=ActiveRangeLearner(config(),domain_id='synthetic')
    learner.add(row());learner.add(replace(row(q1=90.,q2=25.,name='b'),diameter=75.))
    result=learner.predict([[60.,20.],[90.,25.]])
    assert result['labels']==['model_supported','model_rejected']
    assert learner.suggest([[60.,20.],[90.,25.]])['next_point'] is None
    with pytest.raises(ValueError,match='Duplicate'):learner.add(row())


def test_disconnected_grid_does_not_bridge_unknown_holes():
    points=[[50.,20.],[55.,20.],[60.,20.],[65.,20.],[70.,20.]]
    groups=disconnected_components(points,['model_supported']*2+['unresolved']+['model_supported']*2,
                                    step_q1=5.,step_q2=1.)
    assert sorted(map(len,groups))==[2,2]


def test_outside_experiment_constraints_and_negative_error_bars_are_rejected():
    learner=ActiveRangeLearner(config(),domain_id='synthetic')
    with pytest.raises(ValueError):learner.predict([[10.,20.]])
    with pytest.raises(ValueError):learner.add(replace(row(),diameter_standard_error=-1.))
    with pytest.raises(ValueError):learner.add(replace(row(),domain_id='other-chip-or-scale'))
