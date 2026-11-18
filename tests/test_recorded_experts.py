from __future__ import annotations

from dataclasses import replace
import math

import pytest

from backend.pid_control.model_library.recorded_experts import ExpertPolicy, FlowCoverage, fit_expert_bank, replay_expert_gate
from test_trajectory_learning import sequence, training
from backend.pid_control.model_library.trajectory_learning import history_features


def test_gate_never_trains_on_target_chip_or_mixes_measurement_domains():
    bank=fit_expert_bank(training())
    with pytest.raises(ValueError,match='whole target chip'):
        replay_expert_gate(training()[0],bank)
    with pytest.raises(ValueError):
        fit_expert_bank([training()[0],replace(training()[1],measurement_domain='different')])
    with pytest.raises(ValueError):
        ExpertPolicy(minimum_observations=0)


def test_future_labels_commands_and_missingness_cannot_change_gate_prefix():
    bank=fit_expert_bank(training())
    seq=sequence('held-out','new')
    later=replace(seq,lengths_px=seq.lengths_px[:10]+(None,150.,160.)+seq.lengths_px[13:],
                  inputs=seq.inputs+(dict(at_s=120.,flow=[65.,24.]),))
    a=replay_expert_gate(seq,bank)
    b=replay_expert_gate(later,bank)
    keys=('prediction_log_ratio','selected_expert','reason','expert_predictions')
    assert [tuple(r[k] for k in keys) for r in a if r['available_through_s']<=100.] == [
        tuple(r[k] for k in keys) for r in b if r['available_through_s']<=100.]


def test_ambiguous_or_single_expert_abstains_and_never_averages():
    seq=sequence('held-out','new')
    for rows in (training(),training()[:2]):
        predictions=replay_expert_gate(seq,fit_expert_bank(rows))
        assert predictions and all(r['selected_expert'] is None for r in predictions)
        assert all(not r['control_authorized'] for r in predictions)
        assert all(r['error']==r['persistence_error'] for r in predictions)


def test_flow_support_never_fills_missing_input_direction():
    line=FlowCoverage([[40.,20.],[60.,20.]])
    assert line.supports([50.,20.]) and not line.supports([50.,21.])
    assert not line.supports([70.,20.])
    point=FlowCoverage([[40.,20.]])
    assert point.supports([40.,20.]) and not point.supports([41.,20.])
    seq=replace(sequence('held-out','outside'),initial_flow=(40.,20.))
    rows=replay_expert_gate(seq,fit_expert_bank(training()))
    assert all(r['selected_expert'] is None for r in rows)


def test_distinct_supported_expert_can_be_selected_without_averaging_opposite_signs():
    bank=fit_expert_bank(training()[:4])
    bank['experts'][0]['mean']=[.5]+[0.]*7
    bank['experts'][1]['mean']=[-.5]+[0.]*7
    seq=sequence('held-out','positive-expert',after=(60.,21.))
    seq=replace(seq,lengths_px=tuple(50.*math.exp(.5*history_features(seq,t)[0]) for t in seq.end_times_s))
    rows=replay_expert_gate(seq,bank)
    selected=[r for r in rows if r['selected_expert'] is not None]
    assert selected and all(r['selected_expert']==bank['experts'][0]['expert_id'] for r in selected)
    assert all(r['prediction_log_ratio']==r['expert_predictions'][0] for r in selected)
    assert all(r['selected_expert'] is None for r in rows if r['observed_prefix_windows']<6)
