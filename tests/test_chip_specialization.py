from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from backend.pid_control.model_library.chip_specialization import (
    predict_chip, propose_mpc, specialize_chip, train_shared_framework, trajectory_features, validate_chip,
)
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec, dynamic_features
from test_trajectory_learning import sequence


def capture(chip, uid, gain=.3, after=(70.,20.)):
    s = sequence(chip, uid, after)
    values = tuple(50*math.exp(gain*trajectory_features(s,t,DynamicsSpec(),known_through_s=t)[0])
                   for t in s.end_times_s)
    return replace(s, lengths_px=values)


def shared():
    return train_shared_framework([capture(f"chip{i}",f"{i}-{j}",gain=.2+.1*i,after=(q,20.))
                                   for i in range(3) for j,q in enumerate([40.,80.])],
                                  [DynamicsSpec(tau_s=t) for t in [10.,30.,90.]])


def test_history_features_match_existing_isolated_step_and_keep_return_dynamics():
    s = capture("a","s")
    s = replace(s, inputs=(dict(at_s=0.,flow=[70.,20.],kind="isolated_recorded_step"),))
    np.testing.assert_allclose(trajectory_features(s,30,DynamicsSpec(),known_through_s=0),
                               dynamic_features(s,30,DynamicsSpec()))
    history = replace(s, inputs=s.inputs+(dict(at_s=30.,flow=[50.,20.]),))
    assert trajectory_features(history,40,DynamicsSpec(),known_through_s=30)[0] > 0
    np.testing.assert_allclose(trajectory_features(history,60,DynamicsSpec(),known_through_s=0),
                               trajectory_features(s,60,DynamicsSpec(),known_through_s=0))


def test_new_chip_gets_individual_parameters_and_dynamic_choice_without_chip_matching():
    prior=shared()
    a=specialize_chip(prior,[capture("new","a",gain=-.25,after=(40.,20.)),
                             capture("new","b",gain=-.25,after=(80.,20.))])
    assert a["chip_id"] == "new" and a["parent_version"] == prior["version"]
    assert a["candidates"][0]["mean"][0] < 0
    assert not a["control_authorized"]
    query=capture("new","query",gain=-.25)
    p=predict_chip(a,query,30,known_through_s=0)
    assert p["model_supported"] and p["prediction_log_ratio"] < 0
    assert p == predict_chip(a,replace(query,lengths_px=(None,)*30),30,known_through_s=0)
    with pytest.raises(ValueError,match="disjoint"):
        specialize_chip(prior,[capture("chip0","other")])
    with pytest.raises(ValueError,match="independent"):
        predict_chip(a,capture("new","a"),30,known_through_s=0)


def test_future_private_labels_and_inputs_do_not_change_parameter_updates():
    prior=shared();s=capture("new","a")
    changed=replace(s,lengths_px=s.lengths_px[:6]+(500.,)*24,
                    inputs=s.inputs+(dict(at_s=70.,flow=[90.,25.]),))
    a=specialize_chip(prior,[s],through_s=60.)
    b=specialize_chip(prior,[changed],through_s=60.)
    assert a["candidates"] == b["candidates"]
    assert a["private_support_flows"] == b["private_support_flows"]


def test_validation_is_frozen_and_mpc_rejects_unexcited_second_input():
    prior=shared()
    m=specialize_chip(prior,[capture("new","a",after=(40.,20.)),capture("new","b",after=(80.,20.))])
    result=validate_chip(m,[capture("new","v")])
    assert result["passed"] and result["selected_model_changed"] is False
    history=capture("new","live",after=(60.,20.))
    proposal=propose_mpc(m,result,history,now_s=30,measured_length_px=51.,target_length_px=50.,
                         candidates=[[60.,20.],[55.,20.],[60.,21.],[100.,20.]])
    assert proposal["selected"] is not None and not proposal["execute"]
    assert all(row["flow"][1] == 20 for row in proposal["candidates"])
    with pytest.raises(ValueError,match="validated"):
        propose_mpc(m,dict(result,model_version="stale"),history,now_s=30,measured_length_px=51,
                    target_length_px=50,candidates=[[60,20]])


def test_duplicate_capture_views_cannot_add_training_information():
    s=capture("a","a")
    with pytest.raises(ValueError,match="unique"):
        train_shared_framework([s,replace(s,sequence_id="renamed")])


def test_workflow_archives_chip_posterior_and_clears_it_on_context_switch(tmp_path):
    from backend.orchestrator.private_chip import PrivateChipWorkflow
    from backend.pid_control.model_library.models import ChipContext
    import hashlib
    prior=shared();path=tmp_path/'source.json';path.write_text('unit test optical evidence')
    sources={str(path):hashlib.sha256(path.read_bytes()).hexdigest()}
    captures=[replace(capture('new',uid,after=(q,20.)),source_sha256=sources)
              for uid,q in [('a',40.),('b',80.),('v',70.)]]
    workflow=PrivateChipWorkflow(tmp_path/'library.sqlite3')
    ctx=ChipContext('new',captures[0].measurement_domain,{'fluid':'synthetic-test-only'})
    workflow.create(ctx)
    result=workflow.specialize_dynamics(prior,captures[:2],captures[2:])
    assert result['archive_id'] and workflow.snapshot()['dynamic_model_version']==result['model']['version']
    campaign=workflow.prepare_random_survey(dict(seed=6))
    assert campaign['archive_id'] and not campaign['hardware_started']
    workflow.select(ctx.key)
    assert workflow.snapshot()['dynamic_model_version'] is None
    path.write_text('changed')
    with pytest.raises(ValueError,match='source changed'):
        workflow.specialize_dynamics(prior,captures[:2])
