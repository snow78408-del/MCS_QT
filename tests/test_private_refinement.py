from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib

import pytest

from backend.pid_control.model_library import differentiated_dynamics as dd
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from backend.pid_control.model_library.private_refinement import refine_private_model
from tools.benchmark_differentiated_control import capture


@pytest.fixture
def calibrated(tmp_path):
    source = tmp_path/'protocol.json'
    source.write_text('independent analytic test plant, no physical calibration')
    origins = {str(source):hashlib.sha256(source.read_bytes()).hexdigest()}
    domain = 'private-refinement-test'
    training = [capture(f'old{i}',f'old{i}-{j}',q,g,20.,i*10+j,origins,domain)
        for i,g in enumerate([.3,.5,.8]) for j,q in enumerate([90.,110.])]
    parent = dd.train_framework(training,[DynamicsSpec(tau_s=t) for t in (1.,10.,90.)])
    calibration = [capture('new',f'cal-{j}',q,-.6,60.,1000+j,origins,domain)
                   for j,q in enumerate([90.,110.]*3)]
    return parent,calibration,origins,domain


def test_private_calibration_refines_coarse_tau_before_independent_validation(calibrated):
    parent,captures,origins,domain = calibrated
    original = deepcopy(parent)
    model = dd.specialize(parent,captures)
    refinement = model['private_dynamic_refinement']
    assert refinement['status'] == 'private_dynamics_refined'
    assert 50.<refinement['tau_s'][0]<70.
    assert refinement['new_mse']<.1*refinement['old_mse']
    check = capture('new','independent-check',105.,-.6,60.,202611167,origins,domain)
    assert dd.validate(model,[check])['passed']
    assert 'independent-check' not in model['adaptation_sessions']
    assert parent == original
    from dataclasses import asdict
    from backend.pid_control.config import PIDConfig
    from backend.pid_control.historical_adapter import MeasurementAnchor
    from backend.pid_control.model_library import ChipContext
    from backend.pid_control.model_library.differentiated_bridge import DifferentiatedResponseAdapter, DifferentiatedMPCController
    context = ChipContext('new',domain,dict(fluid='synthetic'),(1.5,50.,50.))
    adapter = DifferentiatedResponseAdapter(dict(model=model,calibration_captures=list(map(asdict,captures)),
        validation_captures=[asdict(check)]),context)
    controller = DifferentiatedMPCController(PIDConfig(q1_min=90.,q1_max=110.,q2_min=20.,q2_max=20.,
        total_flow_max=130.,max_flow_change_per_cycle=5.),adapter,
        MeasurementAnchor(100.,20.,50.,1.5,50.,50.,domain,'synthetic measured baseline'),10.,
        experiment_id='independent-control',model_source='source-bound fixture',experimental_authorized=True)
    assert controller.priority_control
    assert controller.evidence['priority_control']['activation']=='independently_validated_private_dynamics_review'


def test_refinement_cannot_use_validation_or_changed_calibration_sources(calibrated):
    parent,captures,origins,domain = calibrated
    model = dd.specialize(parent,captures)
    validation = capture('new','validation',105.,-.6,60.,55,origins,domain)
    with pytest.raises(ValueError,match='calibration sources'):
        refine_private_model(model,[*captures[:-1],validation])


def test_refinement_ignores_calibration_outputs_beyond_frozen_prefix(calibrated):
    parent,captures,_,_ = calibrated
    changed = [replace(s,lengths_px=tuple(v if t<=90. else 500. for t,v in zip(s.end_times_s,s.lengths_px)))
               for s in captures]
    first = dd.specialize(parent,captures,through_s=90.)
    second = dd.specialize(parent,changed,through_s=90.)
    assert first['candidates'] == second['candidates']
