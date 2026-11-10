from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from backend.optimization.wide_range import FlowDomain
from backend.pid_control.actuation import encoded_neighborhood,preview_encoded
from backend.pid_control.config import PIDConfig
from backend.pid_control.predictive_feedback import PredictiveFeedbackController
from backend.pump_hardware.service import PumpHardwareService
from test_commissioning_mpc import controller,measurement
from test_settled_response import window


def profiles(flows):
    encoder=object.__new__(PumpHardwareService)
    return encoder,[encoder._default_channel_params_for_q(i+1,q) for i,q in enumerate(flows)]


def test_preview_matches_production_profile_encoder_without_hardware():
    encoder,p=profiles((50.,20.))
    for q in ((51.,19.4),(150.,10.),(200.,25.),(20.,5.)):
        actual=[PumpHardwareService.flow_from_channel_params_strict(encoder._channel_params_preserving_profile(profile,x))
                for profile,x in zip(p,q)]
        np.testing.assert_allclose(preview_encoded(q,p),actual,atol=1e-12)


def test_joint_rounding_respects_ratio_when_independent_rounding_breaks_it():
    _,p=profiles((50.,25.));domain=FlowDomain(20.,200.,5.,25.,225.,1.)
    desired=(49.36,24.68)
    assert domain.contains(desired)
    assert not domain.contains(preview_encoded(desired,p))
    choices=encoded_neighborhood((50.,25.),desired,p,domain)
    assert choices and all(domain.contains(q) for q in choices)
    assert all(max(abs(a-b) for a,b in zip(q,(50.,25.)))<=1.+1e-8 for q in choices)
    assert any(q!=(50.,25.) for q in choices)


def test_high_flow_time_grid_is_not_assumed_to_have_fixed_half_unit_resolution():
    _,p=profiles((200.,20.));domain=FlowDomain(20.,200.,5.,25.,225.,2.)
    assert abs(preview_encoded((198.,20.),p)[0]-198.)>.5
    choices=encoded_neighborhood((200.,20.),(198.,21.),p,domain)
    assert choices and all(q[0]==200. for q in choices)
    assert any(q[1]!=20. for q in choices)


def test_predictive_request_is_checked_on_actual_pump_grid():
    old=controller();encoder,p=profiles((50.,20.))
    anchor=replace(old.anchor,q1=50.,q2=20.)
    c=PredictiveFeedbackController(PIDConfig(max_flow_change_per_cycle=2.),old.adapter,anchor,10.,
        experiment_id='test',model_source='synthetic',experimental_authorized=True,actuation_profiles=p)
    c.initialize_baseline(window((50.,20.),75.,0.,1),(50.,20.))
    candidate,command=c.propose_at(measurement(current_q1=50.,current_q2=20.,target_diameter_um=78.),
        window_start=60.,window_end=70.,decision_at=70.)
    assert not command.freeze_feedback,command.reason
    actual=preview_encoded((command.q1,command.q2),p)
    assert c.domain.contains(actual)
    assert max(abs(a-b) for a,b in zip(actual,(command.q1,command.q2)))<=.5
    candidate.commit_applied('verified',75.,actual)
    assert candidate.history.records[-1].q1==actual[0]
