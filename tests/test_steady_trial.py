from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import MeasurementAnchor
from backend.pid_control.model_library.models import ChipContext
from backend.pid_control.model_library.steady_specialization import SteadyNode, specialize, train_framework
from backend.pid_control.model_library.steady_trial import SteadyTrialAdapter, SteadyTrialMPCController
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter
from tools.run_live_historical_mpc_trial import trial_start_flows
from test_commissioning_mpc import measurement
from test_settled_response import window


def adapter(tmp_path):
    context = ChipContext('test-chip', 'source axial L/W', {'fluid': 'synthetic'})
    files = {}
    nodes = []
    for index, (flow, ratio) in enumerate([(30., 2.5), (40., 2.1)]):
        source = tmp_path / f'original{index}.bin'
        source.write_bytes(bytes([index]))
        identity = hashlib.sha256(source.read_bytes()).hexdigest()
        files[identity] = str(source)
        nodes.append(SteadyNode(context.chip_id, context.measurement_domain, (flow, 20.),
            ratio, .01, (identity,), 'unvalidated_optical_candidate'))
    framework = train_framework([nodes])
    archive = dict(context_key=context.key, model=specialize(framework, nodes), source_files=files)
    return SteadyTrialAdapter(archive, context, tau_s=30., delay_s=0.), archive, context


def test_source_verification_and_observed_support(tmp_path):
    result, archive, context = adapter(tmp_path)
    assert result.supports((30., 20.))
    assert not result.supports((29., 20.))
    assert not result.supports((35., 21.))
    assert not result.library_lineage['independent_validation']['passed']
    next(iter(tmp_path.glob('original*.bin'))).write_bytes(b'changed')
    with pytest.raises(ValueError, match='original changed'):
        SteadyTrialAdapter(archive, context, tau_s=30., delay_s=0.)


def test_private_curve_controller_can_solve_below_two_to_one(tmp_path):
    source, _, context = adapter(tmp_path)
    anchor = MeasurementAnchor(35., 20., plug_length_px_from_equivalent_diameter(77., 50., 50.),
        1., 50., 50., context.measurement_domain, 'synthetic fresh baseline')
    controller = SteadyTrialMPCController(
        PIDConfig(q1_min=30., q1_max=40., q2_min=20., q2_max=20.,
            total_flow_max=60., max_flow_change_per_cycle=1.), source, anchor, 10.,
        experiment_id='synthetic-steady-pilot', model_source='synthetic-private',
        experimental_authorized=True, enforce_model_support=True, use_mean_baseline=True)
    controller.initialize_baseline(window((35., 20.), 77., 0., 1), (35., 20.))
    proposed, command = controller.propose_at(
        measurement(current_q1=35., current_q2=20., current_diameter_um=77., target_diameter_um=78.),
        window_start=60., window_end=70., decision_at=70.)
    assert not command.freeze_feedback, command.reason
    assert source.supports((command.q1, command.q2))
    assert command.q1 < 2 * command.q2
    assert all(source.supports(point) for point in proposed.last_plan)
    assert controller.static_gradient((35., 20.))[0] < 0
    assert not proposed.evidence['independent_dynamic_validation']


def test_start_flow_parsing_does_not_load_the_steady_model():
    args = SimpleNamespace(start_flows=(40., 20.), experimental_steady_prior=(30., 0.))
    assert trial_start_flows(args) == (40., 20.)
