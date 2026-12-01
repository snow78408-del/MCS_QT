import hashlib
from dataclasses import asdict
import json
import math

import pytest

from backend.orchestrator.private_chip import PrivateChipWorkflow
from backend.pid_control.model_library.models import ChipContext
from backend.pid_control.model_library.steady_local_structure import recommend_structure_probe
from backend.pid_control.model_library.steady_specialization import (
    OfflineSteadyMPC, SteadyNode, specialize, train_framework,
)


def task(chip, *, hump=.14, anchor=.9, both_channels=False, only_anchors=False):
    fractions = (0., 1.) if only_anchors else (0., .25, .5, .75, 1.)
    nodes = []
    for fraction in fractions:
        flow = (40. + 10. * fraction, 20. + (4. * fraction if both_channels else 0.))
        ratio = math.exp(anchor - .12 * fraction + hump * 4 * fraction * (1. - fraction))
        source = hashlib.sha256(f'{chip}-{fraction}'.encode()).hexdigest()
        nodes.append(SteadyNode(chip, 'L/W', flow, ratio, .002, (source,), 'synthetic'))
    return nodes


@pytest.mark.parametrize('both_channels', [False, True])
def test_validated_shape_changes_actual_mpc_prediction_at_same_private_budget(both_channels):
    donors = [task(name, hump=height, both_channels=both_channels)
              for name, height in [('a', .14), ('b', .13), ('c', .15)]]
    local = task('local', anchor=1.1, both_channels=both_channels, only_anchors=True)
    # The archival model may contain the current chip already. Its whole curve
    # must remain excluded when we rebuild its predictor.
    framework = train_framework([*donors, task('local', both_channels=both_channels)])
    private = OfflineSteadyMPC(specialize(framework, local))
    shared = OfflineSteadyMPC(specialize(framework, local, use_local_structure=True))
    middle = (45., 22. if both_channels else 20.)
    middle_nominal = shared.predict_steady_for_flow(middle)[0]
    assert middle_nominal > local[0].mean_ratio > private.predict_steady_for_flow(middle)[0]
    assert shared.online.curve([5. if both_channels else 45.])[0] == pytest.approx(middle_nominal)
    assert shared.model['training_records'] == private.model['training_records']
    interval, = shared.model['local_structure']['intervals']
    assert interval['donor_chips'] == ['a', 'b', 'c']
    assert interval['leave_chip_out_shared_mae_log'] < interval['leave_chip_out_private_mae_log']
    for node in local:
        assert shared.predict_steady_for_flow(node.flow)[0] == pytest.approx(node.mean_ratio)
    initial = local[0].flow
    plan = shared.plan_for_flow(middle_nominal, local[0].mean_ratio, initial)
    assert plan['target_feasible_in_initial_estimate']
    assert not plan['execute']
    near_start = 3.0
    private_plan = private.plan_for_flow(near_start, local[0].mean_ratio, initial)
    assisted_plan = shared.plan_for_flow(near_start, local[0].mean_ratio, initial)
    assert assisted_plan['stable_flow'][0] > private_plan['stable_flow'][0] + 1.
    proposal = recommend_structure_probe(shared.model, [initial, middle, (90., 20.)],
                                         current_flow=initial)
    assert proposal['flow'] == list(middle)
    assert not proposal['execute']


def test_histories_with_no_measured_interior_leave_the_private_map_unchanged():
    local = task('new', only_anchors=True)
    framework = train_framework([task(chip, only_anchors=True) for chip in ['a', 'b', 'c']])
    shared = OfflineSteadyMPC(specialize(framework, local, use_local_structure=True))
    private = OfflineSteadyMPC(specialize(framework, local))
    assert shared.model['local_structure']['status'] == 'insufficient_local_measurements'
    assert shared.predict_steady_for_flow((45., 20.)) == private.predict_steady_for_flow((45., 20.))


def test_donor_curvature_without_held_chip_agreement_is_not_used_for_prediction():
    donors = [task(chip, hump=height) for chip, height in [('a', .16), ('b', -.16)]]
    local = task('local', only_anchors=True)
    shared = OfflineSteadyMPC(specialize(train_framework(donors), local, use_local_structure=True))
    assert shared.model['local_structure']['status'] == 'held_chip_benefit_unconfirmed'
    assert shared.predict_steady_for_flow((45., 20.))[0] == pytest.approx(math.exp(.84))
    assert recommend_structure_probe(shared.model, [(45., 20.)], current_flow=(40., 20.))['flow'] == [45., 20.]


def test_campaign_import_publishes_structure_and_archived_controller_uses_it(tmp_path):
    donors = [task(chip) for chip in ['a', 'b', 'c']]
    local = task('local', only_anchors=True)
    sources = {}
    for node, label in zip(local, ('local-0.0', 'local-1.0'), strict=True):
        path = tmp_path / f'{label}.png'
        path.write_bytes(label.encode())
        sources[node.source_sha256[0]] = str(path)
    campaign = tmp_path / 'campaign.json'
    campaign.write_text(json.dumps(dict(
        schema='private-chip-steady-campaign-v1', shared=train_framework(donors),
        nodes=[asdict(n) for n in local], source_files=sources, use_local_steady_structure=True,
    )), encoding='utf-8')
    workflow = PrivateChipWorkflow(tmp_path / 'library.sqlite')
    workflow.create(ChipContext('local', 'L/W', {'origin': 'synthetic'}))
    result = workflow.import_dynamic_campaign(campaign)
    assert result['report']['local_steady_structure']['status'] == 'applied'
    assert not result['report']['live_control_ready']
    controller = workflow.offline_steady_controller(result['status']['steady_model_archive'])
    assert controller.predict_steady_for_flow((45., 20.))[0] > local[0].mean_ratio
