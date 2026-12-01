from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json

import pytest

from backend.pid_control.model_library import differentiated_dynamics as dd
from backend.orchestrator.private_chip import PrivateChipWorkflow, latest_dynamic_archive
from backend.pid_control.model_library import ChipContext, ModelLibrary
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from backend.pid_control.model_library.differentiated_bridge import DifferentiatedResponseAdapter
from backend.pid_control.model_library.paired_mpc import compare, local_structure_advice
from test_differentiated_dynamics import record


def test_advice_can_change_family_without_replacing_any_private_parameters():
    simple = dict(spec=asdict(DynamicsSpec()), basis_taus=[], adaptation_score=.000100, mean=[1., 0.])
    second = dict(spec=asdict(DynamicsSpec(order=2)), basis_taus=[], adaptation_score=.000101, mean=[2., 0.])
    candidates = [simple, second]
    assert dd._apply_structure_advice(candidates, {dd.structure_family(simple): .003,
                                                   dd.structure_family(second): .0001})
    assert candidates[0] is second and candidates[0]['mean'] == [2., 0.]


@pytest.fixture
def captured(tmp_path):
    source = tmp_path / 'offline-fixture.txt'
    source.write_text('synthetic test evidence only', encoding='utf-8')
    hashes = {str(source): hashlib.sha256(source.read_bytes()).hexdigest()}

    def bind(capture):
        return replace(capture, source_sha256=hashes)

    donors = [bind(record(f'donor-{chip}', f'donor-{chip}-{i}', before=(100., 20.), after=(q, 20.)))
              for chip in range(3) for i, q in enumerate((90., 110.))]
    cal = [bind(record('current', name, after=(q, 20.))) for name, q in (('down', 90.), ('up', 110.))]
    independent = [bind(record('current', 'sealed', after=(103., 20.)))]
    prefix = bind(record('current', 'planning', after=(100., 20.)))
    shared = dd.train_framework(donors, [DynamicsSpec(tau_s=3.), DynamicsSpec(tau_s=10., order=2)])
    return shared, cal, independent, prefix


def test_paired_models_share_validation_horizon_and_keep_native_admission(captured):
    shared, cal, independent, prefix = captured
    context = dict(history=asdict(prefix), now_s=30., measured_length_px=50., target_length_px=49.,
                   candidates=[[100., 20.], [103., 20.], [105., 20.]], max_step_ul_min=5., horizon_steps=6)
    result = compare(shared, cal, independent, control=context)
    assert not result['control_authorized'] and result['hardware_operations'] == 0
    assert result['structure_advice']['status'] == 'local_history_scored'
    assert result['calibration'] == ['down', 'up'] and result['validation'] == ['sealed']
    for arm in result['arms'].values():
        assert arm['model']['parameter_source'] == dd.PRIVATE_PARAMETER_SOURCE
        assert arm['proposal']['horizon_steps'] == 6 and not arm['proposal']['execute']
        assert arm['proposal']['selected']['flow'] == [105., 20.]

    unsupported = [replace(independent[0], initial_flow=(130., 20.))]
    rejected = compare(shared, cal, unsupported, control=context)
    assert rejected['control_status'] == 'independent_response_not_validated'
    assert all(arm['proposal'] is None for arm in rejected['arms'].values())


def test_paired_comparison_never_uses_current_chip_as_a_donor(captured):
    shared, cal, _, _ = captured
    donor_as_private = [replace(cal[0], chip_group=shared['training_chips'][0])]
    with pytest.raises(ValueError, match='without the current chip'):
        local_structure_advice(shared, donor_as_private, 300.)


def test_paired_campaign_can_export_with_history_provenance_and_defer_feedback(captured, tmp_path):
    shared, cal, independent, _ = captured
    workflow = PrivateChipWorkflow(tmp_path / 'library.sqlite3')
    context = ChipContext('current', cal[0].measurement_domain, dict(fluid='test'), (1.5, 50., 50.))
    workflow.create(context)
    campaign = tmp_path / 'paired-campaign.json'
    campaign.write_text(json.dumps(dict(schema='private-chip-differentiation-campaign-v1', shared=shared,
        calibration=list(map(asdict, cal)), validation=list(map(asdict, independent)),
        use_local_structure_advice=True, publish_shared_feedback=False)))

    result = workflow.import_dynamic_campaign(campaign)
    assert 'framework_feedback' not in result
    assert result['report']['dynamic_structure']['local_structure_advice']['applied']
    assert result['report']['dynamic_structure']['parameter_source'] == dd.PRIVATE_PARAMETER_SOURCE
    library = ModelLibrary(workflow.database)
    archive = latest_dynamic_archive(library, context.key)
    assert len(archive['historical_captures']) == 6
    assert workflow.export_preparation(tmp_path / 'prep.json', [100., 20.])['preparation']['control_authorized'] is False
    with pytest.raises(ValueError, match='historical model input'):
        DifferentiatedResponseAdapter(dict(archive, historical_captures=[]), context)
