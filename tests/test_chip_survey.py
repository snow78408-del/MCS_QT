from __future__ import annotations

import copy
from dataclasses import asdict, replace
import math
from types import SimpleNamespace

import pytest

from backend.orchestrator.chip_survey import (
    SurveyConfig, assess_endpoint, make_survey_plan, summarize_survey, survey_block_budget,
)
from backend.orchestrator.chip_survey_runner import SurveyRunner


def config(**changes):
    return replace(SurveyConfig(qc=60., qd=20., qc_min=45., qc_max=80., qd_min=15., qd_max=25.,
                               usable_oil_ul=10000., usable_water_ul=5000., max_nodes=16,
                               max_session_seconds=10000., channels_confirmed=True,
                               post_replacement_pump_confirmed=True), **changes)


class SimIO:
    def __init__(self, cfg, shape="multi_peak"):
        self.now, self.origin, self.cfg = 100., 100., cfg
        self.flows = (cfg.qc, cfg.qd)
        self.events, self.commands = [], []
        self.counter, self.shape = 0, shape
        self.cancel_at = None

    def clock(self): return self.now
    def check(self):
        if self.cancel_at is not None and self.now >= self.cancel_at:
            raise RuntimeError("mock operator stop")
    def apply(self, qc, qd):
        sent = self.now
        self.now += .1
        self.origin = self.now
        self.flows = (qc, qd)
        self.commands.append(self.flows)
        return qc, qd, sent, self.now
    def observe(self):
        self.counter += 1
        u = math.log(self.flows[0]/self.cfg.qc)/math.log(self.cfg.kc)
        v = math.log(self.flows[1]/self.cfg.qd)/math.log(self.cfg.kd)
        if self.shape == "hole" and u > 1.5:
            return []
        diameter = 70.+4.*math.cos(math.pi*u)+2.*v
        if self.shape == "hysteresis" and len(self.commands) >= 7 and .9 < u < 1.1:
            diameter += 12.
        if self.shape == "drift":
            diameter += (self.now-self.origin)*.4
        # Individual CV >10% deliberately remains eligible if period means settle.
        diameter *= 1.+(.12 if self.counter % 2 else -.12)
        return [dict(droplet_id=self.counter, session_id="mock-source", frame_id=self.counter,
                     capture_monotonic=self.now, sample_start_monotonic=self.now-.001,
                     diameter_um=diameter, quality_valid=True)]
    def wait(self, seconds): self.now += seconds
    def save(self, event): self.events.append(copy.deepcopy(event))
    def progress(self, values): pass


def test_plan_exact_order_roles_cost_and_independent_nodes():
    plan = make_survey_plan(config(), "test-context")
    assert len(plan["nodes"]) == 16
    assert len(set((n["qc"], n["qd"]) for n in plan["nodes"])) == 11
    assert [n["label"] for n in plan["nodes"][-4:]] == ["C3", "V1", "V2", "C4"]
    assert plan["minimum_minutes"] == 48
    assert not plan["control_authorized"] and not plan["phase_map_complete"]
    other = make_survey_plan(config(usable_oil_ul=900., max_nodes=2), "test-context")
    assert plan["campaign_id"] == other["campaign_id"]
    assert plan["campaign_id"] != make_survey_plan(config(kc=1.03), "test-context")["campaign_id"]
    assert plan["campaign_id"] != make_survey_plan(config(steady_fraction=.05), "test-context")["campaign_id"]


def test_randomized_two_input_plan_is_reproducible_bounded_and_keeps_checks_after_fit():
    a=make_survey_plan(config(randomize=True,random_seed=2),'chip')
    b=make_survey_plan(config(randomize=True,random_seed=2),'chip')
    c=make_survey_plan(config(randomize=True,random_seed=3),'chip')
    assert a==b and a['campaign_id']!=c['campaign_id']
    assert a['nodes'][0]['label']=='C0'
    roles=[n['role'] for n in a['nodes']]
    assert 'adaptation' not in roles[roles.index('validation'):]
    for previous,current in zip(a['nodes'],a['nodes'][1:]):
        assert abs(current['qc']/previous['qc']-1)<=.1+1e-9
        assert abs(current['qd']/previous['qd']-1)<=.1+1e-9
    assert sum(n['role']=='adaptation' for n in a['nodes'])==9


@pytest.mark.parametrize("changes", [dict(qc=float("nan")), dict(usable_oil_ul=0.),
    dict(node_seconds=30.), dict(max_node_seconds=1000.), dict(max_nodes=True),
    dict(kc=1.), dict(max_step_fraction=.5), dict(channels_confirmed="yes"), dict(steady_fraction=.1001)])
def test_invalid_config(changes):
    with pytest.raises(ValueError): config(**changes)


@pytest.mark.parametrize("changes", [dict(kc=1.1), dict(qc_min=59.), dict(qd=59., qd_min=57., qd_max=61.)])
def test_no_clipping_and_adjacent_steps_checked(changes):
    with pytest.raises(ValueError): make_survey_plan(config(**changes), "test-context")


def test_same_flow_restart_is_an_explicit_extra_measurement():
    plan = make_survey_plan(config(restart_reference=True), "test-context")
    assert plan["nodes"][1]["label"] == "C0r"
    assert len(plan["nodes"]) == 17 and plan["minimum_minutes"] == 51


def test_resume_preview_includes_reference_and_progress_node_budget():
    plan = make_survey_plan(config(usable_oil_ul=450.), "test-context")
    assert survey_block_budget(plan)["guaranteed_plan_nodes"] == 1
    budget = survey_block_budget(plan, completed_nodes=3)
    assert budget["guaranteed_plan_nodes"] == 0
    assert budget["additional_reference_nodes"] == 1
    assert budget["minimum_block_oil_ul"] > 450.


def test_thousand_ul_oil_budget_counts_transactions_extensions_and_resume_reference():
    plan = make_survey_plan(config(usable_oil_ul=1000., max_nodes=3), "test-context")
    initial = survey_block_budget(plan)
    resumed = survey_block_budget(plan, completed_nodes=3)
    assert initial["normal_plan_nodes"] == initial["oil_1000_normal_nodes"] == 3
    assert initial["guaranteed_plan_nodes"] == initial["oil_1000_maximum_nodes"] == 2
    assert resumed["oil_1000_normal_nodes"] == 2 and resumed["oil_1000_maximum_nodes"] == 1
    assert initial["selected_normal_oil_ul"] < 1000 < initial["selected_maximum_oil_ul"]
    assert resumed["selected_normal_oil_ul"] > initial["selected_normal_oil_ul"]
    water_limited = survey_block_budget(make_survey_plan(config(usable_oil_ul=1000., usable_water_ul=10.), "test-context"))
    assert water_limited["oil_1000_normal_nodes"] == water_limited["oil_1000_maximum_nodes"] == 0


@pytest.mark.parametrize("centres,accepted", [
    ([67., 69., 70., 70., 71., 73.], True),
    ([66.5, 70., 70., 70., 70., 73.5], True),
    ([66.4, 70., 70., 70., 70., 73.6], False),
    ([67., 67., 67., 73., 73., 73.], True),
])
def test_ten_percent_period_mean_stability_boundary_and_legacy_five_percent(centres, accepted):
    samples = [dict(capture_monotonic=121.+i*10.+j, sample_start_monotonic=120.9+i*10.+j,
                    diameter_um=value, quality_valid=True) for i, value in enumerate(centres) for j in range(3)]
    result = assess_endpoint(samples, 0., 180., config())
    assert result["steady"] is accepted
    assert not assess_endpoint(samples, 0., 180., config(steady_fraction=.05))["steady"]


def test_relaxed_stability_does_not_relax_five_percent_prediction_validation():
    nodes = make_survey_plan(config(), 'test-context')['nodes']
    records = [dict(node, endpoint=dict(steady=True, diameter_um=74.2 if node['role'] == 'validation' else 70.))
               for node in nodes]
    result = summarize_survey(records, dict(predictions={'V1':70., 'V2':70.}))
    assert result['reference_consistency_passed']
    assert all(row['relative_error'] > .05 for row in result['validation'])
    assert not result['forward_validation_passed']
    assert result['private_library_measured_range_um'] == [70., 74.2]


def test_measured_range_uses_stable_nodes_only_and_exists_before_model_fit():
    nodes = make_survey_plan(config(), 'test-context')['nodes']
    records = [
        dict(nodes[0], endpoint=dict(steady=True, diameter_um=74.4)),
        dict(nodes[1], endpoint=dict(steady=False, diameter_um=89.)),
        dict(nodes[2], endpoint=dict(steady=True, diameter_um=71.2)),
    ]
    result = summarize_survey(records, None)
    assert result['private_library_measured_range_um'] == [71.2, 74.4]
    assert result['observed_node_mean_range_um'] == [71.2, 89.]
    assert result['observed_diameter_nodes'][1]['mean_um'] == 89.
    assert not result['observed_diameter_nodes'][1]['steady']
    assert result['continuous_reachable_range'] is None


def test_endpoint_keeps_descriptive_tail_values_when_one_window_lacks_coverage():
    samples = [
        dict(capture_monotonic=121. + i*10. + j, sample_start_monotonic=121. + i*10.,
             diameter_um=70. + i, quality_valid=True)
        for i in range(6) for j in range(1 if i == 2 else 3)
    ]
    result = assess_endpoint(samples, 0., 180., config())
    assert not result['steady'] and not result['measurement_valid']
    assert result['diameter_um'] is None
    assert len(result['periods']) == 6
    assert result['tail_observed_sample_count'] == 16
    assert result['tail_observed_mean_um'] == pytest.approx(72.5625)
    assert result['tail_observed_median_um'] == 73.


def test_multi_peak_model_and_cv_not_a_gate():
    cfg = config()
    io = SimIO(cfg)
    result = SurveyRunner(make_survey_plan(cfg, "test-context"), io).run()
    assert result["status"] == "complete"
    assert result["summary"]["stable_nodes"] == 16
    assert min(r["endpoint"]["cv"] for r in result["records"]) > .10
    assert len(result["summary"]["extrema_candidates"]) == 3
    assert result["summary"]["forward_validation_passed"]
    assert result["summary"]["continuous_reachable_range"] is None
    freeze = next(i for i, e in enumerate(io.events) if e["event"] == "model_frozen_before_validation")
    first_validation = next(i for i, e in enumerate(io.events) if e["event"] == "transaction" and e["node"]["label"] == "V1")
    assert freeze < first_validation
    assert result["frozen_predictor"]["training_indices"] == list(range(13))


@pytest.mark.parametrize("shape,reason", [("hysteresis", "重复参考点")])
def test_missing_region_and_hysteresis_cannot_be_averaged_into_a_ready_model(shape, reason):
    cfg = config()
    result = SurveyRunner(make_survey_plan(cfg, "test-context"), SimIO(cfg, shape)).run()
    assert not result["summary"]["forward_validation_passed"]
    assert not result["frozen_predictor"]["predictions"]
    assert reason in result["frozen_predictor"]["reason"]


def test_missing_measurement_stops_before_next_flow_and_preserves_failed_node():
    cfg = config()
    io = SimIO(cfg, 'hole')
    runner = SurveyRunner(make_survey_plan(cfg, 'test-context'), io)
    result = runner.run()
    assert result['status'] == 'measurement_review_required'
    assert not result['records'][-1]['endpoint']['measurement_valid']
    assert len(io.commands) == len(result['records']) < 16
    assert not result['summary']['forward_validation_passed']
    assert any(e['event'] == 'measurement_review_required' for e in io.events)
    with pytest.raises(ValueError, match='缺测节点'):
        SurveyRunner(make_survey_plan(cfg, 'test-context'), SimIO(cfg), result)


def test_node_extends_but_still_unsteady_is_not_an_endpoint_boundary():
    cfg = config(max_nodes=1)
    result = SurveyRunner(make_survey_plan(cfg, "test-context"), SimIO(cfg, "drift")).run()
    row = result["records"][0]
    assert row["observed_seconds"] >= 300
    assert not row["endpoint"]["steady"]
    assert result["summary"]["stable_nodes"] == 0


def test_bounded_liquid_block_then_reference_checked_resume():
    cfg = config(usable_oil_ul=900., usable_water_ul=900., max_nodes=16)
    plan = make_survey_plan(cfg, "test-context")
    first = SurveyRunner(plan, SimIO(cfg)).run()
    assert 1 <= len(first["records"]) < 16 and first["status"] == "partial"
    assert first["delivery_upper_ul"][0]+max(n["qc"]+.5 for n in plan["nodes"])*30/60 < 900
    second = SurveyRunner(plan, SimIO(cfg), first).run()
    assert len(second["records"]) > len(first["records"])
    assert second["block_references"][-1]["label"] == "C-resume"
    assert first["records"] == second["records"][:len(first["records"])]


def test_too_small_budget_fails_before_first_command():
    cfg = config(usable_oil_ul=10.)
    io = SimIO(cfg)
    with pytest.raises(ValueError, match="液量"):
        SurveyRunner(make_survey_plan(cfg, "test-context"), io).run()
    assert not io.commands


def test_stop_mid_node_preserves_transient_but_never_accepts_partial_endpoint():
    cfg = config()
    io = SimIO(cfg)
    io.cancel_at = 125.
    runner = SurveyRunner(make_survey_plan(cfg, "test-context"), io)
    with pytest.raises(RuntimeError, match="stop"): runner.run()
    assert not runner.records
    assert any(e["event"] == "sample" for e in io.events)
    assert not any(e["event"] == "endpoint" for e in io.events)


def test_missing_entire_tail_period_and_precommand_samples_fail():
    cfg = config()
    samples = [dict(capture_monotonic=float(t), sample_start_monotonic=float(t)-.1,
                    diameter_um=70., quality_valid=True) for t in range(121, 180)]
    assert assess_endpoint(samples, 0., 180., cfg)["steady"]
    assert not assess_endpoint([s for s in samples if not 140 <= s["capture_monotonic"] < 150], 0., 180., cfg)["steady"]
    assert not assess_endpoint([dict(s, sample_start_monotonic=-1) for s in samples], 0., 180., cfg)["steady"]


def test_resume_cannot_change_identity_or_record_node():
    cfg = config(max_nodes=1)
    plan = make_survey_plan(cfg, "test-context")
    history = SurveyRunner(plan, SimIO(cfg)).run()
    history["records"][0]["qc"] += 1
    with pytest.raises(ValueError, match="不符"): SurveyRunner(plan, SimIO(cfg), history)


def test_workflow_preview_is_device_free_and_requires_current_private_identity(tmp_path):
    from backend.orchestrator.private_chip import PrivateChipWorkflow
    from test_model_library import CONTEXT
    workflow = PrivateChipWorkflow(tmp_path/"library.sqlite3")
    with pytest.raises(ValueError): workflow.prepare_survey(asdict(config()))
    workflow.create(CONTEXT)
    prepared = workflow.prepare_survey(asdict(config()))
    assert prepared["plan"]["context_key"] == CONTEXT.key
    assert not workflow.snapshot()["hardware_started"]


def test_bad_live_start_does_not_touch_devices_and_releases_exclusive_claim(tmp_path):
    from backend.orchestrator.service import OrchestratorService
    from backend.orchestrator.state import SystemState
    from test_model_library import CONTEXT
    service = OrchestratorService(vision_service=SimpleNamespace(), pump_service=SimpleNamespace(),
                                  model_library_path=tmp_path/"library.sqlite3")
    service.create_private_chip(asdict(CONTEXT))
    service._state = SystemState.INITIALIZED
    try:
        with pytest.raises(ValueError, match="预览"):
            service.run_private_chip_survey(asdict(config()), expected_campaign_id="stale")
        assert not service._start_in_progress and not service._plant_calibration_in_progress
        assert service._state == SystemState.INITIALIZED
    finally:
        service.close_background_services()
