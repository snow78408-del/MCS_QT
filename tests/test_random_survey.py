from __future__ import annotations

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from backend.orchestrator.random_survey import (RandomSurveyConfig, delivery_budget, design_errors,
                                                random_campaign)
from tools import run_fixed_q2_survey as runner


def test_seeded_coverage_roundtrip_contains_downward_and_fractional_targets():
    a = random_campaign(RandomSurveyConfig(seed=123), "chip")
    b = random_campaign(RandomSurveyConfig(seed=123), "chip")
    assert a == b
    assert a != random_campaign(RandomSurveyConfig(seed=124), "chip")
    order = a["target_order"]
    assert len(order) == len(set(order)) == 7 and min(order) == 30 and max(order) == 90
    assert any(v != int(v) for v in order)
    assert any(b < a for a, b in zip(order, order[1:]))
    for block in json.loads(json.dumps(a))["blocks"]:
        assert design_errors(block["identification_stages"], block["sampling_design"], "chip") == []
        stages = block["identification_stages"]
        assert sum(s["duration_s"] > 0 for s in stages) <= 3
        for old, new in zip(stages, stages[1:]):
            assert abs(new["q1_ul_min"]-old["q1_ul_min"]) <= min(10., .25*old["q1_ul_min"]) + 1e-6
        assert all(s["duration_s"] == 0 for s in stages if s["stage_kind"] == "conditioning_transition")


def test_mutation_of_order_reference_or_context_rejected():
    block = random_campaign(RandomSurveyConfig(seed=6), "chip")["blocks"][0]
    assert design_errors(block["identification_stages"], block["sampling_design"], "other")
    block["identification_stages"][-1]["q1_ul_min"] += .1
    assert design_errors(block["identification_stages"], block["sampling_design"], "chip")


@pytest.mark.parametrize("change", [dict(q1_min=20), dict(seed=True), dict(target_count=2),
                                    dict(targets=(40.,40.,50.,60.,70.,80.,90.)), dict(max_step_fraction=.5)])
def test_invalid_ranges_and_parameters_rejected(change):
    with pytest.raises(ValueError):
        replace(RandomSurveyConfig(seed=6), **change)


def test_descending_transaction_budget_uses_before_rate():
    stages = [dict(q1_ul_min=q, q2_ul_min=20., duration_s=180.) for q in [90., 40.]]
    oil, water = delivery_budget(stages, 30.)
    assert oil == pytest.approx((90.5+40.5)*3 + 90.5 + 40.5*.5)
    assert water == pytest.approx(20.5*7.5)


def test_random_runner_accepts_decimal_order_but_keeps_budget_and_bounds(monkeypatch):
    monkeypatch.setattr(runner.live, "validate_session_plan", lambda p: [])
    block = random_campaign(RandomSurveyConfig(seed=123), "chip")["blocks"][0]
    plan = dict(**block, private_context_key="chip", flow_plan=dict(
        baseline_q1_ul_min=60., baseline_q2_ul_min=20., steps=[], transaction_budget_s=30.,
        max_step_ul_min=10., q1_allowed_range_ul_min=[30.,90.], q2_allowed_range_ul_min=[19.5,20.5],
        max_cumulative_delivery_each_ul=950., usable_confirmed_ul=dict(oil=1000.,water=1000.)))
    assert runner.validate(plan) == []
    plan["flow_plan"]["max_cumulative_delivery_each_ul"] = 100.
    assert runner.validate(plan)
    plan["flow_plan"]["max_cumulative_delivery_each_ul"] = 950.
    plan["flow_plan"]["q1_allowed_range_ul_min"] = [59.,61.]
    assert runner.validate(plan)


def test_random_execution_preserves_transitions_and_decreases_upper_rate(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.live, "validate_session_plan", lambda p: [])
    cfg=RandomSurveyConfig(seed=3, targets=(40.,63.5,90.), target_count=3, targets_per_block=1)
    block=random_campaign(cfg,"chip")["blocks"][0]
    plan=dict(**block,private_context_key="chip",flow_plan=dict(
        baseline_q1_ul_min=60.,baseline_q2_ul_min=20.,steps=[],transaction_budget_s=30.,
        max_step_ul_min=10.,q1_allowed_range_ul_min=[40.,90.],q2_allowed_range_ul_min=[19.5,20.5],
        max_cumulative_delivery_each_ul=950.,usable_confirmed_ul=dict(oil=1000.,water=1000.)))
    now=[0.];actual=[60.,20.];updates=[];waits=[]
    def update(q1,q2):
        now[0]+=2.;actual[:]=[q1,q2];updates.append((q1,q2))
        return SimpleNamespace(ok=True,still_running=True,stop_verified_before_write=True,restart_verified=True)
    pump=SimpleNamespace(update_flow_while_running=update,get_current_q_state=lambda:tuple(actual))
    sink=SimpleNamespace(summary=lambda:{},set_phase=lambda *a:None)
    session=runner.FixedQ2SurveySession(plan=plan,pump=pump,camera=object(),locks=[],sink=sink,
        output_dir=tmp_path,log=lambda _:None,clock=lambda:now[0])
    session._geometry_registered=True;session._require_measurement_readiness=lambda:None
    session._check_geometry=lambda:None;session._delivery_last=0.
    def wait(seconds):
        waits.append(seconds);now[0]+=seconds
    session._wait_segment=wait
    session._run_segments()
    assert waits==[180.,180.]
    assert updates==[(s['q1_ul_min'],20.) for s in block['identification_stages'][1:]]
    assert len(session.segment_records)==len(block['identification_stages'])
    assert all(not r['measurement_eligible'] for r in session.segment_records if r['stage_kind']=='conditioning_transition')
    assert session._upper_rates==(actual[0]+.5,20.5)


def test_legacy_plan_cannot_smuggle_a_zero_duration_transition(monkeypatch):
    monkeypatch.setattr(runner.live,"validate_session_plan",lambda p:[])
    assert runner.validate(dict(identification_stages=[dict(q1_ul_min=60.,q2_ul_min=20.,duration_s=0.,
                                                         stage_kind='conditioning_transition')]))


def test_capture_failure_is_checked_before_any_next_pump_transaction(tmp_path):
    plan=dict(flow_plan=dict(baseline_q1_ul_min=60.,baseline_q2_ul_min=20.,
                            max_cumulative_delivery_each_ul=950.),
              identification_stages=[dict(label='reference',q1_ul_min=60.,q2_ul_min=20.,duration_s=180.)])
    sink=SimpleNamespace(summary=lambda:{})
    session=runner.FixedQ2SurveySession(plan=plan,pump=object(),camera=object(),locks=[],sink=sink,
                                      output_dir=tmp_path,log=lambda _:None)
    session._require_measurement_readiness=lambda:None
    session._geometry_registered=True
    session._reader_error=RuntimeError('camera disconnected')
    with pytest.raises(runner.CaptureLifecycleError,match='continuous capture failed'):
        session._run_segments()
