"""Synthetic campaign inputs, never historical evidence or live-device plans."""
from __future__ import annotations

import json
from pathlib import Path

from test_transient_capture_entrypoints import valid_plan


def write_campaign_plans(directory: Path) -> dict[str, Path]:
    walls = directory / "synthetic_walls.json"
    walls.write_text(json.dumps({"synthetic": True, "walls": [
        {"x1": 0.0, "y1": 0.2, "x2": 1.0, "y2": 0.2},
        {"x1": 0.0, "y1": 0.8, "x2": 1.0, "y2": 0.8},
    ]}), encoding="utf-8")
    # Independent test expectations: do not derive these from CAMPAIGN_PROFILES.
    cases = {
        "PLAN": ("requested_first_two_20260926", [(50, 20), (100, 20)], "Q1", 850),
        "Q2_PLAN": ("requested_q2_steps_20260926", [(100, 10), (100, 30), (100, 40)], "Q2", 1600),
        "Q2_FIRST_PLAN": ("requested_q2_10_only_20260926", [(100, 10)], "Q2", 550),
        "Q2_REPEAT_PLAN": ("requested_q2_10_30_repeat_20260926", [(100, 10), (100, 30)], "Q2", 1100),
        "Q1_FOUR_PLAN": ("requested_q1_60_70_80_90_20260926", [(60, 20), (70, 20), (80, 20), (90, 20)], "Q1", 1600),
    }
    paths = {}
    for name, (profile, flows, label, budget) in cases.items():
        plan = valid_plan(directory / "output")
        plan.update(session_id="synthetic-campaign-test", synthetic=True,
                    onsite_ready_record="SIMULATED readiness for unit tests only")
        plan["apparatus"].update(pump_port="SIMULATED_PORT", camera_unique_id="HIKROBOT:DIRECT:SIMULATED",
                                 wall_proposal=str(walls))
        plan["flow_plan"].update(
            campaign_profile=profile, baseline_q1_ul_min=flows[0][0], baseline_q2_ul_min=flows[0][1],
            q1_allowed_range_ul_min=[40, 120], q2_allowed_range_ul_min=[5, 40], max_step_ul_min=60,
            allow_stopped_safe_initialization=True, max_cumulative_delivery_each_ul=budget,
            steps=[{"label": f"{label}_{q1 if label == 'Q1' else q2}",
                    "q1_ul_min": float(q1), "q2_ul_min": float(q2), "duration_s": 300.0}
                   for q1, q2 in flows],
        )
        paths[name] = directory / f"{name}.json"
        paths[name].write_text(json.dumps(plan), encoding="utf-8")
    return paths
