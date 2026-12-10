from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from backend.campaign.live_gateway import LiveOrchestratorGateway
from backend.campaign.models import FlowPair, WindowObservation
from backend.campaign.protocols import ControllerAction
from backend.campaign.tier1_control import Tier1Settings
from backend.campaign.tier1_runtime import ReferenceSchedule, run_tier1_campaign
from backend.campaign.tier1_supervision import Tier1Metrology
from backend.vision import special_case_gate
from tools.analyze_chip2_pancake_metrology import OUTPUT as CHIP2, capture
from tools.offline_sprint_io import DEFAULT_REGISTRY, read
from tools.tier1_real_adapter_drill import run_drill


GOOD_TIMES = (0.0, 0.40, 0.80, 1.20, 1.60)
ANCHOR_FLOW = FlowPair(50.0, 20.0)


def observe(stamps=GOOD_TIMES, *, bad_index=None, fault=None, reach=None, fresh=True, threshold=None):
    clock = 0.0
    polls = 0

    def advance(seconds):
        nonlocal clock
        clock += seconds

    def get_snapshot():
        nonlocal polls
        polls += 1
        i = max(j for j, stamp in enumerate(stamps) if stamp <= clock + 1e-8)
        guard = dict(regime_label="complete_droplet", source_sha256="a" * 64, phase_sufficient=True,
                     category_counts={}, upstream_ribbons=[], static_artifact=False, optical_fault=False)
        wall = "centered"
        if fault == "occlusion":
            guard.update(regime_label="occluded", optical_fault=True)
        elif fault == "filament":
            guard.update(regime_label="unbroken_filament", upstream_ribbon_reach=reach)
        elif fault == "wall":
            wall = "wall_evidence_blocked"
        elif fault == "artifact":
            guard["static_artifact"] = True
        elif fault == "evidence":
            guard.pop("phase_sufficient")
        measurement = dict(wall_status=wall, special_case_gate=guard, valid=True, length_coordinates="source_pixels",
                           exposure_us=80.0, frame=dict(frame_id=i + 1, capture_monotonic=stamps[i]),
                           complete_plug_flags=[True], plug_lengths_um=[100.0])
        rec = SimpleNamespace(session_id="offline", run_generation=1, frame_id=i + 1,
                              capture_monotonic=stamps[i], measurement_sample_start=None,
                              generation_measurement=measurement, measurement_quality_valid=i != bad_index)
        pump = SimpleNamespace(connected=True, comm_established=True, running=True,
                               q1_actual=51.0 if fault == "readback" and polls == 4 else 50.0, q2_actual=20.0)
        return SimpleNamespace(pump_state=pump, recognition=rec)

    gateway = LiveOrchestratorGateway(SimpleNamespace(get_snapshot=get_snapshot), initial_oil_ul=1000,
                                      initial_water_ul=1000, flow_executor=Mock(), tier1_metrology=Tier1Metrology(),
                                      window_duration_s=2.5, poll_interval_s=0.05, clock_fn=lambda: clock,
                                      sleep_fn=advance, fresh_frame_coverage=fresh,
                                      min_upstream_ribbon_reach=threshold)
    return gateway.observe_window()


def test_fresh_coverage_counts_frames_and_includes_exact_span_gap_and_ratio_boundaries():
    window = observe((0., .8, 1., 1.2, 1.5))
    assert window.is_valid()
    assert window.valid_frames == window.expected_frames == window.metrology["fresh_frames"] == 5
    assert window.metrology["poll_slots"] > 5
    assert window.metrology["coverage_basis"] == "fresh_recognition_frames"
    boundary = observe(tuple(i / 5 for i in range(10)), bad_index=3)
    assert boundary.is_valid() and boundary.coverage == .9
    legacy = observe(fresh=False)
    assert legacy.expected_frames > 5 and not legacy.is_valid()


@pytest.mark.parametrize(("times", "bad_index"), [
    ((0., .5, 1., 1.5), None),
    ((0., .3, .6, .9, 1.4), None),
    ((0., .9, 1.1, 1.3, 1.5), None),
    (GOOD_TIMES, 2),
])
def test_fresh_coverage_rejects_count_span_gap_and_ratio(times, bad_index):
    window = observe(times, bad_index=bad_index)
    assert window.regime_label == "undetermined" and not window.is_valid()
    assert window.expected_frames == window.metrology["poll_slots"]


@pytest.mark.parametrize("fault", ["wall", "artifact", "occlusion", "filament", "evidence", "readback"])
def test_fresh_coverage_cannot_override_fault(fault):
    window = observe(fault=fault)
    assert window.metrology["fresh_frames"] == 5
    assert not window.is_valid() and window.center_um is None
    assert window.valid_frames == 0


@pytest.mark.parametrize(("reach", "regime", "weak"), [
    (None, "undetermined", 5), (.49, "undetermined", 5), (.50, "unbroken_filament", 0),
])
def test_gateway_ribbon_threshold_never_reports_diameter(reach, regime, weak):
    window = observe(fault="filament", reach=reach, threshold=.5)
    assert window.regime_label == regime and window.center_um is None and window.valid_frames == 0
    assert window.metrology["maximum_ribbon_reach"] == reach
    assert window.metrology["ribbon_reach_threshold"] == .5
    assert window.metrology["subthreshold_or_unlocated_filament_frames"] == weak


@pytest.mark.parametrize(("direction", "ribbon", "reach"), [
    ("right_to_left", (51, 100), .49), ("right_to_left", (50, 100), .5),
    ("left_to_right", (0, 49), .49), ("left_to_right", (0, 50), .5),
    ("right_to_left", (10, 40), None),
])
def test_generation_guard_reports_directional_extent(monkeypatch, direction, ribbon, reach):
    monkeypatch.setattr(special_case_gate, "evaluate_special_case_gate", lambda *a, **k: dict(
        unclosed_ribbons=[ribbon], decisions=[], frame_phase_evidence={"sufficient": True}, category_counts={}))
    gray = np.tile(np.arange(100, dtype=np.uint8), (8, 1))
    options = dict(source_sha256="a" * 64, flow_direction=direction)
    result = special_case_gate.generation_gate_evidence(gray, **options, min_upstream_ribbon_reach=.5)
    assert result["upstream_ribbon_reach"] == reach
    assert result["regime_label"] == ("unbroken_filament" if reach == .5 else "undetermined")
    if reach is not None:
        legacy = special_case_gate.generation_gate_evidence(gray, **options)
        assert legacy["regime_label"] == "unbroken_filament"


def baseline_trial(centers, **options):
    windows = []
    for i, center in enumerate(centers):
        windows.append(WindowObservation(0, i + 1, i * 3., (i + 1) * 3., 5 if center else 0, 5,
                                         center, center, flow_readback=ANCHOR_FLOW,
                                         regime_label="complete_droplet" if center else "unbroken_filament",
                                         metrology=dict(wall_status="centered", static_artifact=False,
                                                        optical_fault=False)))
    gateway = Mock(last_truth_um=None, last_event=None, last_plant_evidence=None)
    gateway.observe_window.side_effect = windows
    gateway.current_flow.return_value = ANCHOR_FLOW
    gateway.remaining_volume_ul.return_value = (1000., 1000.)
    gateway.verify_stop.return_value = {"verified": True}
    controller = Mock(name="controller", settings=replace(Tier1Settings(), period_s=3.0), last_audit={})
    controller.propose.return_value = ControllerAction("hold", reason="test_hold")
    result = run_tier1_campaign(gateway, controller, ReferenceSchedule(((0., 60.),)),
                                chip_id="offline", windows=1, **options)
    gateway.verify_stop.assert_called_once()
    gateway.apply_flow.assert_not_called()
    return result, controller


def test_multi_window_anchor_waits_out_drift_and_uses_steady_median():
    result, controller = baseline_trial([55., 57., 60., 60.2, 60.1, 60.3, 60.4, 61.],
                                        steady_baseline_windows=5, steady_baseline_min_duration_s=15.,
                                        steady_baseline_max_duration_s=30.)
    assert result["status"] == "completed" and len(result["baseline"]) == 7
    assert not result["baseline"][4]["steady_anchor_audit"]["steady"]
    assert result["baseline"][-1]["steady_anchor_audit"]["median_um"] == 60.2
    assert controller.reset.call_args.args[0]["baseline_um"] == 60.2


def test_multi_window_anchor_rejects_at_deadline_and_stops_immediately_on_jet():
    options = dict(steady_baseline_windows=5, steady_baseline_min_duration_s=15., steady_baseline_max_duration_s=15.)
    result, controller = baseline_trial([55., 56., 57., 58., 59.], **options)
    assert result["status"] == "baseline_rejected" and not result["trace"]
    controller.reset.assert_not_called()
    result, controller = baseline_trial([None, None], **options)
    assert [row["gate"] for row in result["baseline"]] == ["filament_confirmation_hold", "safe_stop_required"]
    assert result["status"] == "safe_stop_required" and not result["trace"]
    controller.reset.assert_not_called()


def test_single_window_baseline_default():
    result, controller = baseline_trial([59., 60.])
    assert result["status"] == "completed" and len(result["baseline"]) == 1
    assert controller.reset.call_args.args[0]["baseline_um"] == 59.


def test_multi_window_request_with_default_attempt_budget_allows_one_full_candidate():
    result, controller = baseline_trial([59., 59.1, 59.2, 59.3, 59.4, 59.5], steady_baseline_windows=5)
    assert result["status"] == "completed" and len(result["baseline"]) == 5
    assert controller.reset.call_args.args[0]["baseline_um"] == 59.2


@pytest.mark.skipif(not (DEFAULT_REGISTRY.is_file() and (CHIP2 / "generation_audit.json").is_file()
                         and capture("70_80", "generation").is_dir()), reason="Frozen camera evidence unavailable")
def test_recorded_chip2_70_20_jet_still_reanchors_and_stops(tmp_path):
    run_drill(tmp_path, min_upstream_ribbon_reach=.5, cases=("jet",))
    replay = read(tmp_path / "real_adapter_live_bridge_drill" / "jet.json")
    assert replay["hardware_operations"] == 0 and replay["stop"]["verified"]
    assert [r["gate"]["state"] for r in replay["windows"]] == [
        "filament_confirmation_hold", "filament_safe_anchor_probe", "filament_confirmation_hold", "safe_stop_required"]
    for row in replay["windows"]:
        window = row["window"]
        assert window["metrology"]["maximum_ribbon_reach"] >= .5
        assert window["median_um"] is None and window["valid_frames"] == 0
    anchor = replay["windows"][1]
    assert anchor["anchor_verified"] and anchor["transaction"]["readback"] == ANCHOR_FLOW.to_dict()
