from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from backend.campaign.gates import check_steady_windows
from backend.campaign.live_gateway import LiveOrchestratorGateway
from backend.campaign.models import FlowPair
from backend.campaign.tier1_control import Tier1Settings
from backend.campaign.tier1_supervision import FaultTolerantSupervisoryGate, Tier1Metrology
from backend.vision.special_case_gate import isolate_upstream_ribbon
from tools.analyze_chip2_pancake_metrology import capture
from tools.capture_tier1_live_walls import qualify_and_write_live_walls
from tools.offline_sprint_io import DEFAULT_REGISTRY, read, write, grayscale
from tools.run_control_tier1_experiment import _live_reference_schedule
from tools.tier1_real_adapter_drill import run_drill


def local_evidence(direction="right_to_left"):
    intervals = [(15, 42), (56, 67), (70, 82), (88, 97)]
    ribbons = [(77, 100)]
    if direction == "left_to_right":
        intervals = [(100 - right, 100 - left) for left, right in intervals]
        ribbons = [(0, 23)]
    guard = dict(regime_label="unbroken_filament", upstream_ribbon_reach=.23, upstream_ribbons=ribbons,
                 hard_filament_evidence=False, flow_direction=direction, optical_fault=False,
                 static_artifact=False, phase_sufficient=True, rectified_width_px=100, rectified_height_px=20,
                 source_sha256="a" * 64, category_counts={}, candidate_decisions=[
                     dict(interval=interval, category=category) for interval, category in zip(
                         intervals, ("clean_intact_droplet", "clean_intact_droplet",
                                     "clean_intact_droplet", "unbroken_filament"), strict=True)])
    measurement = dict(plug_intervals_view_px=intervals, rectified_width_px=100, rectified_height_px=20,
                       complete_plug_flags=[True] * 4, plug_lengths_um=[100., 110., 140., 175.])
    return guard, measurement


@pytest.mark.parametrize("direction", ["right_to_left", "left_to_right"])
def test_spatial_gap_boundary_and_candidate_quality(direction):
    guard, measurement = local_evidence(direction)
    decision, indices = isolate_upstream_ribbon(guard, measurement, .5)
    assert indices == (0, 1)
    assert decision["regime_label"] == "complete_droplet"
    assert decision["excluded_upstream_plug_count"] == decision["isolated_downstream_plug_count"] == 2
    assert decision["coexisting_subthreshold_ribbon"]
    guard["candidate_decisions"][0]["category"] = "half_droplet"
    guard["candidate_decisions"][1]["category"] = "occlusion_or_low_snr"
    decision, indices = isolate_upstream_ribbon(guard, measurement, .5)
    assert not indices and decision["regime_label"] == "undetermined"


@pytest.mark.parametrize("fault", ["no_coordinates", "no_phase", "touching", "false_complete", "unreviewed"])
def test_unproven_isolation_releases_no_measurement(fault):
    guard, measurement = local_evidence()
    if fault == "no_coordinates":
        measurement.pop("plug_intervals_view_px")
    elif fault == "no_phase":
        guard["phase_sufficient"] = False
    elif fault == "touching":
        measurement["plug_intervals_view_px"][:2] = [(57, 68), (60, 71)]
    elif fault == "false_complete":
        measurement["complete_plug_flags"][:2] = [False, False]
    else:
        guard["candidate_decisions"].clear()
    decision, indices = isolate_upstream_ribbon(guard, measurement, .5)
    assert not indices and decision["regime_label"] == "undetermined"


def observe(valid=11, *, count=11, fault=None, isolated=False, threshold=.5, windows=1):
    clock = 0.
    period = 3.

    def sleep(duration):
        nonlocal clock
        clock += duration

    def snapshot():
        index = min(count - 1, int((clock % period + 1e-8) / .25))
        span = clock // period * period
        stamp = span + index * .25
        frame_id = int(span / period) * count + index + 1
        guard, measurement = local_evidence()
        if not isolated:
            guard.update(regime_label="complete_droplet", upstream_ribbons=[], upstream_ribbon_reach=None)
            measurement["complete_plug_flags"] = [True, False, False, False]
        wall = "centered"
        if index == 1 and fault == "artifact":
            guard["static_artifact"] = True
        elif index == 1 and fault == "occlusion":
            guard.update(regime_label="occluded", optical_fault=True)
        elif index == 1 and fault == "wall":
            wall = "wall_evidence_unresolved"
        elif index == 1 and fault == "evidence":
            guard.pop("source_sha256")
        elif index == 1 and fault == "hard":
            guard["hard_filament_evidence"] = True
        elif index == 1 and fault == "reach":
            guard.update(upstream_ribbon_reach=.50, upstream_ribbons=[(50, 100)])
        measurement.update(wall_status=wall, frame=dict(frame_id=frame_id, capture_monotonic=stamp),
                           special_case_gate=guard, valid=True, length_coordinates="source_pixels", exposure_us=80.)
        rec = SimpleNamespace(session_id="offline", run_generation=1, frame_id=frame_id,
                              capture_monotonic=stamp, measurement_sample_start=None,
                              generation_measurement=measurement, measurement_quality_valid=index < valid)
        pump = SimpleNamespace(connected=True, comm_established=True, running=True,
                               q1_actual=51. if fault == "flow" and index == 1 else 50., q2_actual=20.)
        return SimpleNamespace(pump_state=pump, recognition=rec)

    gateway = LiveOrchestratorGateway(
        SimpleNamespace(get_snapshot=snapshot), initial_oil_ul=1000, initial_water_ul=1000,
        flow_executor=Mock(), tier1_metrology=Tier1Metrology(), window_duration_s=period,
        poll_interval_s=.125, clock_fn=lambda: clock, sleep_fn=sleep, fresh_frame_coverage=True,
        min_fresh_frames=6, min_fresh_valid_ratio=.75, min_upstream_ribbon_reach=threshold,
    )
    return [gateway.observe_window() for _ in range(windows)]


def test_gateway_only_measures_selected_downstream_and_default_stays_conservative():
    window, = observe(isolated=True)
    assert window.metrology["coexisting_subthreshold_ribbon_frames"] == 11
    assert window.is_valid(.75) and window.median_um > observe()[0].median_um
    assert not observe(isolated=True, threshold=None)[0].valid_frames


def test_fresh_coverage_allows_nine_of_eleven_at_both_gates():
    settings = Tier1Settings.fast_live()
    windows = observe(valid=9, windows=5)
    assert windows[0].metrology["fresh_valid_ratio"] == pytest.approx(9/11)
    gate = FaultTolerantSupervisoryGate(min_coverage=settings.min_coverage)
    assert gate.evaluate(windows[0], restarting=False, exploring=False, safe_anchor=None).allow_measurement
    assert check_steady_windows(windows, min_coverage=settings.min_coverage)["steady"]
    assert not observe(valid=5)[0].is_valid(.75)
    assert not observe(valid=4, count=6)[0].is_valid(.75)
    assert Tier1Settings().min_coverage == .9
    assert Tier1Settings.fast_live(min_coverage=.85).min_coverage == .85


@pytest.mark.parametrize("fault", ["occlusion", "artifact", "wall", "evidence", "flow", "hard", "reach"])
def test_one_fault_vetoes_all_samples(fault):
    window, = observe(fault=fault)
    assert window.center_um is None and window.valid_frames == 0
    if fault in {"hard", "reach"}:
        assert window.regime_label == "unbroken_filament"


@pytest.mark.parametrize("direction,edge,sign", [("right_to_left", 1, -1), ("left_to_right", 0, 1)])
def test_capture_margin_moves_only_upstream_wall_end(tmp_path, direction, edge, sign):
    source = capture("50_80", "generation") / "frames"
    if not source.is_dir():
        pytest.skip("Frozen camera frames unavailable")
    images = [grayscale(path) for path in sorted(source.glob("*.png"))[:12]]
    optical = tmp_path / "optical.json"
    write(optical, dict(pixel_to_micron=1.624667))
    opts = dict(images=images, output_dir=tmp_path, optical_calibration=optical, camera_meta={})
    seed = qualify_and_write_live_walls(prefix="seed", **opts)
    result = qualify_and_write_live_walls(prefix="margin", **opts, upstream_pinch_margin_widths=1.5,
                                          flow_direction=direction, registered_walls_path=Path(seed["walls_file"]))
    walls = read(Path(result["walls_file"]))
    before, after = walls["x1_x2_before_px"], walls["x1_x2_after_px"]
    assert result["qualified"] and walls["upstream_pinch_margin_applied"]
    assert after[1 - edge] == before[1 - edge]
    assert after[edge] - before[edge] == pytest.approx(sign * 1.5 * walls["span_px"], abs=2)
    overlay = cv2.imdecode(np.frombuffer(Path(result["overlay"]).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    magenta_marks = (overlay[:, :, 0] > overlay[:, :, 1] + 40.) & (overlay[:, :, 2] > overlay[:, :, 1] + 40.)
    assert magenta_marks.any()
    short = qualify_and_write_live_walls(prefix="short", **opts, upstream_pinch_margin_widths=100,
                                        registered_walls_path=Path(seed["walls_file"]))
    assert not read(Path(short["walls_file"]))["upstream_pinch_margin_applied"]


def test_reference_guard_and_offset_schedule():
    args = SimpleNamespace(arm="standard_mpc", tolerance_um=1.5, target_um=63.8, schedule=None,
                           schedule_offsets=None, confirmed_band=(61., 66.), allow_hold_only_target=False)
    with pytest.raises(ValueError, match="differ from the shared baseline"):
        _live_reference_schedule(args, 63.7)
    args.allow_hold_only_target = True
    assert _live_reference_schedule(args, 63.7).steps == ((0., 63.8),)
    args.allow_hold_only_target = False
    args.schedule_offsets = "0:+2.0,120:-2.0"
    assert _live_reference_schedule(args, 63.74).steps == ((0., 65.7), (120., 61.7))
    with pytest.raises(ValueError, match="confirmed-band"):
        _live_reference_schedule(args, 64.8)
    with pytest.raises(ValueError, match="explicit shared baseline"):
        _live_reference_schedule(args, None)
    args.confirmed_band = (61., float("inf"))
    with pytest.raises(ValueError, match="ordered finite"):
        _live_reference_schedule(args, 63.74)


def test_recorded_jet_remains_a_mock_anchor_then_stop(tmp_path):
    if not (DEFAULT_REGISTRY.is_file() and capture("70_80", "generation").is_dir()):
        pytest.skip("Frozen jet recording unavailable")
    run_drill(tmp_path, min_upstream_ribbon_reach=.5, cases=("jet",))
    result = read(tmp_path / "real_adapter_live_bridge_drill" / "jet.json")
    assert result["hardware_operations"] == 0 and result["stop"]["verified"]
    assert [row["gate"]["state"] for row in result["windows"]] == [
        "filament_confirmation_hold", "filament_safe_anchor_probe", "filament_confirmation_hold", "safe_stop_required"]
    assert result["windows"][1]["transaction"]["readback"] == FlowPair(50., 20.).to_dict()
    assert all(row["window"]["valid_frames"] == 0 and row["window"]["median_um"] is None
               for row in result["windows"])
