from __future__ import annotations

import math
import json

import numpy as np
import pytest

from backend.campaign.decoupled_controller import DecoupledQualityMPCController, TargetAuthority
from backend.campaign.live_gateway import ChronologicalFrameStream, MockTSPumpPlant, ReplayFrameBenchGateway
from backend.campaign.models import FlowPair, WindowObservation
from backend.pid_control.model_library.versioned_feedback import (
    EvidenceQuality, OriginalEvidence, assemble_feedback, promotion_gate,
)
from tools.analyze_generation_observation_pair import volume_pair
from tools.audit_route1_1204 import MODES, matched_shrink
from tools.benchmark_library_size_curve import COMMON_GRID, quality_profile, replay
from tools.catalog_generation_regimes import false_submission
from tools.measure_observation_free_spheres import radial_fit
from tools.offline_sprint_io import png, seal


def test_radial_fit_subpixel_recovery_and_roi_truncation() -> None:
    y, x = np.mgrid[:100, :110]
    circle = (42.4, 46.3, 18.7)
    gradient = np.asarray(60 * np.exp(-((np.hypot(x - circle[0], y - circle[1]) - circle[2]) / 1.4) ** 2),
                          dtype=np.float32)
    roi = np.array([[5, 8], [100, 8], [100, 95], [5, 95]], np.float32)
    result = radial_fit(gradient, (42., 46., 19.), roi)
    assert result.status == "accepted"
    assert (result.x, result.y, result.radius) == pytest.approx(circle, abs=.15)
    roi[:, 0] = np.maximum(roi[:, 0], 29.)
    assert radial_fit(gradient, (42., 46., 19.), roi).status == "roi_boundary_truncated"


def test_correction_has_one_shared_scale_and_depth_sensitivity() -> None:
    nominal = volume_pair(36., 70., 30., 1.6, 50., measured_width=False)
    measured = volume_pair(36., 70., 30., 1.6, 50., measured_width=True)
    assert nominal["observation_volume_pl"] == pytest.approx(math.pi * (36 * 1.6) ** 3 / 6000)
    assert nominal["correction"] == pytest.approx(nominal["observation_volume_pl"] / nominal["generation_volume_pl"])
    assert measured["width_um"] == pytest.approx(48.)
    assert volume_pair(36., 70., 30., 1.6, 45., measured_width=True)["correction"] > measured["correction"]
    assert volume_pair(36., 70., 30., 1.6, 55., measured_width=True)["correction"] < measured["correction"]


def test_negative_region_preserves_mixed_frames() -> None:
    assert false_submission([[25., 75.]], [100., 400.]) is False
    assert false_submission([[85., 135.]], [100., 400.]) is True
    assert false_submission([[25., 75.]], None) is None


def test_shrink_audit_uses_independent_reference_and_tracks_absent_match() -> None:
    def result(prediction: list) -> dict:
        return dict(id="one", source="one.png", source_sha256="1" * 64, span_px=28,
                    score={"matches": [dict(reference=[100, 200], prediction=prediction)]})

    args = {MODES[0]: [], MODES[1]: [result([105, 193])]}
    match, = matched_shrink(args)
    assert match["old"] is None and match["old_length_ratio"] is None
    assert match["length_ratio"] == pytest.approx(.88)
    args[MODES[0]].append(result([105, 195]))
    match, = matched_shrink(args)
    assert match["isotropic_over_old_length_ratio"] == pytest.approx(88 / 90)


def test_feedback_equal_chip_weight_and_holdout_isolation() -> None:
    version = "axial-v1"
    state = EvidenceQuality.QUALIFIED_RESPONSE
    flow = (50., 20.)
    a = OriginalEvidence("A", "1" * 64, version, flow, state, axial_lw=1.)
    b = OriginalEvidence("A", "2" * 64, version, flow, state, axial_lw=3.)
    c = OriginalEvidence("B", "3" * 64, version, flow, state, axial_lw=4.)
    unresolved = OriginalEvidence("C", "4" * 64, version, flow, EvidenceQuality.MEASUREMENT_UNRESOLVED)
    result, = assemble_feedback([a, a, b, c, unresolved], metrology_version=version, held_out_chips=["X"])
    assert result["axial_lw"] == pytest.approx(3.)
    assert result["quality_fractions"]["measurement_unresolved"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="holdout"):
        assemble_feedback([c], metrology_version=version, held_out_chips=["B"])
    with pytest.raises(TypeError, match="original"):
        assemble_feedback([{"coefficients": [1., 2.]}], metrology_version=version, held_out_chips=[])


def test_promotion_gates_each_group_even_when_overall_performance_improves() -> None:
    params = dict(parent_version="G0", candidate_version="G1", frozen_chips=["A", "B"],
                  parent_losses={"A": .3, "B": .4}, tolerance=.05)
    blocked = promotion_gate(**params, candidate_losses={"A": .0, "B": .5})
    assert blocked["regressed_chips"] == ["B"]
    assert blocked["active_version"] == blocked["rollback_version"] == "G0"
    passed = promotion_gate(**params, candidate_losses={"A": .2, "B": .39})
    assert passed["promoted"] and passed["active_version"] == "G1" and passed["rollback_version"] == "G0"
    with pytest.raises(ValueError, match="every frozen group"):
        promotion_gate(**params, candidate_losses={"A": .2})


def test_target_replay_uses_learned_quality_and_neutral_fallback(monkeypatch) -> None:
    from tools import benchmark_library_size_curve as curve

    source = "1" * 64
    anchor = curve.START_FLOW
    target = curve.TARGET_FLOWS[0]
    node = dict(chip="A", domain="axial", flow=anchor, mean_ratio=2., standard_error=.01, source_sha256=(source,),
                quality_scope="unvalidated_optical_candidate")
    target_node = dict(node, flow=target, mean_ratio=2.03)
    chip = dict(chip="A", attempts=[dict(flow=anchor, state="usable", node=node),
                                   dict(flow=target, state="usable", node=target_node)])
    donor = dict(chip="B", attempts=[dict(flow=target, state="measurement_unresolved")])
    real = curve.select_decoupled_target_index
    received = []

    def select(belief, band, candidates, quality, grid, current_index, **options):
        received.append((quality.tolist(), options))
        return real(belief, band, candidates, quality, grid, current_index, **options)

    monkeypatch.setattr(curve, "select_decoupled_target_index", select)
    prior = quality_profile([donor])
    result = replay(chip, target, curve.TransitionReference(()), prior, budget=1)
    assert prior[COMMON_GRID.index(target)] == pytest.approx(1 / 3)
    assert received == [(prior.tolist(), dict(quality_mode="floor_gate", quality_floor=.45,
                                             max_step_ul_min=curve.MAX_STEP))]
    assert COMMON_GRID.index(target) in result["target_selection"]["gated_out"]
    assert quality_profile([]).tolist() == [.5] * len(COMMON_GRID)


def test_mpc_rejects_out_of_domain_without_bounded_safe_path() -> None:
    a, b, c = FlowPair(40., 20.), FlowPair(60., 20.), FlowPair(80., 20.)
    controller = DecoupledQualityMPCController(
        grid_flows=(a, b, c), target_authority=TargetAuthority((72., 75.), ((c, (77., 78.)),)),
        volume_correction_factor=1.1, max_step_ul_min=22.,
    )
    controller.reset(dict(baseline_um=74., baseline_flow=a.to_dict(), baseline_metrology=controller.metrology,
                          protocol=dict(target_diameter_um=77.5, tolerance_um=.2)))
    obs = WindowObservation(0, 1, 0., 10., 5, 5, 74., 74., flow_readback=a, metrology=controller.metrology)
    action = controller.propose(obs, [obs], [])
    assert action.kind == "hold" and action.reason == "out_of_domain_rejected" and action.target_flow is None
    trace, = controller.decision_trace
    assert trace["event"] == "out_of_domain_rejected" and trace["metrology"]["volume_correction_factor"] == 1.1


def test_mpc_allows_bounded_evidenced_target_and_audits_mock_readback() -> None:
    a, b, c = FlowPair(40., 20.), FlowPair(60., 20.), FlowPair(80., 20.)
    controller = DecoupledQualityMPCController(
        grid_flows=(a, b, c), target_authority=TargetAuthority((72., 75.), ((b, (72., 75.)), (c, (77., 78.)))),
        max_step_ul_min=22.
    )
    controller.reset(dict(baseline_um=74., baseline_flow=a.to_dict(),
                          protocol=dict(target_diameter_um=77.5, tolerance_um=.2)))
    obs = WindowObservation(0, 1, 0., 10., 5, 5, 74., 74., flow_readback=a, metrology=controller.metrology)
    action = controller.propose(obs, [obs], [])
    assert action.kind == "nominal_step" and action.target_flow == b
    transaction = MockTSPumpPlant(initial_flow=a).apply_flow(action.target_flow, kind=action.kind)
    invalid = WindowObservation(1, 2, 10., 20., 0, 5, None, None, regime_label="occluded",
                                measurement_quality="rejected", flow_readback=transaction.readback)
    assert controller.propose(invalid, [obs, invalid], [transaction]).kind == "hold"
    final = controller.decision_trace[-1]
    assert set(final["prior_transaction_flows"]) == {"requested", "encoded", "readback"}
    assert final["prior_transaction_min_gap_ul_min"] >= .2


def test_manifest_seal_preserves_existing_artifact(tmp_path) -> None:
    path = tmp_path / "original.txt"
    path.write_text("original", encoding="utf-8")
    digest = seal(tmp_path, code=(), inputs={})
    assert len(digest) == 64 and (tmp_path / "manifest.json").exists()
    with pytest.raises(FileExistsError):
        seal(tmp_path, code=(), inputs={})
    assert path.read_text(encoding="utf-8") == "original"


def test_reviewed_gateway_filters_steady_frames_and_blocks_occlusion(tmp_path) -> None:
    rows = []
    for sec in (30., 60., 65., 180.):
        name = f"{int(sec)}.png"
        png(tmp_path / name, np.full((28, 140), 115, np.uint8))
        rows.append(dict(image=name, phase="generation", elapsed_s=sec, host_monotonic_s=sec + 800.))
    (tmp_path / "frame_manifest.ndjson").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    stream = ChronologicalFrameStream(tmp_path, phase_filter=("generation",), phase_elapsed_range_s=(60., 180.))
    assert stream.total_frames == 2
    calls = []

    def review(frame):
        calls.append(frame)
        return dict(frame_status="reviewed_optical_candidates", intervals=[[0., 65.], [15., 74.]],
                    model_calls={"dino_candidates": 1})

    gate = ReplayFrameBenchGateway(stream, MockTSPumpPlant(), review, frames_per_window=1,
                                   inject_occluded_window_indices=(2,), reviewed_optical_intervals=True)
    assert gate.observe_window().is_valid()
    assert not gate.observe_window().is_valid()
    assert gate.observe_window().is_valid()
    assert len(calls) == 2
    assert [row["source"].rsplit(".", 1)[0][-2:] for row in gate.frame_audit_log] == ["60", "65", "60"]
