"""Regression tests for sjr1 NC upgrades: decoupled MPC, special-case gate, optical scale, and live/replay gateways."""
from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.campaign import (
    CampaignProtocol,
    ChronologicalFrameStream,
    DecoupledQualityMPCController,
    FlowPair,
    LiveOrchestratorGateway,
    MockTSPumpPlant,
    ReplayFrameBenchGateway,
    diameter_um_to_log_ratio,
    encode_ts_pump_flow,
    log_ratio_to_diameter_um,
    plug_lengths_to_conditional_diameters_um,
    run_isolated_restart,
    run_paired_closed_loop,
    run_sealed_scan,
)
from backend.pid_control.model_library.decoupled_quality_mpc import (
    REFERENCE_50UM_GEOMETRY,
    ChannelGeometry,
    EventTriggerConfig,
    adaptive_observation_noise_log,
    bayesian_exploration_trap_summary,
    dimensionless_coordinates,
    evaluate_event_trigger,
    physics_trend_belief,
    plan_bounded_oil_trajectory,
    select_decoupled_target_index,
)
from backend.pid_control.model_library.local_transition_goal import TransitionReference
from backend.pid_control.model_library.steady_goal_transfer import HistoricalShape
from backend.pid_control.model_library.steady_specialization import SteadyNode
from backend.orchestrator.models import PumpRuntimeState, RecognitionSnapshot, SystemSnapshot, SystemState
from backend.vision.calibration import reconcile_optical_scale
from backend.vision.kymograph_guard import KymographGuardConfig, KymographTemporalGuard
from backend.vision.per_chip_anomaly_dino import (
    PerChipAnomalyDinoBank,
    TemporalBackgroundEstimator,
    expected_span_px_range_for_geometry,
    extract_droplet_and_upstream_neck_crops,
    route1_review_frame,
    select_route1_candidates,
    summarize_ensemble_window,
)
from backend.vision.special_case_gate import SpecialCaseGateConfig, evaluate_special_case_gate
from tools.benchmark_quality_calibration import GRID
from tools.benchmark_target_range import START_FLOW


def _make_node(flow: tuple[float, float], mean_ratio: float, se: float = 0.015) -> SteadyNode:
    return SteadyNode(
        chip="chip_synth",
        domain="unit_test",
        flow=flow,
        mean_ratio=mean_ratio,
        standard_error=se,
        source_sha256=("a" * 64,),
        quality_scope="synthetic",
    )


def test_physics_trend_belief_prevents_high_oil_upward_reversion() -> None:
    anchor = _make_node(GRID[1], mean_ratio=2.45)  # 40/20
    belief = physics_trend_belief(anchor, GRID, None, slope_prior_mean=-0.15, slope_prior_sd=0.25)
    # Observe monotonically decreasing droplet lengths at 60/20 and 70/20
    belief = belief.observe(3, math.log(2.25), 0.01)
    belief = belief.observe(4, math.log(2.15), 0.01)

    means = belief.means[0]
    # Anchor stays exact; extrapolation to 80, 90, 100, 110 must stay strictly below 70 (no upward reversion!)
    assert math.isclose(means[1], math.log(2.45), abs_tol=1e-2)
    assert means[4] > means[5] > means[6] > means[7] > means[8]


def test_decoupled_target_selection_floor_gate_and_low_oil_tie_break() -> None:
    grid = GRID[:5]  # 30..70
    anchor = _make_node(START_FLOW, mean_ratio=2.4)
    belief = physics_trend_belief(anchor, grid, None, slope_prior_mean=-0.15, slope_prior_sd=0.25)
    belief = belief.observe(2, math.log(2.25), 0.01)  # 50/20
    belief = belief.observe(3, math.log(2.10), 0.01)  # 60/20

    # Candidate 0 (30/20) has low quality 0.25 and must be gated out by floor_gate=0.45
    quality = np.asarray([0.25, 0.90, 0.85, 0.85, 0.85], dtype=float)
    chosen, meta = select_decoupled_target_index(
        belief,
        (math.log(2.20), math.log(2.30)),
        [0, 2, 3, 4],
        quality,
        grid,
        current_index=1,
        quality_mode="floor_gate",
        quality_floor=0.45,
    )
    assert chosen == 2
    assert 0 in meta["gated_out"]

    # No eligible candidate means the controller abstains.
    chosen_fb, meta_fb = select_decoupled_target_index(
        belief,
        (math.log(2.20), math.log(2.30)),
        [0, 4],
        np.asarray([0.2, 0.2, 0.2, 0.2, 0.2]),
        grid,
        current_index=1,
        quality_mode="floor_gate",
        quality_floor=0.45,
    )
    assert chosen_fb is None
    assert meta_fb["gated_out"] == [0, 4]

    class EqualTargetProbability:
        def band_probabilities(self, band):
            return np.full(4, 0.8)

    route_grid = [(50, 20), (30, 20), (55, 20), (40, 20)]
    chosen_fast, meta_fast = select_decoupled_target_index(
        EqualTargetProbability(), (0.0, 1.0), [1, 2], np.ones(4),
        route_grid, current_index=0, max_step_ul_min=10,
    )
    assert chosen_fast == 2
    assert meta_fast["trajectory"] == [[55, 20]]


def test_bounded_oil_trajectory_and_exploration_trap_summary() -> None:
    traj = plan_bounded_oil_trajectory(GRID[5], GRID[1], GRID, max_step_ul_min=22.0)  # 80 -> 40
    assert len(traj) == 2
    assert traj[-1] == GRID[1]
    assert abs(traj[0][0] - GRID[5][0]) <= 22.0 + 1e-9
    assert abs(traj[1][0] - traj[0][0]) <= 22.0 + 1e-9
    two_phase_grid = [(50, 20), (60, 22), (70, 24)]
    assert plan_bounded_oil_trajectory(
        two_phase_grid[0], two_phase_grid[-1], two_phase_grid, max_step_ul_min=10.0,
    ) == two_phase_grid[1:]

    trap = bayesian_exploration_trap_summary(
        anchor_diameter_um=75.0,
        candidate_gains_um={"30/20": 1.41, "50/20": 1.13},
        candidate_qualities={"30/20": 0.35, "50/20": 0.81},
    )
    assert trap["gain_only_winner"] == "30/20"
    assert trap["quality_weighted_winner"] == "50/20"
    assert trap["shifted_fixed_point"] is True
    assert trap["threshold_condition_met"] is True


def _synthetic_channel_strip(*, with_bright_filament: bool = False, occluded: bool = False) -> np.ndarray:
    h, w = 32, 320
    if occluded:
        return np.full((h, w), 120, dtype=np.uint8)
    rng = np.random.default_rng(42)
    img = rng.normal(130.0, 2.0, size=(h, w))
    # Draw clean interior droplet at [80, 150]: dark meniscus border + bright water core
    img[6:26, 80:150] = 100.0
    img[11:21, 86:144] = 155.0
    if with_bright_filament:
        # Continuous bright-core water filament extending upstream (> 150) to right edge
        img[4:10, 150:w] = 95.0
        img[22:28, 150:w] = 95.0
        img[11:21, 150:w] = 175.0
    return np.clip(img, 0, 255).astype(np.uint8)


def test_special_case_gate_clean_bypass_vs_filament_half_occlusion_and_gray_zone() -> None:
    cfg = SpecialCaseGateConfig(flow_direction="right_to_left")

    # 1. Clean interior droplet bypasses deep review and enters size feedback
    clean_img = _synthetic_channel_strip(with_bright_filament=False)
    cnn_clean = np.zeros(clean_img.shape[1], dtype=float)
    cnn_clean[82:148] = 0.92
    res_clean = evaluate_special_case_gate(
        clean_img,
        [{"interval": [80.0, 150.0], "yolo_confidence": 0.90, "cnn_body_probability": 0.90, "cnn_agreement": 0.88}],
        cnn_prob_native=cnn_clean,
        config=cfg,
    )
    assert res_clean["clean_bypass_count"] == 1
    assert res_clean["deep_review_triggered_count"] == 0
    assert len(res_clean["size_feedback_eligible_intervals"]) == 1

    # 2. Continuous bright-core upstream filament triggers unbroken_filament & blocks size feedback
    fil_img = _synthetic_channel_strip(with_bright_filament=True)
    res_fil = evaluate_special_case_gate(
        fil_img,
        [{"interval": [80.0, 150.0], "yolo_confidence": 0.92, "cnn_body_probability": 0.90, "cnn_agreement": 0.88}],
        cnn_prob_native=cnn_clean,
        config=cfg,
    )
    dec_fil = res_fil["decisions"][0]
    assert dec_fil["category"] == "unbroken_filament"
    assert dec_fil["size_feedback_eligible"] is False
    assert dec_fil["invoke_deep_reviewer"] is True
    assert "upstream_bright_core_bridge_continuous" in dec_fil["triggers"]

    # 3. Border-touching candidate triggers half_droplet
    res_half = evaluate_special_case_gate(
        clean_img,
        [{"interval": [1.0, 60.0], "yolo_confidence": 0.90, "cnn_body_probability": 0.85, "cnn_agreement": 0.80}],
        cnn_prob_native=cnn_clean,
        config=cfg,
    )
    assert res_half["decisions"][0]["category"] == "half_droplet"
    assert res_half["decisions"][0]["size_feedback_eligible"] is False

    # 4. Occluded flat frame triggers occlusion_or_low_snr
    occ_img = _synthetic_channel_strip(occluded=True)
    res_occ = evaluate_special_case_gate(
        occ_img,
        [{"interval": [80.0, 150.0], "yolo_confidence": 0.90, "cnn_body_probability": 0.90, "cnn_agreement": 0.88}],
        cnn_prob_native=cnn_clean,
        config=cfg,
    )
    assert res_occ["decisions"][0]["category"] == "occlusion_or_low_snr"
    assert res_occ["decisions"][0]["size_feedback_eligible"] is False

    # 5. Weak YOLO confidence triggers gray_zone_disputed and wakes deep reviewer
    res_gray = evaluate_special_case_gate(
        clean_img,
        [{"interval": [80.0, 150.0], "yolo_confidence": 0.42, "cnn_body_probability": 0.85, "cnn_agreement": 0.80}],
        cnn_prob_native=cnn_clean,
        config=cfg,
    )
    assert res_gray["decisions"][0]["category"] == "gray_zone_disputed"
    assert res_gray["decisions"][0]["invoke_deep_reviewer"] is True
    assert res_gray["decisions"][0]["size_feedback_eligible"] is False


def test_optical_scale_reconciliation_flags_nominal_mismatch_and_requires_physical_check() -> None:
    rec = reconcile_optical_scale(
        sensor_pixel_pitch_um=6.9,
        objective_magnification=4.0,
        relay_magnification=1.0,
        channel_width_um=50.0,
        measured_channel_span_px=26.5,
        channel_span_std_px=0.5,
        channel_width_tolerance_um=2.0,
    )
    assert math.isclose(rec.nominal_um_per_px, 6.9 / 4.0, rel_tol=1e-9)
    assert math.isclose(rec.channel_derived_um_per_px, 50.0 / 26.5, rel_tol=1e-9)
    assert rec.status == "nominal_optics_mismatch_use_channel_scale"
    assert rec.independent_physical_verification_required is True
    assert rec.estimated_scale_uncertainty_um_per_px > 0.0

    with pytest.raises(ValueError):
        reconcile_optical_scale(
            sensor_pixel_pitch_um=0.0,
            objective_magnification=4.0,
            channel_width_um=50.0,
            measured_channel_span_px=26.5,
        )


def test_chronological_stream_mock_pump_replay_and_live_orchestrator_gateway(tmp_path: Path) -> None:
    # Build tiny synthetic chronological frame folder
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    strip = _synthetic_channel_strip(with_bright_filament=False)
    for idx in range(6):
        cv2.imwrite(str(frames_dir / f"frame_{idx:04d}.png"), strip)

    stream = ChronologicalFrameStream(tmp_path)
    assert stream.total_frames == 6
    vid = stream.export_slow_video(tmp_path / "preview.mp4", fps=5.0, max_frames=4)
    assert vid["frames_written"] == 4
    assert Path(vid["output_mp4"]).is_file()

    # Verify TS pump encoding and fault injection
    assert math.isclose(encode_ts_pump_flow(60.0), 10000.0 / round(10000.0 / 60.0), rel_tol=1e-12)
    pump = MockTSPumpPlant(initial_flow=FlowPair(40.0, 20.0), fail_stop_verify=True)
    cnn_clean = np.zeros(strip.shape[1], dtype=float)
    cnn_clean[82:148] = 0.92
    gw = ReplayFrameBenchGateway(
        stream,
        pump,
        lambda g: {
            "candidates": [{"interval": [80.0, 150.0], "yolo_confidence": 0.92, "cnn_body_probability": 0.90, "cnn_agreement": 0.90}],
            "cnn_prob_native": cnn_clean,
        },
        frames_per_window=2,
    )
    proto = CampaignProtocol(
        protocol_id="unit-fault-drill",
        paper_track="sjr1",
        mode="sealed_scan",
        chip_id="chip_unit",
        fluid_system="oil_water",
        baseline_flow=FlowPair(40.0, 20.0),
        target_diameter_um=75.0,
        tolerance_um=2.0,
        min_window_coverage=0.8,
        fixed_q2_ul_min=20.0,
    )
    fault_res = run_sealed_scan(gw, proto, [FlowPair(40.0, 20.0)], dwell_windows=2)
    assert fault_res["stop_verified"] is False
    assert fault_res["completed"] is False
    assert fault_res["aborted_reason"] == "stop_verification_failed"

    # Verify LiveOrchestratorGateway over mock orchestrator
    t = [0.0]

    def _clock() -> float:
        return t[0]

    def _sleep(dt: float) -> None:
        t[0] += max(dt, 0.25)

    class _MockOrch:
        def __init__(self) -> None:
            self.fid = 0
            self.q = (50.0, 20.0)
            self.running = True
            self.freeze_frame = False

        def get_snapshot(self):
            self.fid += int(not self.freeze_frame)
            rec = RecognitionSnapshot(
                1, 1, 1, 74.8, 1.0, True, _clock(), "",
                1, 1, True, "", frame_id=self.fid, capture_monotonic=_clock(),
                measurement_quality_valid=True, session_id="test", run_generation=1,
            )
            pump = PumpRuntimeState(
                True, True, True, *self.q, self.running, "",
                q1_actual=self.q[0], q2_actual=self.q[1],
            )
            return SystemSnapshot(
                SystemState.RUNNING if self.running else SystemState.STOPPED, None,
                rec, pump, None, "", "", safety={"stop_verified": not self.running},
            )

        def apply_campaign_flow(self, q1: float, q2: float, *, kind: str) -> dict:
            self.q = (q1, q2)
            base = _clock()
            _sleep(0.5)
            return {
                "ok": True,
                "readback": (q1, q2),
                "stop_started_s": base + 0.1,
                "stop_verified_s": base + 0.2,
                "params_verified_s": base + 0.3,
                "start_called_s": base + 0.4,
                "run_verified_s": base + 0.5,
            }

        def stop(self) -> None:
            self.running = False

    mock_orch = _MockOrch()
    live_gw = LiveOrchestratorGateway(
        mock_orch,
        initial_oil_ul=1000.0,
        initial_water_ul=1000.0,
        flow_executor=mock_orch.apply_campaign_flow,
        window_duration_s=1.0,
        poll_interval_s=0.25,
        clock_fn=_clock,
        sleep_fn=_sleep,
    )
    assert live_gw.current_flow() == FlowPair(50, 20)
    assert live_gw.observe_window().coverage == 1.0
    mock_orch.freeze_frame = True
    assert live_gw.observe_window().coverage == 0.0
    mock_orch.freeze_frame = False
    rst_proto = CampaignProtocol(
        protocol_id="unit-live-rst",
        paper_track="sjr1",
        mode="isolated_restart",
        chip_id="chip_unit",
        fluid_system="oil_water",
        baseline_flow=FlowPair(50.0, 20.0),
        target_diameter_um=75.0,
        tolerance_um=2.0,
        min_window_coverage=0.8,
        fixed_q2_ul_min=20.0,
    )
    rst_res = run_isolated_restart(
        live_gw, rst_proto, [FlowPair(50.0, 20.0)], baseline_windows=1, post_restart_windows=2
    )
    assert rst_res["completed"] is True
    assert rst_res["episodes"][0]["same_flow_restart"] is True
    assert rst_res["stop_verified"] is True

    # Plug geometry helper sanity
    diams = plug_lengths_to_conditional_diameters_um([[10.0, 90.0]], channel_span_px=30.0, channel_width_um=50.0)
    assert len(diams) == 1 and 50.0 < diams[0] < 120.0


def test_per_chip_anomaly_dino_bank_and_route1_dormant_wakeup() -> None:
    class _FakeEncoder:
        def encode_many(self, crops):
            vecs = []
            for c in crops:
                arr = c.astype(np.float64)
                h = arr.shape[0]
                center = float(np.mean(arr[int(h * 0.35) : int(h * 0.65), :]))
                flank = float(np.mean(arr[: max(2, int(h * 0.25)), :]))
                vecs.append([center + 1.0, flank + 1.0, float(np.std(arr)) + 1.0, (center - flank) + 20.0])
            return np.asarray(vecs, dtype=np.float64)

    enc = _FakeEncoder()
    clean = _synthetic_channel_strip(with_bright_filament=False)
    fil = _synthetic_channel_strip(with_bright_filament=True)
    bc, nc = extract_droplet_and_upstream_neck_crops(clean, [80.0, 150.0], flow_direction="right_to_left")
    assert bc.ndim == 2 and nc.ndim == 2

    bank = PerChipAnomalyDinoBank(chip_id="chip_unit_01", flow_direction="right_to_left")
    meta = bank.fit_from_clean_samples(
        enc,
        [(clean, [78.0, 148.0]), (clean, [80.0, 150.0]), (clean, [82.0, 152.0]), (clean, [79.0, 149.0])],
        source_label="any_startup_flow_55_20",
    )
    assert bank.is_ready and meta["bank_size"] == 4

    scores_clean = bank.score_candidates(enc, clean, [[80.0, 150.0]])
    scores_fil = bank.score_candidates(enc, fil, [[80.0, 150.0]])
    assert scores_fil[0].neck_distance > scores_clean[0].neck_distance

    # Clean droplet bypasses DINO completely (dino_wakeup_count == 0)
    cnn_clean = np.zeros(clean.shape[1], dtype=float)
    cnn_clean[82:148] = 0.92
    r_clean = route1_review_frame(
        clean,
        [{"interval": [80.0, 150.0], "yolo_confidence": 0.92, "cnn_body_probability": 0.90, "cnn_agreement": 0.90}],
        cnn_prob_native=cnn_clean,
        dino_bank=bank,
        dino_encoder=enc,
    )
    assert r_clean["dino_wakeup_count"] == 0
    assert len(r_clean["size_feedback_eligible_intervals"]) == 1

    # Gray-zone weak YOLO wakes up Per-Chip AnomalyDINO and rescues normal droplet
    r_gray = route1_review_frame(
        clean,
        [{"interval": [80.0, 150.0], "yolo_confidence": 0.45, "cnn_body_probability": 0.90, "cnn_agreement": 0.90}],
        cnn_prob_native=cnn_clean,
        dino_bank=bank,
        dino_encoder=enc,
    )
    assert r_gray["dino_wakeup_count"] == 1
    assert r_gray["records"][0]["dino_invoked"] is True

    # Out-of-prior channel span holds size feedback safely
    r_bad_span = route1_review_frame(
        clean,
        [{"interval": [80.0, 150.0], "yolo_confidence": 0.92, "cnn_body_probability": 0.90, "cnn_agreement": 0.90}],
        cnn_prob_native=cnn_clean,
        expected_span_px_range=(10.0, 15.0),
    )
    assert r_bad_span["channel_span_within_prior"] is False
    assert r_bad_span["size_feedback_eligible_intervals"] == []


def test_kymograph_guard_rejects_stationary_artifact_and_keeps_moving_droplets() -> None:
    guard = KymographTemporalGuard(KymographGuardConfig(buffer_frames=6, min_static_consecutive_frames=4))
    h, w = 32, 320
    static_box = [180.0, 230.0]
    for t in range(6):
        img = np.full((h, w), 130, dtype=np.uint8)
        # Stationary dark dust patch at [180, 230]
        img[8:24, 180:230] = 75
        # Moving droplet shifting right-to-left by 20 px/frame
        x0 = 260 - t * 25
        moving_box = [float(x0), float(x0 + 45)]
        img[8:24, int(moving_box[0]) : int(moving_box[1])] = 95
        res = guard.update(img, [moving_box, static_box])
        if t >= 3:
            assert static_box in res["rejected_stationary_intervals"]
            assert moving_box in res["accepted_intervals"]


def test_decoupled_quality_mpc_controller_roundtrip_and_occlusion_abstention() -> None:
    d_in = 76.4
    lr = diameter_um_to_log_ratio(d_in, 50.0)
    assert math.isclose(log_ratio_to_diameter_um(lr, 50.0), d_in, rel_tol=1e-6)

    grid = [FlowPair(q, 20.0) for q in (30.0, 40.0, 50.0, 60.0, 70.0)]
    ctrl = DecoupledQualityMPCController(
        grid_flows=grid,
        prior_quality=[0.30, 0.70, 0.85, 0.85, 0.85],
        settle_windows_after_move=1,
        persistent_error_windows=1,
    )
    target_d = log_ratio_to_diameter_um(0.82, 50.0)
    base_d = log_ratio_to_diameter_um(0.90, 50.0)
    ctrl.reset(
        {
            "protocol": {"chip_id": "chip_ctrl", "target_diameter_um": target_d, "tolerance_um": 0.5, "min_window_coverage": 0.9},
            "baseline_um": base_d,
            "baseline_flow": FlowPair(40.0, 20.0).to_dict(),
        }
    )
    # Invalid/occluded window must hold silently
    from backend.campaign import WindowObservation

    occ_obs = WindowObservation(
        epoch=0, window_index=1, source_start_s=0.0, source_end_s=10.0,
        valid_frames=0, expected_frames=5, mean_um=None, median_um=None,
        regime_label="occluded", measurement_quality="rejected", flow_readback=FlowPair(40.0, 20.0),
    )
    act_occ = ctrl.propose(occ_obs, [occ_obs], [])
    assert act_occ.kind == "hold"

    # Valid out-of-band window issues a nominal step toward higher Q1 (smaller droplet)
    val_obs = WindowObservation(
        epoch=0, window_index=2, source_start_s=10.0, source_end_s=20.0,
        valid_frames=5, expected_frames=5, mean_um=base_d, median_um=base_d,
        regime_label="complete_droplet", measurement_quality="accepted", flow_readback=FlowPair(40.0, 20.0),
    )
    act_step = ctrl.propose(val_obs, [occ_obs, val_obs], [])
    assert act_step.kind == "nominal_step"
    assert act_step.target_flow is not None and act_step.target_flow.q1_ul_min > 40.0
    reached = replace(
        val_obs, epoch=1, window_index=3, source_start_s=20.0, source_end_s=30.0,
        mean_um=target_d, median_um=target_d, flow_readback=act_step.target_flow,
    )
    assert ctrl.propose(reached, [val_obs, reached], []).reason == "within_target_band"


def test_route1_cnn_candidates_supplement_without_duplicate_or_weak_threshold() -> None:
    def row(a, b, origin, score=0.0, threshold=0.5):
        return dict(interval=[a, b], origins=[[origin, "local_mlp"]], yolo_confidence=score,
                    cnn_thresholds=[threshold], cnn_body_probability=0.8)

    primary = row(30, 75, "yolo", score=0.8)
    additional = row(90, 140, "cnn")
    additional["origins"].append(["yolo", "raw"])
    additional["yolo_confidence"] = 0.9
    candidates = [row(38, 81, "cnn"), row(150, 190, "cnn", threshold=0.3), additional, primary]
    assert select_route1_candidates(candidates, "local_mlp") == [primary]
    assert select_route1_candidates(candidates, "local_mlp", include_cnn=True) == [
        primary, {**additional, "yolo_confidence": 0.0},
    ]


def test_decoupled_replans_after_first_hop_reaches_target() -> None:
    from backend.campaign import WindowObservation

    start, intermediate, goal = FlowPair(50, 20), FlowPair(55, 21), FlowPair(60, 22)
    baseline_um, target_um = 78.0, 74.0
    nodes = [
        replace(
            _make_node(flow.as_tuple(), math.exp(diameter_um_to_log_ratio(diameter))),
            chip="same_chip",
            standard_error=0.002,
        )
        for flow, diameter in ((start, baseline_um), (goal, target_um))
    ]
    controller = DecoupledQualityMPCController(
        grid_flows=[start, intermediate, goal], calibration_nodes=nodes,
        settle_windows_after_move=1, max_step_ul_min=5.0,
    )
    controller.reset({
        "protocol": {"chip_id": "same_chip", "target_diameter_um": target_um, "tolerance_um": 0.2},
        "baseline_flow": start.to_dict(), "baseline_um": baseline_um,
    })
    initial = WindowObservation(
        epoch=0, window_index=1, source_start_s=0.0, source_end_s=10.0,
        valid_frames=10, expected_frames=10, mean_um=baseline_um, median_um=baseline_um, flow_readback=start,
    )
    assert controller.propose(initial, [initial], []).target_flow == intermediate
    assert controller.decision_trace[-1]["remaining_planned_hops"] == 1
    arrived = replace(
        initial, epoch=1, window_index=2, source_start_s=10.0, source_end_s=20.0,
        mean_um=target_um, median_um=target_um, flow_readback=intermediate,
    )
    assert controller.propose(arrived, [initial, arrived], []).reason == "within_target_band"


def test_route1_v2_flat_field_baseline_bootstrap_dual_channel_and_ensemble() -> None:
    # 1. Static bright-center empty channel (like 20261030 / 20261109: raw center-flank ~+10.5 > 4.5*noise)
    # must NOT false-alarm unbroken_filament once flat-field baseline is subtracted.
    h, w = 32, 320
    rng = np.random.default_rng(7)
    shaded = rng.normal(120.0, 1.5, size=(h, w))
    shaded[3:9, :] -= 6.0
    shaded[23:29, :] -= 6.0
    shaded[10:22, :] += 5.0  # static bright-center empty channel shading across full width!
    # Interior droplet at [80, 150]
    shaded[6:26, 80:150] = 95.0
    shaded[11:21, 86:144] = 165.0
    shaded_u8 = np.clip(shaded, 0, 255).astype(np.uint8)
    cnn_clean = np.zeros(w, dtype=float)
    cnn_clean[82:148] = 0.92
    cfg = SpecialCaseGateConfig(flow_direction="right_to_left")

    res_shaded = evaluate_special_case_gate(
        shaded_u8,
        [{"interval": [80.0, 150.0], "yolo_confidence": 0.90, "cnn_body_probability": 0.90, "cnn_agreement": 0.90}],
        cnn_prob_native=cnn_clean,
        config=cfg,
    )
    assert res_shaded["empty_channel_bright_core_baseline"] > 8.0
    assert res_shaded["decisions"][0]["upstream_bright_core_snr"] < 1.5
    assert res_shaded["decisions"][0]["category"] == "clean_intact_droplet"
    assert res_shaded["decisions"][0]["bootstrap_eligible"] is True

    # 2. Weak CNN agreement with clean physical topology remains bootstrap_eligible (unblocks replacement_02)
    res_weak_cnn = evaluate_special_case_gate(
        shaded_u8,
        [{"interval": [80.0, 150.0], "yolo_confidence": 0.88, "cnn_body_probability": 0.90, "cnn_agreement": 0.15}],
        cnn_prob_native=cnn_clean,
        config=cfg,
    )
    assert res_weak_cnn["decisions"][0]["category"] == "gray_zone_disputed"
    assert res_weak_cnn["decisions"][0]["bootstrap_eligible"] is True

    # 3. Geometry-aware channel span prior scales to 80 and 100 um chips
    lo50, hi50 = expected_span_px_range_for_geometry(50.0, um_per_px=1.9)
    lo100, hi100 = expected_span_px_range_for_geometry(100.0, um_per_px=1.9)
    assert math.isclose(lo100 / lo50, 2.0, rel_tol=1e-6)
    assert hi100 > hi50

    # 4. High-speed TemporalBackgroundEstimator + EnsembleWindowSummary MAD outlier rejection
    bg_est = TemporalBackgroundEstimator(window_frames=7, min_frames=5)
    for k in range(7):
        frame = np.full((h, w), 130, dtype=np.uint8)
        x0 = 20 + k * 35  # uncorrelated droplet positions (simulating fast aliased flow!)
        frame[8:24, x0 : x0 + 30] = 80
        bg_est.update(frame)
    assert bg_est.is_ready and bg_est.background is not None
    assert float(np.median(bg_est.background)) == pytest.approx(130.0, abs=1.0)

    fake_reviews = [
        {
            "size_feedback_eligible_intervals": [[100.0, 165.0]],
            "records": [{"category": "clean_intact_droplet", "final_size_feedback_eligible": True}],
            "dino_wakeup_count": 0,
            "frame_phase_evidence": {"sufficient": True},
        }
        for _ in range(9)
    ] + [
        {
            # Single-frame +80% outlier spike rejected by window MAD consensus
            "size_feedback_eligible_intervals": [[100.0, 220.0]],
            "records": [{"category": "clean_intact_droplet", "final_size_feedback_eligible": True}],
            "dino_wakeup_count": 0,
            "frame_phase_evidence": {"sufficient": True},
        }
    ]
    ens = summarize_ensemble_window(fake_reviews, min_coverage=0.8)
    assert ens.window_quality_status == "accepted"
    assert ens.outlier_rejected_count == 1
    assert ens.effective_droplet_count == 9
    assert ens.median_length_px == pytest.approx(65.0, abs=1e-6)


def test_dimensionless_cross_scale_transfer_and_conformal_event_trigger() -> None:
    # 1. Dimensionless scaling: 50 um donor maps directly onto 100 um chip (scale = 0.25)
    geom50 = REFERENCE_50UM_GEOMETRY
    geom100 = ChannelGeometry(width_um=100.0, height_um=100.0, capillary_scale=1.0)
    assert math.isclose(geom100.hydraulic_scale_to(geom50), 0.25, rel_tol=1e-9)
    coords50 = dimensionless_coordinates(np.asarray([[40.0, 20.0], [80.0, 20.0]]), geom50, geom50)
    coords100 = dimensionless_coordinates(np.asarray([[160.0, 80.0], [320.0, 80.0]]), geom100, geom50)
    assert np.allclose(coords50, coords100, atol=1e-9)

    donor_nodes = [
        _make_node((40.0, 20.0), 2.50),
        _make_node((60.0, 20.0), 2.25),
        _make_node((80.0, 20.0), 2.05),
    ]
    donor_ref = TransitionReference([HistoricalShape(donor_nodes)])
    grid100 = [(160.0, 80.0), (240.0, 80.0), (320.0, 80.0)]
    start100 = SteadyNode(
        chip="chip_100um_test",
        domain="unit_test",
        flow=(160.0, 80.0),
        mean_ratio=2.45,
        standard_error=0.02,
        source_sha256=("c" * 64,),
        quality_scope="synthetic",
    )
    bel_raw = physics_trend_belief(start100, grid100, donor_ref, geometry=None)
    bel_scaled = physics_trend_belief(start100, grid100, donor_ref, geometry=geom100, donor_geometry=geom50)
    # Without dimensionless scaling, 50 um donor is inactive (only 1 local component); with scaling, donor activates (2 components!)
    assert bel_raw.means.shape[0] == 1
    assert bel_scaled.means.shape[0] == 2

    # 2. Adaptive observation noise inflates with higher CV and low conformal p
    n_clean = adaptive_observation_noise_log(cv_percent=1.0, effective_droplet_count=25, coverage=1.0, conformal_p_median=0.7)
    n_noisy = adaptive_observation_noise_log(cv_percent=5.0, effective_droplet_count=4, coverage=0.6, conformal_p_median=0.08)
    assert n_noisy > n_clean

    # 3. Event trigger blocks noise overlapping target band and blocks low-benefit switching
    ev_noise = evaluate_event_trigger(
        measured_um=75.3,
        target_um=74.0,
        tolerance_um=1.0,
        stay_in_band_prob=0.20,
        candidate_in_band_prob=0.90,
        current_flow=(50.0, 20.0),
        candidate_flow=(60.0, 20.0),
        measurement_se_um=0.5,  # 1.96 * 0.5 = 0.98 -> [74.32, 76.28] overlaps [73, 75]!
    )
    assert ev_noise["should_actuate"] is False
    assert ev_noise["reason"] == "within_conformal_uncertainty_band"

    ev_real = evaluate_event_trigger(
        measured_um=76.8,
        target_um=74.0,
        tolerance_um=1.0,
        stay_in_band_prob=0.05,
        candidate_in_band_prob=0.88,
        current_flow=(50.0, 20.0),
        candidate_flow=(60.0, 20.0),
        measurement_se_um=0.15,
    )
    assert ev_real["should_actuate"] is True

    # 4. Controller abstains cleanly on filament_frame_fraction alert
    from backend.campaign import WindowObservation

    grid = [FlowPair(q, 20.0) for q in (40.0, 50.0, 60.0)]
    ctrl = DecoupledQualityMPCController(grid_flows=grid, settle_windows_after_move=1, persistent_error_windows=1)
    ctrl.reset(
        {
            "protocol": {"chip_id": "chip_fil", "target_diameter_um": 74.0, "tolerance_um": 1.0, "min_window_coverage": 0.8},
            "baseline_um": 77.0,
            "baseline_flow": FlowPair(40.0, 20.0).to_dict(),
        }
    )
    fil_obs = WindowObservation(
        epoch=0, window_index=1, source_start_s=0.0, source_end_s=10.0,
        valid_frames=19, expected_frames=20, mean_um=78.5, median_um=78.5,
        cv_percent=1.5, flow_readback=FlowPair(40.0, 20.0),
        filament_frame_fraction=0.45,
    )
    assert ctrl.propose(fil_obs, [fil_obs], []).reason == "abstain_filament_alert"


def test_validate_sjr1_lab_session_checks_calibration_and_pump_gap(tmp_path: Path) -> None:
    import json
    from tools.validate_sjr1_lab_session import validate_session_directory

    (tmp_path / "frame_manifest.ndjson").write_text("{}\n", encoding="utf-8")
    (tmp_path / "registered_geometry.json").write_text('{"walls": [[], []]}', encoding="utf-8")
    (tmp_path / "optical_calibration.json").write_text(
        json.dumps({"stage_micrometer_verified": True}), encoding="utf-8"
    )
    (tmp_path / "campaign_log.json").write_text(
        json.dumps(
            {
                "stop_verified": True,
                "transactions": [
                    {
                        "transaction_id": "tx1",
                        "ok": True,
                        "requested": {"q1_ul_min": 50.0, "q2_ul_min": 20.0},
                        "encoded": {"q1_ul_min": 50.0, "q2_ul_min": 20.0},
                        "readback": {"q1_ul_min": 50.0, "q2_ul_min": 20.0},
                        "stop_started_s": 1.0,
                        "stop_verified_s": 2.0,
                        "params_verified_s": 3.0,
                        "start_called_s": 4.0,
                        "run_verified_s": 5.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rep = validate_session_directory(tmp_path)
    assert rep["ok"] is True

    # Violating Q1 - Q2 >= 0.2 uL/min must fail audit
    (tmp_path / "campaign_log.json").write_text(
        json.dumps(
            {
                "stop_verified": True,
                "transactions": [
                    {
                        "transaction_id": "tx_bad",
                        "ok": True,
                        "requested": {"q1_ul_min": 20.1, "q2_ul_min": 20.0},
                        "encoded": {"q1_ul_min": 20.1, "q2_ul_min": 20.0},
                        "readback": {"q1_ul_min": 20.1, "q2_ul_min": 20.0},
                        "stop_started_s": 1.0,
                        "stop_verified_s": 2.0,
                        "params_verified_s": 3.0,
                        "start_called_s": 4.0,
                        "run_verified_s": 5.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    rep_bad = validate_session_directory(tmp_path)
    assert rep_bad["ok"] is False
