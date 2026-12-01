"""End-to-end chronological saved-frame dry-run of sjr1 campaign kernel + fault drills.

Synthesizes a monotonic slow-video stream from real archived PNG frames
(e.g., private_chip_20261126_chapter4_new_03/capture_30_50_40), runs the real
production YOLO + CNN recognition + dormant-by-default SpecialCaseGate inside
ReplayFrameBenchGateway, exercises all four campaign runners (sealed scan,
isolated restart, paired closed-loop, long-horizon watch), executes fault-
injection drills (stop verification failure, occlusion burst, baseline drift),
runs dual-source optical scale reconciliation (nominal camera/microscope optics
vs known 50 um channel width), and writes an atomic audit bundle + slow-video
review clip to E:/MCS_QT_Data/analysis/sjr1_upgrade_20261201/.

Zero hardware operations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.campaign import (
    CampaignProtocol,
    ChronologicalFrameStream,
    ControllerAction,
    FlowPair,
    MockTSPumpPlant,
    ReplayFrameBenchGateway,
    SealedScanOracle,
    run_isolated_restart,
    run_long_horizon_watch,
    run_paired_closed_loop,
    run_sealed_scan,
    write_campaign_bundle,
)
from backend.vision.calibration import reconcile_optical_scale
from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.recognition_preprocess import model_view
from backend.vision.special_case_gate import SpecialCaseGateConfig

DEFAULT_CAPTURE_DIR = Path(
    r"E:\MCS_QT_Data\experiments\private_chip_20261126_chapter4_new_03\capture_30_50_40"
)
DEFAULT_ONLINE_BUNDLE = Path(
    r"E:\MCS_QT_Data\analysis\online_default_mpc_20261115_v15\deployment\bundle.json"
)


class _SimpleTargetController:
    """Minimal CampaignController for frame-sequence dry-run verification."""

    def __init__(self, name: str, *, step_flow: FlowPair) -> None:
        self.name = name
        self._step_flow = step_flow
        self._stepped = False

    def reset(self, context: dict[str, Any]) -> None:
        self._stepped = False

    def propose(self, observation, history, transactions) -> ControllerAction:
        if not self._stepped:
            self._stepped = True
            return ControllerAction(
                kind="nominal_step",
                target_flow=self._step_flow,
                reason="initial_nominal_move",
            )
        return ControllerAction(kind="hold", reason="monitor_hold")


class _SimpleMeanShiftDetector:
    """Simple sliding-window drift detector for long-horizon watch dry-run."""

    def __init__(self, threshold_um: float = 1.5) -> None:
        self._baseline: float | None = None
        self._threshold = float(threshold_um)

    def update(self, observation) -> dict[str, Any]:
        val = observation.center_um
        if val is None or observation.measurement_quality != "accepted":
            return {"change_detected": False, "reason": "non_accepted_window"}
        if self._baseline is None:
            self._baseline = float(val)
            return {"change_detected": False, "baseline_um": self._baseline}
        delta = abs(float(val) - self._baseline)
        return {
            "change_detected": delta >= self._threshold,
            "delta_um": delta,
            "baseline_um": self._baseline,
        }


def build_real_vision_analyzer(bundle_path: Path):
    """Wrap real production YOLO + CNN prepare() into a fast frame analyzer."""
    recognizer, _ = load_yolo_bundle(bundle_path)
    primary_variant = recognizer.parameters.get("variant", "raw")
    min_conf = float(recognizer.parameters.get("review_confidence", recognizer.parameters.get("confidence", 0.75)))

    def _analyze(gray: np.ndarray) -> dict[str, Any]:
        prepared = recognizer.prepare(gray)
        normalized = prepared["normalized"]
        matrix = np.asarray(prepared["matrix"], dtype=np.float64)
        scale = float(matrix[0, 0])
        prob_norm = recognizer.cnn.probability(normalized)
        xs = np.arange(gray.shape[1], dtype=np.float64) * scale
        prob_native = np.interp(xs, np.arange(len(prob_norm), dtype=np.float64), prob_norm)

        cands = [
            row
            for row in prepared["candidates"]
            if ["yolo", primary_variant] in row["origins"] and float(row["yolo_confidence"]) >= min_conf
        ]
        # Keep non-overlapping highest-confidence candidates
        cands.sort(key=lambda r: -float(r["yolo_confidence"]))
        dedup: list[dict[str, Any]] = []
        for row in cands:
            a, b = row["interval"]
            if not any(min(b, p["interval"][1]) > max(a, p["interval"][0]) for p in dedup):
                dedup.append(row)
        return {
            "candidates": dedup,
            "cnn_prob_native": prob_native,
            "ignored_ranges": prepared.get("ignored_ranges", ()),
        }

    return _analyze


def run_dry_run(capture_dir: Path, output_dir: Path, *, export_video: bool = True) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    # Use real steady dripping frames from 'target_0' (or fallback to all frames if absent).
    try:
        stream = ChronologicalFrameStream(capture_dir, phase_filter=("target_0",), stride=20, max_frames=120)
    except ValueError:
        stream = ChronologicalFrameStream(capture_dir, stride=40, max_frames=120)

    first = stream.next_frame(wrap=False)
    stream.reset()
    measured_span_px = float(first.gray_rectified.shape[0] - 1)

    # 1. Dual-source optical scale reconciliation (Hikrobot MV-CS004-10UM 6.9 um pixel pitch, 4x nominal objective)
    scale_reconcil = reconcile_optical_scale(
        sensor_pixel_pitch_um=6.9,
        objective_magnification=4.0,
        relay_magnification=1.0,
        channel_width_um=50.0,
        measured_channel_span_px=measured_span_px,
        channel_span_std_px=0.5,
        channel_width_tolerance_um=2.0,
    )

    video_meta = None
    if export_video:
        video_meta = stream.export_slow_video(output_dir / "chronological_preview_slow.mp4", fps=8.0, max_frames=80)

    analyzer = build_real_vision_analyzer(DEFAULT_ONLINE_BUNDLE)
    gate_cfg = SpecialCaseGateConfig(flow_direction="right_to_left")

    protocol_scan = CampaignProtocol(
        protocol_id="sjr1-chronological-dryrun-v1",
        paper_track="sjr1",
        mode="sealed_scan",
        chip_id="private_chip_20261126_chapter4_new_03_replay",
        fluid_system="mineral_oil_water_replay",
        baseline_flow=FlowPair(40.0, 20.0),
        target_diameter_um=75.0,
        tolerance_um=4.0,
        hold_windows=3,
        window_period_s=10.0,
        max_acquisition_s=60.0,
        min_window_coverage=0.6,
        max_baseline_drift_um=4.0,
        max_steady_spread_um=6.0,
        max_steady_trend_um=4.0,
        fixed_q2_ul_min=20.0,
        allow_q2_control=False,
    )

    # 2. Sealed scan dry-run (3 stations: 40/20, 50/20, 60/20 with 50/20 reserved for blind validation)
    stream.reset()
    pump_scan = MockTSPumpPlant(initial_flow=FlowPair(40.0, 20.0))
    gw_scan = ReplayFrameBenchGateway(
        stream,
        pump_scan,
        analyzer,
        frames_per_window=3,
        gate_config=gate_cfg,
        flow_diameter_shift_um_per_ul=-0.12,
        reference_flow_q1=40.0,
    )
    scan_res = run_sealed_scan(
        gw_scan,
        protocol_scan,
        [FlowPair(40.0, 20.0), FlowPair(50.0, 20.0), FlowPair(60.0, 20.0)],
        reverse_check_flow=FlowPair(40.0, 20.0),
        dwell_windows=2,
    )
    oracle = SealedScanOracle(
        scan_res["stations"],
        max_budget=2,
        reserved_validation_flows=[FlowPair(50.0, 20.0)],
    )
    q_explore = oracle.query("decoupled_arm", FlowPair(40.0, 20.0))
    reserved_blocked = False
    try:
        oracle.query("decoupled_arm", FlowPair(50.0, 20.0))
    except PermissionError:
        reserved_blocked = True
    reserved_eval = oracle.evaluate_reserved(FlowPair(50.0, 20.0))

    # 3. Isolated restart dry-run (same-flow restart at 50/20)
    stream.reset()
    pump_rst = MockTSPumpPlant(initial_flow=FlowPair(50.0, 20.0))
    gw_rst = ReplayFrameBenchGateway(stream, pump_rst, analyzer, frames_per_window=3, gate_config=gate_cfg)
    protocol_rst = CampaignProtocol(
        protocol_id="sjr1-chronological-restart-v1",
        paper_track="sjr1",
        mode="isolated_restart",
        chip_id="private_chip_20261126_chapter4_new_03_replay",
        fluid_system="mineral_oil_water_replay",
        baseline_flow=FlowPair(50.0, 20.0),
        target_diameter_um=75.0,
        tolerance_um=4.0,
        hold_windows=3,
        min_window_coverage=0.6,
        fixed_q2_ul_min=20.0,
    )
    restart_res = run_isolated_restart(
        gw_rst,
        protocol_rst,
        [FlowPair(50.0, 20.0)],
        baseline_windows=2,
        post_restart_windows=3,
    )

    # 4. Paired closed-loop dry-run (Arm A vs Arm B from identical baseline 40/20)
    stream.reset()
    pump_pair = MockTSPumpPlant(initial_flow=FlowPair(40.0, 20.0))
    gw_pair = ReplayFrameBenchGateway(
        stream,
        pump_pair,
        analyzer,
        frames_per_window=3,
        gate_config=gate_cfg,
        flow_diameter_shift_um_per_ul=-0.12,
        reference_flow_q1=40.0,
    )
    st50 = next(s for s in scan_res["stations"] if round(s["requested"]["q1_ul_min"]) == 50)
    target_um = float(st50["median_um"]) if st50["median_um"] is not None else 75.0
    protocol_pair = CampaignProtocol(
        protocol_id="sjr1-chronological-paired-v1",
        paper_track="sjr1",
        mode="paired_closed_loop",
        chip_id="private_chip_20261126_chapter4_new_03_replay",
        fluid_system="mineral_oil_water_replay",
        baseline_flow=FlowPair(40.0, 20.0),
        target_diameter_um=target_um,
        tolerance_um=4.0,
        hold_windows=2,
        window_period_s=10.0,
        max_acquisition_s=50.0,
        min_window_coverage=0.6,
        max_baseline_drift_um=4.0,
        fixed_q2_ul_min=20.0,
    )
    paired_res = run_paired_closed_loop(
        gw_pair,
        protocol_pair,
        "local_baseline",
        _SimpleTargetController("local_baseline", step_flow=FlowPair(50.0, 20.0)),
        "decoupled_quality",
        _SimpleTargetController("decoupled_quality", step_flow=FlowPair(50.0, 20.0)),
    )

    # 5. Long-horizon watch with injected occlusion burst at window 3
    stream.reset()
    pump_watch = MockTSPumpPlant(initial_flow=FlowPair(50.0, 20.0))
    gw_watch = ReplayFrameBenchGateway(
        stream,
        pump_watch,
        analyzer,
        frames_per_window=3,
        gate_config=gate_cfg,
        inject_occluded_window_indices=(3,),
    )
    protocol_watch = CampaignProtocol(
        protocol_id="sjr1-chronological-watch-v1",
        paper_track="sjr1",
        mode="long_horizon_watch",
        chip_id="private_chip_20261126_chapter4_new_03_replay",
        fluid_system="mineral_oil_water_replay",
        baseline_flow=FlowPair(50.0, 20.0),
        target_diameter_um=target_um,
        tolerance_um=4.0,
        min_window_coverage=0.6,
        fixed_q2_ul_min=20.0,
    )
    watch_res = run_long_horizon_watch(
        gw_watch,
        protocol_watch,
        _SimpleTargetController("watch_hold", step_flow=FlowPair(50.0, 20.0)),
        max_windows=5,
        change_detector=_SimpleMeanShiftDetector(threshold_um=1.5),
    )

    # 6. Fault-injection drill: stop verification failure MUST mark completed=False
    stream.reset()
    pump_fault = MockTSPumpPlant(initial_flow=FlowPair(40.0, 20.0), fail_stop_verify=True)
    gw_fault = ReplayFrameBenchGateway(stream, pump_fault, analyzer, frames_per_window=2, gate_config=gate_cfg)
    fault_stop_res = run_sealed_scan(
        gw_fault,
        protocol_scan,
        [FlowPair(40.0, 20.0)],
        dwell_windows=2,
    )

    # 7. Write atomic audit bundle (clean overwrite if re-run)
    import subprocess
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    bundle_dir = output_dir / "dryrun_audit_bundle"
    if bundle_dir.exists():
        shutil.rmtree(bundle_dir)
    manifest_path = write_campaign_bundle(
        bundle_dir,
        protocol=protocol_scan,
        result=scan_res,
        git_sha=git_sha,
        extra_files={
            "optical_scale_reconciliation.json": scale_reconcil.to_dict(),
            "isolated_restart.json": restart_res,
            "paired_closed_loop.json": paired_res,
            "long_horizon_occlusion_watch.json": watch_res,
            "fault_stop_verify.json": fault_stop_res,
        },
    )
    bundle_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    summary = {
        "schema": "sjr1-chronological-frame-dryrun-v1",
        "hardware_operations": 0,
        "capture_dir": str(capture_dir),
        "frames_in_stream": stream.total_frames,
        "rectified_strip_shape": list(first.gray_rectified.shape),
        "slow_video": video_meta,
        "optical_scale_reconciliation": scale_reconcil.to_dict(),
        "sealed_scan": {
            "completed": scan_res["completed"],
            "stop_verified": scan_res["stop_verified"],
            "stations": [
                {
                    "q1": round(s["requested"]["q1_ul_min"], 2),
                    "admitted": s["admitted"],
                    "status": s["status"],
                    "median_um": s["median_um"],
                    "coverage": s["coverage"],
                }
                for s in scan_res["stations"]
            ],
            "oracle_reserved_blocked": reserved_blocked,
            "oracle_explore_status": q_explore["status"],
            "oracle_reserved_eval_status": reserved_eval["status"],
            "frame_audit_clean_bypass_total": sum(r["clean_bypass_count"] for r in gw_scan.frame_audit_log),
            "frame_audit_deep_wakeup_total": sum(r["deep_review_triggered_count"] for r in gw_scan.frame_audit_log),
        },
        "isolated_restart": {
            "completed": restart_res["completed"],
            "same_flow_restart": restart_res["episodes"][0]["same_flow_restart"],
            "stop_verified": restart_res["stop_verified"],
        },
        "paired_closed_loop": {
            "completed": paired_res["completed"],
            "comparable": paired_res["comparable"],
            "stop_verified": paired_res["stop_verified"],
            "win_ratio_winner": paired_res["win_ratio"]["winner"],
        },
        "long_horizon_occlusion_watch": {
            "completed": watch_res["completed"],
            "stop_verified": watch_res["stop_verified"],
            "total_windows": watch_res["total_windows"],
            "valid_windows": watch_res["valid_windows"],
            "abstained_windows": watch_res["abstained_windows"],
            "in_band_fraction_all_windows": watch_res["in_band_fraction_all_windows"],
            "injected_occlusion_audit_frames": sum(1 for r in gw_watch.frame_audit_log if r["inject_occluded"]),
            "injected_occlusion_clean_bypass": sum(
                r["clean_bypass_count"] for r in gw_watch.frame_audit_log if r["inject_occluded"]
            ),
        },
        "fault_stop_verify_drill": {
            "completed": fault_stop_res["completed"],
            "stop_verified": fault_stop_res["stop_verified"],
            "aborted_reason": fault_stop_res["aborted_reason"],
        },
        "audit_bundle_files": sorted(bundle_manifest["files_sha256"].keys()),
    }
    (output_dir / "dryrun_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {output_dir / 'dryrun_summary.json'}")
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run sjr1 chronological saved-frame dry-run.")
    parser.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    run_dry_run(args.capture_dir, args.output_dir, export_video=not args.no_video)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
