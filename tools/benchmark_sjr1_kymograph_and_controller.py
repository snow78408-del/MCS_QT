"""Integrated validation of KymographTemporalGuard + DecoupledQualityMPCController.

1. Runs KymographTemporalGuard on real chronological saved frames from
   private_chip_20261126_chapter4_new_03/capture_30_50_40 (target_0) with an
   injected stationary dust/occlusion patch, verifying 0% leakage of stationary
   artifacts while preserving real moving droplets.
2. Runs DecoupledQualityMPCController inside run_paired_closed_loop against a
   naive reactive controller (without settling dead-time / quality floor gate)
   over a realistic slow-settling hydrodynamic plant with an injected occlusion
   window, measuring arrival, confirmed restarts, feedback corrections, and stop
   verification.

Zero hardware operations.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.campaign import (
    CampaignProtocol,
    ChronologicalFrameStream,
    ControllerAction,
    DecoupledQualityMPCController,
    FlowPair,
    MockTSPumpPlant,
    WindowObservation,
    log_ratio_to_diameter_um,
    run_paired_closed_loop,
)
from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.kymograph_guard import KymographGuardConfig, KymographTemporalGuard

DEFAULT_CAPTURE_DIR = Path(
    r"E:\MCS_QT_Data\experiments\private_chip_20261126_chapter4_new_03\capture_30_50_40"
)
DEFAULT_ONLINE_BUNDLE = Path(
    r"E:\MCS_QT_Data\analysis\online_default_mpc_20261115_v15\deployment\bundle.json"
)


def validate_kymograph_on_real_frames(capture_dir: Path, bundle_path: Path) -> dict[str, Any]:
    stream = ChronologicalFrameStream(capture_dir, phase_filter=("target_0",), stride=2, max_frames=30)
    recognizer, _ = load_yolo_bundle(bundle_path)
    primary_variant = recognizer.parameters.get("variant", "raw")
    guard = KymographTemporalGuard(KymographGuardConfig(buffer_frames=8, min_static_consecutive_frames=4))

    real_moving_total = 0
    real_moving_accepted = 0
    static_injected_total = 0
    static_rejected_after_warmup = 0
    static_box = [200.0, 255.0]

    for step in range(20):
        sf = stream.next_frame(wrap=False)
        gray = sf.gray_rectified.copy()
        # Paint a synthetic stationary dark dust patch at [200, 255] onto every frame
        gray[6:22, 200:255] = 72
        prep = recognizer.prepare(gray)
        real_boxes = [
            row["interval"]
            for row in prep["candidates"]
            if ["yolo", primary_variant] in row["origins"]
            and float(row["yolo_confidence"]) >= 0.50
            and not (min(row["interval"][1], static_box[1]) > max(row["interval"][0], static_box[0]))
        ]
        # Feed both real detected moving droplets AND the stationary dust box
        all_boxes = real_boxes + [static_box]
        res = guard.update(gray, all_boxes)
        accepted_set = {tuple(round(v, 2) for v in p) for p in res["accepted_intervals"]}
        rejected_set = {tuple(round(v, 2) for v in p) for p in res["rejected_stationary_intervals"]}

        for rb in real_boxes:
            real_moving_total += 1
            if tuple(round(v, 2) for v in rb) in accepted_set:
                real_moving_accepted += 1

        if step >= 3:  # after 4-frame warmup (min_static_consecutive_frames=4)
            static_injected_total += 1
            if tuple(round(v, 2) for v in static_box) in rejected_set:
                static_rejected_after_warmup += 1

    return {
        "frames_processed": 20,
        "real_moving_candidates_total": real_moving_total,
        "real_moving_candidates_accepted": real_moving_accepted,
        "real_moving_retention_rate": (real_moving_accepted / real_moving_total) if real_moving_total else None,
        "static_artifact_post_warmup_total": static_injected_total,
        "static_artifact_post_warmup_rejected": static_rejected_after_warmup,
        "static_artifact_rejection_rate": (
            static_rejected_after_warmup / static_injected_total if static_injected_total else None
        ),
    }


class _HydrodynamicSlowSettlingGateway:
    """Realistic slow-settling microfluidic plant BenchGateway with occlusion injection."""

    def __init__(self, *, occlusion_window_indices: Sequence[int] = ()) -> None:
        self._pump = MockTSPumpPlant(initial_flow=FlowPair(40.0, 20.0))
        self._occluded = set(occlusion_window_indices)
        self._win_idx = 0
        self._prev_d = self._steady_diameter(FlowPair(40.0, 20.0))
        self._steps_in_epoch = 10

    @staticmethod
    def _steady_diameter(flow: FlowPair) -> float:
        # True nonlinear chip curve: log(L/W) = 0.88 - 0.16 * ln(Q1/Q2 / 2.0)
        dx = math.log((flow.q1_ul_min / flow.q2_ul_min) / 2.0)
        return log_ratio_to_diameter_um(0.88 - 0.16 * dx, 50.0)

    def current_flow(self) -> FlowPair:
        return self._pump.current_flow

    def remaining_volume_ul(self) -> tuple[float, float]:
        return self._pump.remaining_volume_ul()

    def apply_flow(self, flow: FlowPair, *, kind: str):
        self._prev_d = self._current_diameter()
        tx = self._pump.apply_flow(flow, kind=kind)
        self._steps_in_epoch = 0
        return tx

    def _current_diameter(self) -> float:
        target_d = self._steady_diameter(self._pump.current_flow)
        # First-order transport + hydraulic settling lag (tau ~ 1.2 windows)
        alpha = 1.0 - math.exp(-self._steps_in_epoch / 1.2)
        return self._prev_d + alpha * (target_d - self._prev_d)

    def observe_window(self) -> WindowObservation:
        self._win_idx += 1
        self._steps_in_epoch += 1
        t0 = self._pump.clock_s
        self._pump.advance_time(10.0)
        t1 = self._pump.clock_s
        if self._win_idx in self._occluded:
            return WindowObservation(
                epoch=self._pump.epoch_id,
                window_index=self._win_idx,
                source_start_s=t0,
                source_end_s=t1,
                valid_frames=0,
                expected_frames=5,
                mean_um=None,
                median_um=None,
                regime_label="occluded",
                measurement_quality="rejected",
                flow_readback=self._pump.current_flow,
            )
        d = self._current_diameter()
        return WindowObservation(
            epoch=self._pump.epoch_id,
            window_index=self._win_idx,
            source_start_s=t0,
            source_end_s=t1,
            valid_frames=5,
            expected_frames=5,
            mean_um=d,
            median_um=d,
            cv_percent=0.35,
            regime_label="complete_droplet",
            measurement_quality="accepted",
            flow_readback=self._pump.current_flow,
        )

    def verify_stop(self) -> dict[str, Any]:
        return self._pump.verify_stop()


class _NaiveReactiveProportionalController:
    """Naive reactive baseline (acts immediately without settling wait or quality floor)."""

    def __init__(self, grid: Sequence[FlowPair]) -> None:
        self.name = "naive_reactive_step"
        self._grid = list(grid)
        self._target = 75.0
        self._tol = 0.8

    def reset(self, context: dict[str, Any]) -> None:
        p = context.get("protocol", {})
        self._target = float(p.get("target_diameter_um", 75.0))
        self._tol = float(p.get("tolerance_um", 0.8))

    def propose(self, obs, history, transactions) -> ControllerAction:
        if not obs.is_valid(0.9) or obs.center_um is None:
            return ControllerAction(kind="hold", reason="invalid")
        err = float(obs.center_um) - self._target
        if abs(err) <= self._tol:
            return ControllerAction(kind="hold", reason="in_band")
        cur = obs.flow_readback or self._grid[1]
        idx = min(range(len(self._grid)), key=lambda i: abs(self._grid[i].q1_ul_min - cur.q1_ul_min))
        # Move 1 grid step in direction of error without waiting for hydraulic settling
        nxt_idx = min(len(self._grid) - 1, idx + 1) if err > 0 else max(0, idx - 1)
        if nxt_idx == idx:
            return ControllerAction(kind="hold", reason="at_limit")
        kind = "nominal_step" if not transactions else "feedback_correction"
        return ControllerAction(kind=kind, target_flow=self._grid[nxt_idx], reason="reactive_step")


def validate_paired_decoupled_controller() -> dict[str, Any]:
    grid = [FlowPair(q, 20.0) for q in (30.0, 40.0, 50.0, 60.0, 70.0, 80.0)]
    prior_quality = [0.30, 0.70, 0.85, 0.85, 0.88, 0.80]
    target_d = _HydrodynamicSlowSettlingGateway._steady_diameter(FlowPair(60.0, 20.0))

    protocol = CampaignProtocol(
        protocol_id="sjr1-decoupled-controller-paired-v1",
        paper_track="sjr1",
        mode="paired_closed_loop",
        chip_id="synth_hydrodynamic_plant_01",
        fluid_system="mineral_oil_water",
        baseline_flow=FlowPair(40.0, 20.0),
        target_diameter_um=target_d,
        tolerance_um=0.01 * target_d,
        hold_windows=4,
        window_period_s=10.0,
        max_acquisition_s=180.0,
        min_window_coverage=0.9,
        max_baseline_drift_um=0.5,
        fixed_q2_ul_min=20.0,
    )
    gw = _HydrodynamicSlowSettlingGateway(occlusion_window_indices=(9,))
    ctrl_naive = _NaiveReactiveProportionalController(grid)
    ctrl_decoupled = DecoupledQualityMPCController(
        "decoupled_physics_quality_mpc",
        grid_flows=grid,
        prior_quality=prior_quality,
        settle_windows_after_move=2,
        persistent_error_windows=2,
    )
    res = run_paired_closed_loop(
        gw,
        protocol,
        "naive_reactive",
        ctrl_naive,
        "decoupled_physics_mpc",
        ctrl_decoupled,
    )
    return {
        "completed": res["completed"],
        "comparable": res["comparable"],
        "stop_verified": res["stop_verified"],
        "target_diameter_um": target_d,
        "win_ratio": res["win_ratio"],
        "naive_reactive": {
            "achieved_and_held": res["arms"]["naive_reactive"]["achieved_and_held"],
            "confirmed_restarts": res["arms"]["naive_reactive"]["confirmed_restarts"],
            "feedback_corrections": res["arms"]["naive_reactive"]["feedback_corrections"],
            "time_to_confirmed_hold_s": res["arms"]["naive_reactive"]["time_to_confirmed_hold_s"],
            "final_q1_q2_ratio": res["arms"]["naive_reactive"]["final_q1_q2_ratio"],
        },
        "decoupled_physics_mpc": {
            "achieved_and_held": res["arms"]["decoupled_physics_mpc"]["achieved_and_held"],
            "confirmed_restarts": res["arms"]["decoupled_physics_mpc"]["confirmed_restarts"],
            "feedback_corrections": res["arms"]["decoupled_physics_mpc"]["feedback_corrections"],
            "time_to_confirmed_hold_s": res["arms"]["decoupled_physics_mpc"]["time_to_confirmed_hold_s"],
            "final_q1_q2_ratio": res["arms"]["decoupled_physics_mpc"]["final_q1_q2_ratio"],
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Kymograph guard and DecoupledQualityMPCController.")
    parser.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE_DIR)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    report = {
        "schema": "sjr1-kymograph-and-decoupled-controller-eval-v1",
        "hardware_operations": 0,
        "kymograph_real_frames_validation": validate_kymograph_on_real_frames(args.capture_dir, DEFAULT_ONLINE_BUNDLE),
        "paired_closed_loop_controller_validation": validate_paired_decoupled_controller(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"WROTE {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
