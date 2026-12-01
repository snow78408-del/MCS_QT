from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import pytest

from backend.campaign import (
    CampaignProtocol,
    ControllerAction,
    FlowPair,
    PumpTransactionRecord,
    SealedScanOracle,
    WindowObservation,
    check_span_feasibility,
    check_steady_windows,
    evaluate_hold_qualification,
    run_isolated_restart,
    run_long_horizon_watch,
    run_paired_closed_loop,
    run_sealed_scan,
    write_campaign_bundle,
)


class MockBenchGateway:
    """Deterministic zero-hardware bench simulator enforcing stop verification."""

    def __init__(
        self,
        *,
        initial_flow: FlowPair,
        flow_to_diameter: dict[tuple[float, float], float],
        oil_ul: float = 1000.0,
        water_ul: float = 1000.0,
        low_coverage_flows: set[tuple[float, float]] | None = None,
        drifting_flows: dict[tuple[float, float], list[float]] | None = None,
        drift_after_reset_um: float = 0.0,
        occluded_window_indices: set[int] | None = None,
        stop_verified: bool = True,
    ) -> None:
        self._flow = initial_flow
        self._map = flow_to_diameter
        self._oil_ul = oil_ul
        self._water_ul = water_ul
        self._low_cov = low_coverage_flows or set()
        self._drifting = drifting_flows or {}
        self._drift_step: dict[tuple[float, float], int] = {}
        self._drift_after_reset_um = drift_after_reset_um
        self._occluded = occluded_window_indices or set()
        self._stop_verified = stop_verified
        self._clock = 100.0
        self._epoch = 1
        self._win_idx = 0
        self._resets = 0
        self.stop_calls = 0

    def current_flow(self) -> FlowPair:
        return self._flow

    def remaining_volume_ul(self) -> tuple[float, float]:
        return (self._oil_ul, self._water_ul)

    def apply_flow(self, flow: FlowPair, *, kind: str) -> PumpTransactionRecord:
        t0 = self._clock
        self._clock += 4.8
        self._flow = flow
        self._epoch += 1
        if kind == "baseline_reset":
            self._resets += 1
        return PumpTransactionRecord(
            transaction_id=f"tx-{self._epoch}",
            kind=kind,
            requested=flow,
            encoded=flow,
            readback=flow,
            ok=True,
            stop_started_s=t0,
            stop_verified_s=t0 + 1.0,
            params_verified_s=t0 + 2.5,
            start_called_s=t0 + 3.5,
            run_verified_s=t0 + 4.8,
        )

    def observe_window(self) -> WindowObservation:
        start = self._clock
        end = start + 10.0
        self._clock = end
        self._win_idx += 1
        self._oil_ul = max(0.0, self._oil_ul - self._flow.q1_ul_min / 6.0)
        self._water_ul = max(0.0, self._water_ul - self._flow.q2_ul_min / 6.0)

        key = (round(self._flow.q1_ul_min, 1), round(self._flow.q2_ul_min, 1))
        if self._win_idx in self._occluded:
            return WindowObservation(
                epoch=self._epoch,
                window_index=self._win_idx,
                source_start_s=start,
                source_end_s=end,
                valid_frames=0,
                expected_frames=5,
                mean_um=None,
                median_um=None,
                regime_label="occluded",
                flow_readback=self._flow,
            )
        if key in self._drifting:
            seq = self._drifting[key]
            idx = self._drift_step.get(key, 0)
            self._drift_step[key] = idx + 1
            base_d = seq[min(idx, len(seq) - 1)]
        else:
            base_d = self._map.get(key, 78.0) + (self._drift_after_reset_um if self._resets > 0 else 0.0)
        valid_frames = 3 if key in self._low_cov else 5
        return WindowObservation(
            epoch=self._epoch,
            window_index=self._win_idx,
            source_start_s=start,
            source_end_s=end,
            valid_frames=valid_frames,
            expected_frames=5,
            mean_um=base_d,
            median_um=base_d,
            cv_percent=0.4,
            regime_label="complete_droplet",
            flow_readback=self._flow,
        )

    def verify_stop(self) -> dict[str, Any]:
        self.stop_calls += 1
        return {
            "verified": self._stop_verified,
            "verdict": "STOPPED" if self._stop_verified else "STOP_UNVERIFIED",
            "calls": self.stop_calls,
        }


class ScriptedController:
    def __init__(self, name: str, steps: Sequence[FlowPair], *, fail_on_reset: bool = False) -> None:
        self.name = name
        self._steps = list(steps)
        self._fail_on_reset = fail_on_reset
        self._idx = 0

    def reset(self, context: dict[str, Any]) -> None:
        if self._fail_on_reset:
            raise RuntimeError("controller init boom")
        self._idx = 0

    def propose(
        self,
        observation: WindowObservation,
        history: Sequence[WindowObservation],
        transactions: Sequence[PumpTransactionRecord],
    ) -> ControllerAction:
        if self._idx < len(self._steps):
            flow = self._steps[self._idx]
            kind = "nominal_step" if self._idx == 0 else "feedback_correction"
            self._idx += 1
            return ControllerAction(kind=kind, target_flow=flow)
        return ControllerAction(kind="hold")


def _protocol(mode: str, *, allow_q2: bool = False) -> CampaignProtocol:
    return CampaignProtocol(
        protocol_id=f"proto-{mode}",
        paper_track="sjr1",
        mode=mode,
        chip_id="chip-test-01",
        fluid_system="water-in-hfe7500",
        baseline_flow=FlowPair(50.0, 20.0),
        target_diameter_um=72.0,
        tolerance_um=0.72,
        hold_windows=6,
        max_acquisition_s=200.0,
        fixed_q2_ul_min=None if allow_q2 else 20.0,
        allow_q2_control=allow_q2,
        calibration_sha256="a" * 64,
        model_bundle_sha256="b" * 64,
    )


def test_flow_pair_and_transaction_timestamp_invariants() -> None:
    assert FlowPair(20.2, 20.0).ratio == pytest.approx(1.01)
    with pytest.raises(ValueError, match="Q1 - Q2"):
        FlowPair(20.1, 20.0)
    # ok=True without 5 timestamps must be rejected.
    with pytest.raises(ValueError, match="all 5 monotonic event timestamps"):
        PumpTransactionRecord(
            transaction_id="tx-bad",
            kind="nominal_step",
            requested=FlowPair(50.0, 20.0),
            encoded=FlowPair(50.0, 20.0),
            readback=FlowPair(50.0, 20.0),
            ok=True,
        )


def test_steady_gate_rejects_70_to_80_drift_and_hold_rejects_discontinuities() -> None:
    f50 = FlowPair(50.0, 20.0)
    f60 = FlowPair(60.0, 20.0)
    drifting = [
        WindowObservation(1, i + 1, i * 10.0, (i + 1) * 10.0, 5, 5, 70.0 + 2.0 * i, 70.0 + 2.0 * i, flow_readback=f50)
        for i in range(6)
    ]
    res = check_steady_windows(drifting, expected_flow=f50)
    assert res["steady"] is False
    assert res["status"] == "size_variation_unstable"

    # Discontinuity across epoch, time gap, flow change, and rejected quality breaks hold streak.
    mixed = [
        WindowObservation(1, 1, 0.0, 10.0, 5, 5, 72.0, 72.0, flow_readback=f50),
        WindowObservation(1, 2, 10.0, 20.0, 5, 5, 72.0, 72.0, flow_readback=f50),
        WindowObservation(2, 3, 20.0, 30.0, 5, 5, 72.0, 72.0, flow_readback=f50),  # epoch jump
        WindowObservation(2, 4, 40.0, 50.0, 5, 5, 72.0, 72.0, flow_readback=f50),  # 10s gap
        WindowObservation(2, 5, 50.0, 60.0, 5, 5, 72.0, 72.0, flow_readback=f60),  # flow jump
        WindowObservation(2, 6, 60.0, 70.0, 5, 5, 72.0, 72.0, measurement_quality="rejected", flow_readback=f60),
    ]
    hold = evaluate_hold_qualification(mixed, target_um=72.0, tolerance_um=0.72, required_windows=3)
    assert hold["qualified"] is False


def test_sealed_scan_rejects_drift_and_oracle_enforces_dedup_and_reserved_isolation() -> None:
    gw = MockBenchGateway(
        initial_flow=FlowPair(50.0, 20.0),
        flow_to_diameter={(40.0, 20.0): 82.0, (50.0, 20.0): 76.0, (60.0, 20.0): 70.0},
        drifting_flows={(30.0, 20.0): [70.0, 73.0, 76.0, 80.0]},
    )
    res = run_sealed_scan(
        gw,
        _protocol("sealed_scan"),
        grid_flows=[FlowPair(30.0, 20.0), FlowPair(40.0, 20.0), FlowPair(50.0, 20.0), FlowPair(60.0, 20.0)],
        reverse_check_flow=FlowPair(40.0, 20.0),
        dwell_windows=4,
    )
    assert res["completed"] is True
    assert res["stop_verified"] is True
    assert res["stations"][0]["status"] == "size_variation_unstable"
    assert res["stations"][0]["admitted"] is False
    assert res["confirmed_range_um"] == [70.0, 82.0]

    oracle = SealedScanOracle(
        res["stations"],
        max_budget=3,
        reserved_validation_flows=[FlowPair(60.0, 20.0)],
    )
    # Querying reserved validation flow must be blocked.
    with pytest.raises(PermissionError, match="reserved for independent validation"):
        oracle.query("arm_a", FlowPair(60.0, 20.0))
    # Repeat query on same admitted flow charges budget but does NOT double-count admitted_nodes.
    r1 = oracle.query("arm_a", FlowPair(50.0, 20.0))
    r2 = oracle.query("arm_a", FlowPair(50.0, 20.0))
    assert r1["is_repeat_query"] is False
    assert r2["is_repeat_query"] is True
    acc = oracle.accounting("arm_a")
    assert acc["exploration_attempts"] == 2
    assert acc["repeat_attempts"] == 1
    assert acc["admitted_nodes"] == 1
    # Evaluator can still read reserved station independently.
    assert oracle.evaluate_reserved(FlowPair(60.0, 20.0))["median_um"] == pytest.approx(70.0)


def test_paired_closed_loop_resets_arm1_and_marks_drift_mismatch_incomparable() -> None:
    flow_map = {(50.0, 20.0): 76.0, (56.0, 20.0): 72.1, (60.0, 20.0): 69.0}
    # Start gateway at wrong flow 60/20: arm 1 must auto-reset to protocol baseline 50/20!
    gw = MockBenchGateway(initial_flow=FlowPair(60.0, 20.0), flow_to_diameter=flow_map)
    pub = ScriptedController("public_assisted", [FlowPair(56.0, 20.0)])
    priv = ScriptedController("private_only", [FlowPair(56.0, 20.0)])
    res = run_paired_closed_loop(gw, _protocol("paired_closed_loop"), "public_assisted", pub, "private_only", priv)
    assert len(res["reset_transactions"]) == 2
    assert res["comparable"] is True
    assert res["win_ratio"]["winner"] == "tie"

    # Excess drift on second arm makes pair incomparable rather than awarding winner to arm 1!
    gw_drift = MockBenchGateway(
        initial_flow=FlowPair(50.0, 20.0),
        flow_to_diameter=flow_map,
        drift_after_reset_um=0.8,
    )
    res_drift = run_paired_closed_loop(
        gw_drift,
        _protocol("paired_closed_loop"),
        "public_assisted",
        ScriptedController("public_assisted", [FlowPair(56.0, 20.0)]),
        "private_only",
        ScriptedController("private_only", [FlowPair(56.0, 20.0)]),
    )
    assert res_drift["comparable"] is False
    assert res_drift["win_ratio"]["winner"] == "incomparable"
    assert res_drift["arms"]["public_assisted"]["achieved_and_held"] is True
    assert "baseline_drift_exceeded" in res_drift["arms"]["private_only"]["status"]


def test_isolated_restart_distinguishes_step_change_and_stop_failure_safety() -> None:
    gw = MockBenchGateway(
        initial_flow=FlowPair(50.0, 20.0),
        flow_to_diameter={(50.0, 20.0): 76.0, (60.0, 20.0): 70.0},
    )
    iso = run_isolated_restart(
        gw,
        _protocol("isolated_restart"),
        [FlowPair(50.0, 20.0), FlowPair(60.0, 20.0)],
        baseline_windows=2,
        post_restart_windows=2,
    )
    assert iso["episodes"][0]["same_flow_restart"] is True
    assert iso["episodes"][1]["same_flow_restart"] is False

    # Controller reset exception must still call verify_stop!
    gw_err = MockBenchGateway(initial_flow=FlowPair(50.0, 20.0), flow_to_diameter={(50.0, 20.0): 72.0})
    with pytest.raises(RuntimeError, match="controller init boom"):
        run_long_horizon_watch(
            gw_err,
            _protocol("long_horizon_watch"),
            ScriptedController("bad_init", [], fail_on_reset=True),
            max_windows=3,
        )
    assert gw_err.stop_calls == 1

    # Unverified stop must mark completed=False and stop_verification_failed!
    gw_unstop = MockBenchGateway(
        initial_flow=FlowPair(50.0, 20.0),
        flow_to_diameter={(50.0, 20.0): 72.0},
        stop_verified=False,
    )
    watch = run_long_horizon_watch(
        gw_unstop,
        _protocol("long_horizon_watch"),
        ScriptedController("hold", []),
        max_windows=3,
    )
    assert watch["stop_verified"] is False
    assert watch["completed"] is False
    assert watch["aborted_reason"] == "stop_verification_failed"


def test_atomic_bundle_rejection_leaves_no_partial_files_and_allows_retry(tmp_path: Path) -> None:
    proto = _protocol("long_horizon_watch")
    out_dir = tmp_path / "campaign_atomic"
    with pytest.raises(ValueError, match="Reserved bundle filename"):
        write_campaign_bundle(out_dir, proto, {"ok": True}, git_sha="a22dc08", extra_files={"protocol.json": {}})
    assert not out_dir.exists()
    # Immediate retry on the exact same directory must succeed cleanly.
    manifest_path = write_campaign_bundle(out_dir, proto, {"ok": True}, git_sha="a22dc08", extra_files={"extra.json": {"v": 1}})
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert "extra.json" in manifest["files_sha256"]
    with pytest.raises(FileExistsError):
        write_campaign_bundle(out_dir, proto, {"ok": True}, git_sha="a22dc08")


def test_span_feasibility_catches_narrow_1p72um_chip() -> None:
    narrow = check_span_feasibility(77.29, 79.01, tolerance_um=0.78, window_sigma_um=0.20, upper_margin_um=0.25)
    assert narrow["feasible"] is False
    wide = check_span_feasibility(65.0, 85.0, tolerance_um=0.78, window_sigma_um=0.20, upper_margin_um=0.25)
    assert wide["feasible"] is True
