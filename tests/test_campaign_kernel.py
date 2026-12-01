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
    compare_paired_win_ratio,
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
        drift_after_reset_um: float = 0.0,
        occluded_window_indices: set[int] | None = None,
    ) -> None:
        self._flow = initial_flow
        self._map = flow_to_diameter
        self._oil_ul = oil_ul
        self._water_ul = water_ul
        self._low_cov = low_coverage_flows or set()
        self._drift_after_reset_um = drift_after_reset_um
        self._occluded = occluded_window_indices or set()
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
        # Consume fluid proportionally over 10 s (1/6 min)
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
        return {"verified": True, "verdict": "STOPPED", "calls": self.stop_calls}


class ScriptedController:
    def __init__(self, name: str, steps: Sequence[FlowPair]) -> None:
        self.name = name
        self._steps = list(steps)
        self._idx = 0

    def reset(self, context: dict[str, Any]) -> None:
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


def test_flow_pair_enforces_strict_gap_invariant() -> None:
    assert FlowPair(20.2, 20.0).ratio == pytest.approx(1.01)
    with pytest.raises(ValueError, match="Q1 - Q2"):
        FlowPair(20.1, 20.0)


def test_span_feasibility_catches_narrow_1p72um_chip() -> None:
    narrow = check_span_feasibility(77.29, 79.01, tolerance_um=0.78, window_sigma_um=0.20, upper_margin_um=0.25)
    assert narrow["feasible"] is False
    wide = check_span_feasibility(65.0, 85.0, tolerance_um=0.78, window_sigma_um=0.20, upper_margin_um=0.25)
    assert wide["feasible"] is True


def test_sealed_scan_and_blind_oracle_account_for_failed_attempts() -> None:
    gw = MockBenchGateway(
        initial_flow=FlowPair(50.0, 20.0),
        flow_to_diameter={(30.0, 20.0): 88.0, (40.0, 20.0): 82.0, (50.0, 20.0): 76.0, (60.0, 20.0): 70.0},
        low_coverage_flows={(30.0, 20.0)},
    )
    res = run_sealed_scan(
        gw,
        _protocol("sealed_scan"),
        grid_flows=[FlowPair(30.0, 20.0), FlowPair(40.0, 20.0), FlowPair(50.0, 20.0), FlowPair(60.0, 20.0)],
        reverse_check_flow=FlowPair(40.0, 20.0),
        dwell_windows=4,
    )
    assert res["completed"] is True
    assert res["stop"]["verified"] is True
    assert res["confirmed_range_um"] == [70.0, 82.0]  # 30/20 low-coverage excluded
    assert res["reverse_path_check"]["path_independent"] is True

    oracle = SealedScanOracle(res["stations"], max_budget=2)
    r1 = oracle.query("private_only", FlowPair(30.0, 20.0))
    assert r1["admitted"] is False
    r2 = oracle.query("private_only", FlowPair(60.0, 20.0))
    assert r2["admitted"] is True
    acc = oracle.accounting("private_only")
    assert acc["exploration_attempts"] == 2
    assert acc["admitted_nodes"] == 1
    assert acc["failed_or_low_coverage_attempts"] == 1
    with pytest.raises(RuntimeError, match="exceeded exploration budget"):
        oracle.query("private_only", FlowPair(40.0, 20.0))


def test_paired_closed_loop_win_ratio_and_drift_rejection() -> None:
    flow_map = {(50.0, 20.0): 76.0, (56.0, 20.0): 72.1, (53.0, 20.0): 74.0}
    gw = MockBenchGateway(initial_flow=FlowPair(50.0, 20.0), flow_to_diameter=flow_map)
    pub = ScriptedController("public_assisted", [FlowPair(56.0, 20.0)])
    priv = ScriptedController("private_only", [FlowPair(53.0, 20.0), FlowPair(56.0, 20.0)])
    res = run_paired_closed_loop(
        gw,
        _protocol("paired_closed_loop"),
        "public_assisted",
        pub,
        "private_only",
        priv,
        order=("private_only", "public_assisted"),
    )
    assert res["stop"]["verified"] is True
    assert res["arms"]["public_assisted"]["achieved_and_held"] is True
    assert res["arms"]["private_only"]["achieved_and_held"] is True
    assert res["win_ratio"]["winner"] == "public_assisted"
    assert res["win_ratio"]["decided_at_tier"] == 2  # 1 restart vs 2 restarts

    # Excess baseline drift after reset must abort second arm rather than contaminate comparison.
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
    assert "baseline_drift_exceeded" in res_drift["arms"]["private_only"]["status"]


def test_isolated_restart_long_horizon_and_immutable_bundle(tmp_path: Path) -> None:
    gw = MockBenchGateway(
        initial_flow=FlowPair(50.0, 20.0),
        flow_to_diameter={(50.0, 20.0): 76.0, (58.0, 20.0): 72.0},
        occluded_window_indices={2, 3},
    )
    iso = run_isolated_restart(gw, _protocol("isolated_restart"), [FlowPair(50.0, 20.0)], baseline_windows=2, post_restart_windows=3)
    assert iso["episode_count"] == 1
    assert iso["stop"]["verified"] is True

    gw2 = MockBenchGateway(
        initial_flow=FlowPair(50.0, 20.0),
        flow_to_diameter={(50.0, 20.0): 72.0},
        occluded_window_indices={2, 3},
    )
    watch = run_long_horizon_watch(
        gw2,
        _protocol("long_horizon_watch"),
        ScriptedController("hold_only", []),
        max_windows=6,
    )
    assert watch["abstained_windows"] == 2
    assert watch["valid_windows"] == 4
    assert watch["stop"]["verified"] is True

    proto = _protocol("long_horizon_watch")
    out_dir = tmp_path / "campaign_01"
    manifest_path = write_campaign_bundle(out_dir, proto, watch, git_sha="369b79e")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["protocol_sha256"] == proto.protocol_sha256()
    assert "result.json" in manifest["files_sha256"]
    with pytest.raises(FileExistsError):
        write_campaign_bundle(out_dir, proto, watch, git_sha="369b79e")


def test_fixed_q2_protocol_blocks_unauthorized_water_action() -> None:
    gw = MockBenchGateway(initial_flow=FlowPair(50.0, 20.0), flow_to_diameter={(50.0, 20.0): 76.0})
    bad_ctrl = ScriptedController("bad_q2", [FlowPair(50.0, 21.5)])
    with pytest.raises(ValueError, match="forbids Q2 changes"):
        run_paired_closed_loop(
            gw,
            _protocol("paired_closed_loop", allow_q2=False),
            "bad_q2",
            bad_ctrl,
            "hold",
            ScriptedController("hold", []),
        )
    # Stop must still have been verified inside finally block!
    assert gw.stop_calls == 1
