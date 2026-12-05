"""Unified, paper-ready experiment campaign kernel shared by sjr1, sjr2, and sjr3."""
from __future__ import annotations

from .bundle import write_campaign_bundle
from .decoupled_controller import (
    DecoupledQualityMPCController,
    diameter_um_to_log_ratio,
    log_ratio_to_diameter_um,
)
from .gates import (
    check_baseline_ready,
    check_span_feasibility,
    check_steady_windows,
    compare_paired_win_ratio,
    evaluate_hold_qualification,
)
from .live_gateway import (
    ChronologicalFrameStream,
    LiveOrchestratorGateway,
    MockTSPumpPlant,
    ReplayFrameBenchGateway,
    SequencedFrame,
    encode_ts_pump_flow,
    plug_lengths_to_conditional_diameters_um,
)
from .models import (
    CampaignProtocol,
    FlowPair,
    PumpTransactionRecord,
    WindowObservation,
)
from .protocols import BenchGateway, CampaignController, ChangeDetector, ControllerAction
from .runners import (
    SealedScanOracle,
    run_isolated_restart,
    run_long_horizon_watch,
    run_multi_arm_closed_loop,
    run_paired_closed_loop,
    run_sealed_scan,
)

__all__ = [
    "BenchGateway",
    "CampaignController",
    "CampaignProtocol",
    "ChangeDetector",
    "ChronologicalFrameStream",
    "ControllerAction",
    "DecoupledQualityMPCController",
    "FlowPair",
    "LiveOrchestratorGateway",
    "MockTSPumpPlant",
    "PumpTransactionRecord",
    "ReplayFrameBenchGateway",
    "SealedScanOracle",
    "SequencedFrame",
    "WindowObservation",
    "check_baseline_ready",
    "check_span_feasibility",
    "check_steady_windows",
    "compare_paired_win_ratio",
    "diameter_um_to_log_ratio",
    "encode_ts_pump_flow",
    "evaluate_hold_qualification",
    "log_ratio_to_diameter_um",
    "plug_lengths_to_conditional_diameters_um",
    "run_isolated_restart",
    "run_long_horizon_watch",
    "run_multi_arm_closed_loop",
    "run_paired_closed_loop",
    "run_sealed_scan",
    "write_campaign_bundle",
]
