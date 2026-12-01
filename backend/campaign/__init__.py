"""Unified, paper-ready experiment campaign kernel shared by sjr1, sjr2, and sjr3."""
from __future__ import annotations

from .bundle import write_campaign_bundle
from .gates import (
    check_baseline_ready,
    check_span_feasibility,
    check_steady_windows,
    compare_paired_win_ratio,
    evaluate_hold_qualification,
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
    run_paired_closed_loop,
    run_sealed_scan,
)

__all__ = [
    "BenchGateway",
    "CampaignController",
    "CampaignProtocol",
    "ChangeDetector",
    "ControllerAction",
    "FlowPair",
    "PumpTransactionRecord",
    "SealedScanOracle",
    "WindowObservation",
    "check_baseline_ready",
    "check_span_feasibility",
    "check_steady_windows",
    "compare_paired_win_ratio",
    "evaluate_hold_qualification",
    "run_isolated_restart",
    "run_long_horizon_watch",
    "run_paired_closed_loop",
    "run_sealed_scan",
    "write_campaign_bundle",
]
