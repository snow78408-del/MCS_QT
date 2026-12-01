"""Pluggable controller, change-detector, and bench-gateway protocols."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from .models import FlowPair, PumpTransactionRecord, WindowObservation

VALID_ACTION_KINDS = frozenset({"hold", "nominal_step", "feedback_correction", "safe_stop"})


@dataclass(frozen=True, slots=True)
class ControllerAction:
    """Single discrete control decision proposed at the end of a period."""

    kind: str
    target_flow: FlowPair | None = None
    reason: str = ""
    predicted_diameter_um: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_ACTION_KINDS:
            raise ValueError(f"Unsupported action kind: {self.kind!r}")
        if self.kind in {"nominal_step", "feedback_correction"} and self.target_flow is None:
            raise ValueError(f"Action kind {self.kind!r} requires target_flow")


class CampaignController(Protocol):
    """Minimal pluggable interface unifying PID, 1D/2D MPC, and restart-aware MPC."""

    name: str

    def reset(self, context: dict[str, Any]) -> None: ...

    def propose(
        self,
        observation: WindowObservation,
        history: Sequence[WindowObservation],
        transactions: Sequence[PumpTransactionRecord],
    ) -> ControllerAction: ...


class ChangeDetector(Protocol):
    """Optional online drift/change-point monitor (e.g., BOCPD or CUSUM)."""

    def update(self, observation: WindowObservation) -> dict[str, Any]: ...


class BenchGateway(Protocol):
    """Hardware-or-mock boundary encapsulating pump transactions, vision windows, and stop."""

    def current_flow(self) -> FlowPair: ...

    def remaining_volume_ul(self) -> tuple[float, float]: ...

    def apply_flow(self, flow: FlowPair, *, kind: str) -> PumpTransactionRecord: ...

    def observe_window(self) -> WindowObservation: ...

    def verify_stop(self) -> dict[str, Any]: ...
