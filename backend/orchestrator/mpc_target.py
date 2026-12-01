"""Source-window evidence for active target arrival and sustained MPC tracking."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import math

from ..optimization.models import OptimizationObservation
from .steady_window import steady_window_metrics


LIVE_MINIMUM_HOLD_FRACTION = 10 / 12


@dataclass(frozen=True)
class TargetTrackingSettings:
    tolerance_um: float = 1.0
    acquisition_timeout_s: float = 300.0
    hold_s: float = 120.0
    period_s: float = 10.0
    qualification_windows: int = 6
    maximum_cv_percent: float | None = 10.0
    maximum_invalid_fraction: float = 0.1
    minimum_hold_fraction: float = 0.9
    relative_tolerance: float | None = None

    def __post_init__(self) -> None:
        values = {k: v for k, v in asdict(self).items() if v is not None}
        if (
            any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values.values())
            or min(self.tolerance_um, self.acquisition_timeout_s, self.hold_s, self.period_s) <= 0
            or self.maximum_cv_percent is not None
            and self.maximum_cv_percent <= 0
            or self.relative_tolerance is not None
            and not 0 < self.relative_tolerance < 1
            or type(self.qualification_windows) is not int
            or self.qualification_windows < 6
            or not 0 <= self.maximum_invalid_fraction < 1
            or not LIVE_MINIMUM_HOLD_FRACTION <= self.minimum_hold_fraction <= 1
            or self.hold_s / self.period_s < 6
            or not math.isclose(self.hold_s / self.period_s, round(self.hold_s / self.period_s))
        ):
            raise ValueError("finite target tracking settings and complete hold periods required")


class MPCTargetTracker:
    """Evaluate actual measurements and verified actions, without controlling pumps.

    The denominator includes every scheduled hold period. Missing, rejected and
    restart-overlapping observations retain their missing evidence slots.
    """

    def __init__(
        self, target_um: float, baseline_um: float, started_at: float, settings: TargetTrackingSettings | None = None
    ) -> None:
        if (
            any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (target_um, baseline_um, started_at)
            )
            or min(target_um, baseline_um) <= 0
        ):
            raise ValueError("finite target, measured baseline and clock required")
        self.settings = settings or TargetTrackingSettings()
        self.target_um = float(target_um)
        self.tolerance_um = (
            self.target_um * self.settings.relative_tolerance
            if self.settings.relative_tolerance is not None
            else self.settings.tolerance_um
        )
        self.baseline_um = float(baseline_um)
        self.started_at = float(started_at)
        self.last_end = float(started_at)
        self._last_cycle_end = float(started_at)
        self.qualification = deque(maxlen=self.settings.qualification_windows)
        self.hold_rows = []
        self.transactions = []
        self.first_qualified_at = None
        self.hold_started_at = None
        self.phase = "tracking"
        self.reason = "awaiting_measured_target_arrival"
        self.last_hold = None
        self.failed_holds = 0
        self.active_arrival_proven = False

    @property
    def deadline(self) -> float:
        return self.started_at + self.settings.acquisition_timeout_s + self.settings.hold_s

    def record_transaction(self, transaction_id: str, completed_at: float, before, after) -> None:
        if (
            not transaction_id
            or any(r["id"] == transaction_id for r in self.transactions)
            or not math.isfinite(completed_at)
            or completed_at < self.last_end
            or len(before) != 2
            or len(after) != 2
            or any(not math.isfinite(v) or v <= 0 for v in (*before, *after))
            or max(abs(a - b) for a, b in zip(before, after)) <= 1e-6
        ):
            raise ValueError("unique verified flow-changing transaction required")
        self.transactions.append(dict(id=transaction_id, at=completed_at, before=list(before), after=list(after)))

    def _accepted(self, period: dict) -> bool:
        names = (
            "window_start",
            "window_end",
            "source_start",
            "source_end",
            "mean_um",
            "cv_percent",
            "invalid_fraction",
            "max_source_gap_s",
            "valid_frames",
        )
        if any(
            isinstance(period.get(k), bool)
            or not isinstance(period.get(k), (int, float))
            or not math.isfinite(period[k])
            for k in names
        ):
            return False
        settings = self.settings
        cycle_start = period.get('control_cycle_start', period['window_start'])
        cycle_end = period.get('control_cycle_deadline', period['window_end'])
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (cycle_start, cycle_end))
                or not cycle_start <= period['window_start'] < period['window_end'] <= cycle_end):
            return False
        sampled = 'control_cycle_deadline' in period
        duration = period['window_end'] - period['window_start']
        edge = min(1., duration / 5) if sampled else 1.
        return bool(
            period.get("complete") is True
            and period.get("measurement_valid", True) is True
            and period["mean_um"] > 0
            and period["valid_frames"] >= (max(2, math.ceil(duration)) if sampled else 10)
            and period["cv_percent"] >= 0
            and (settings.maximum_cv_percent is None or period["cv_percent"] <= settings.maximum_cv_percent)
            and 0 <= period["invalid_fraction"] <= settings.maximum_invalid_fraction
            and 0 <= period["max_source_gap_s"] <= 0.5
            and math.isclose(cycle_end - cycle_start, settings.period_s, abs_tol=1e-6)
            and period["window_start"] <= period["source_start"] <= period["window_start"] + edge
            and period["window_end"] - edge <= period["source_end"] <= period["window_end"]
        )

    def observe(self, period: dict, *, now: float) -> dict:
        start, end = period.get("window_start"), period.get("window_end")
        if (
            not math.isfinite(now)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or not math.isfinite(start)
            or not math.isfinite(end)
            or end > now + 1e-6
            or start < self.last_end - 1e-6
            or end <= self.last_end
        ):
            raise ValueError("fresh ordered observation clock required")
        if self.phase in {"succeeded", "timed_out"}:
            return self.snapshot()
        if end > self.deadline + 1e-6:
            return self.advance(now)
        cycle_start = period.get('control_cycle_start', start)
        cycle_end = period.get('control_cycle_deadline', end)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in (cycle_start, cycle_end)):
            cycle_start, cycle_end = start, end
        if not math.isclose(cycle_start, self._last_cycle_end, abs_tol=1e-6):
            self.qualification.clear()
        self._last_cycle_end = cycle_end if isinstance(cycle_end, (int, float)) else end
        self.last_end = end
        accepted = self._accepted(period)
        within = accepted and abs(period["mean_um"] - self.target_um) <= self.tolerance_um
        if self.hold_started_at is not None:
            if start >= self.hold_started_at and end <= self.hold_started_at + self.settings.hold_s + 1e-6:
                self.hold_rows.append(dict(end=end, accepted=accepted, within=bool(within),
                    observed_window_s=end-start, sampled='control_cycle_deadline' in period))
            if end >= self.hold_started_at + self.settings.hold_s:
                self._finish_hold()
                if self.phase == "succeeded":
                    return self.snapshot()
        if accepted:
            self.qualification.append(dict(period))
        else:
            self.qualification.clear()
        if self.hold_started_at is None and len(self.qualification) == self.settings.qualification_windows:
            rows = list(self.qualification)
            observations = [
                OptimizationObservation(
                    0, p.get("q1", 1.0), p.get("q2", 1.0), p["mean_um"], None, p["cv_percent"], p["valid_frames"]
                )
                for p in rows
            ]
            metrics = steady_window_metrics(observations)
            qualified = (
                abs(metrics.mean_um - self.target_um) <= self.tolerance_um
                and (
                    self.settings.maximum_cv_percent is None
                    or metrics.combined_cv_percent <= self.settings.maximum_cv_percent
                )
                and metrics.trend_excursion_um <= max(1.0, 2 * metrics.residual_noise_um)
            )
            if qualified and end <= self.started_at + self.settings.acquisition_timeout_s:
                self.first_qualified_at = self.first_qualified_at or end
                self.hold_started_at = end
                self.phase, self.reason = "holding", "qualified_target_window_starting_hold"
                self.active_arrival_proven = abs(self.baseline_um - self.target_um) > self.tolerance_um and any(
                    t["at"] <= rows[0]["window_start"] for t in self.transactions
                )
        return self.advance(now)

    def _finish_hold(self) -> None:
        expected = round(self.settings.hold_s / self.settings.period_s)
        valid = sum(r["accepted"] for r in self.hold_rows)
        good = sum(r["within"] for r in self.hold_rows)
        self.last_hold = dict(
            expected_windows=expected,
            valid_windows=valid,
            within_windows=good,
            coverage=valid / expected,
            band_fraction=good / expected,
            observed_window_s=sum(r['observed_window_s'] for r in self.hold_rows if r['accepted']),
            observation_scope=('periodically_sampled_control_cycles' if any(r['sampled'] for r in self.hold_rows)
                               else 'full_source_windows'),
        )
        if min(valid, good) / expected >= self.settings.minimum_hold_fraction:
            self.phase, self.reason = "succeeded", "measured_arrival_and_hold_passed"
            return
        self.failed_holds += 1
        self.hold_started_at = None
        self.hold_rows.clear()
        self.qualification.clear()
        self.phase, self.reason = "tracking", "hold_failed_reacquiring_target"

    def advance(self, now: float) -> dict:
        if not math.isfinite(now) or now < self.last_end:
            raise ValueError("monotonic decision clock required")
        if self.phase not in {"succeeded", "timed_out"}:
            if self.hold_started_at is not None and now >= self.hold_started_at + self.settings.hold_s:
                self._finish_hold()
            if self.phase == "succeeded":
                return self.snapshot()
            if now >= self.deadline:
                self.phase, self.reason = "timed_out", "target_hold_not_completed_by_deadline"
            elif self.hold_started_at is None and now >= self.started_at + self.settings.acquisition_timeout_s:
                self.phase, self.reason = "timed_out", "target_not_qualified_by_acquisition_deadline"
        return self.snapshot()

    def snapshot(self) -> dict:
        return dict(
            target_um=self.target_um,
            tolerance_um=self.tolerance_um,
            baseline_um=self.baseline_um,
            phase=self.phase,
            reason=self.reason,
            settings=asdict(self.settings),
            started_at=self.started_at,
            deadline=self.deadline,
            first_qualified_at=self.first_qualified_at,
            hold_started_at=self.hold_started_at,
            active_arrival_proven=self.active_arrival_proven,
            verified_flow_changes=len(self.transactions),
            last_hold=dict(self.last_hold) if self.last_hold else None,
            failed_holds=self.failed_holds,
            physical_scale_verified=False,
            formal_mpc_qualified=False,
        )
