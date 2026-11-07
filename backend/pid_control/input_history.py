"""Bounded committed-input ledger and delayed local response math, without IO."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class AppliedInput:
    transaction_id: str
    committed_at_s: float
    q1: float
    q2: float
    time_uncertainty_s: float = 0.
    running: bool = True


class CommittedInputHistory:
    """Caller supplies successful transactions on one monotonic clock.

    This does not turn a serial readback into an independently measured fluid
    response time. Eviction is recorded; consumers cannot request earlier data.
    """

    def __init__(self, capacity: int = 128) -> None:
        if type(capacity) is not int or capacity < 2:
            raise ValueError("Input history capacity must be at least two")
        self.records: deque[AppliedInput] = deque(maxlen=capacity)
        self.truncated = False

    def commit(self, item: AppliedInput) -> None:
        if (not item.transaction_id or not all(math.isfinite(v) for v in
            (item.committed_at_s, item.q1, item.q2, item.time_uncertainty_s))
                or type(item.running) is not bool or min(item.q1, item.q2) < 0
                or (item.running and min(item.q1, item.q2) <= 0) or item.time_uncertainty_s < 0):
            raise ValueError("Invalid committed input")
        if self.records and (item.committed_at_s <= self.records[-1].committed_at_s
                or any(item.transaction_id == r.transaction_id for r in self.records)):
            raise ValueError("Duplicate transaction or regressed input clock")
        self.truncated |= len(self.records) == self.records.maxlen
        self.records.append(item)

    def at(self, timestamp_s: float) -> AppliedInput:
        if not math.isfinite(timestamp_s) or not self.records or timestamp_s < self.records[0].committed_at_s:
            raise ValueError("Input history does not cover requested time")
        return next(r for r in reversed(self.records) if r.committed_at_s <= timestamp_s)

    def local_response(self, timestamp_s: float, *, baseline_output: float,
                       gains: tuple[float, float], taus_s: tuple[float, float],
                       delays_s: tuple[float, float]) -> float:
        """Step superposition for a separately identified local two-input model."""
        if (self.truncated or not self.records
                or any(not r.running for r in self.records if r.committed_at_s <= timestamp_s)
                or not math.isfinite(timestamp_s)
                or timestamp_s < self.records[0].committed_at_s
                or not all(math.isfinite(v) for v in (baseline_output, *gains, *taus_s, *delays_s))
                or min(taus_s) <= 0 or min(delays_s) < 0):
            raise ValueError("Invalid or incomplete local response history")
        value = baseline_output
        for before, after in zip(self.records, list(self.records)[1:]):
            for index, delta in enumerate((after.q1 - before.q1, after.q2 - before.q2)):
                elapsed = timestamp_s - after.committed_at_s - delays_s[index]
                if elapsed > 0:
                    value += gains[index] * delta * (1 - math.exp(-elapsed / taus_s[index]))
        return value
