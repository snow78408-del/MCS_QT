"""Time reservations for a complete measurement-to-actuation control cycle."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ControlCycleTiming:
    period_s: float
    acquisition_s: float
    review_s: float
    solve_s: float
    pump_s: float
    margin_s: float

    def __post_init__(self) -> None:
        values = (self.period_s, self.acquisition_s, self.review_s, self.solve_s, self.pump_s, self.margin_s)
        if any(isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in values):
            raise ValueError('Finite positive control-cycle budgets required')
        if not math.isclose(sum(values[1:]), self.period_s, abs_tol=1e-8):
            raise ValueError('Control-cycle phase budgets must sum to the full period')

    @classmethod
    def for_period(cls, period_s: float) -> ControlCycleTiming:
        # Provisional allocations include verified pump readback. Actual stage
        # overruns are rejected and recorded, rather than extending the cycle.
        return cls(period_s, period_s * .10, period_s * .15, period_s * .05,
                   period_s * .65, period_s * .05)

    def deadlines(self, start: float) -> dict[str, float]:
        if not math.isfinite(start) or start <= 0:
            raise ValueError('Finite positive control-cycle start required')
        acquisition = start + self.acquisition_s
        review = acquisition + self.review_s
        solve = review + self.solve_s
        return dict(control_cycle_start=start, acquisition_deadline=acquisition,
                    review_deadline=review, solve_deadline=solve,
                    actuation_deadline=start + self.period_s - self.margin_s,
                    control_cycle_deadline=start + self.period_s,
                    pump_budget_s=self.pump_s)


def require_dispatch_time(deadlines: dict, now: float) -> None:
    """Admit a pump transaction only while its entire reserved slot remains."""
    keys = ('solve_deadline', 'actuation_deadline', 'control_cycle_deadline', 'pump_budget_s')
    if (not math.isfinite(now) or any(isinstance(deadlines.get(k), bool)
            or not isinstance(deadlines.get(k), (int, float)) or not math.isfinite(deadlines[k]) for k in keys)
            or deadlines['pump_budget_s'] <= 0
            or deadlines['actuation_deadline'] >= deadlines['control_cycle_deadline']
            or now > deadlines['solve_deadline']
            or now + deadlines['pump_budget_s'] > deadlines['actuation_deadline']):
        raise ValueError('Insufficient time for verified pump actuation within this control cycle')
