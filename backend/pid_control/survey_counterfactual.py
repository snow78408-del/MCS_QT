"""Offline, explicitly conditional scalar survey range and inverse workpoints."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def score_hold_windows(
    rows: list[dict],
    end_s: float,
    target_um: float,
    *,
    half_width_um: float = 0.5,
    duration_s: float = 120.0,
    required_fraction: float = 0.9,
) -> dict:
    """Time-weighted simulation scoring; gaps and missing measurements count.

    This only scores declared synthetic scenarios. It cannot grant physical
    range, metrology or real MPC qualification.
    """
    if (
        not all(math.isfinite(v) and v > 0 for v in (end_s, target_um, half_width_um, duration_s, required_fraction))
        or required_fraction > 1
    ):
        raise ValueError("finite positive scoring limits required")
    lower = end_s - duration_s
    covered = truth_good = measured_good = 0.0
    previous_end = -math.inf
    for row in rows:
        start, end = row["start_s"], row["end_s"]
        if not (math.isfinite(start) and math.isfinite(end) and start < end and start >= previous_end):
            raise ValueError("ordered nonoverlapping simulated source windows required")
        previous_end = end
        overlap = max(0.0, min(end_s, end) - max(lower, start))
        covered += overlap
        truth_good += overlap * int(abs(row["scoring_true_um"] - target_um) <= half_width_um)
        value = row["measured_um"]
        measured_good += overlap * int(
            value is not None and math.isfinite(value) and abs(value - target_um) <= half_width_um
        )
    return dict(
        duration_s=duration_s,
        source_coverage_fraction=covered / duration_s,
        true_band_fraction=truth_good / duration_s,
        measured_band_fraction=measured_good / duration_s,
        conditional_success=min(covered, truth_good, measured_good) / duration_s >= required_fraction,
        real_control_qualification_granted=False,
    )


@dataclass(frozen=True)
class ConditionalSurveyPath:
    q1: tuple[float, ...]
    diameters_um: tuple[float, ...]
    q2: float
    source: str

    def __post_init__(self) -> None:
        if (
            len(self.q1) < 2
            or len(self.q1) != len(self.diameters_um)
            or any(
                isinstance(v, bool) or not math.isfinite(v) or v <= 0 for v in (*self.q1, *self.diameters_um, self.q2)
            )
            or any(b <= a for a, b in zip(self.q1, self.q1[1:]))
            or any(q <= self.q2 for q in self.q1)
            or not self.source
        ):
            raise ValueError("ordered finite fixed-Q2 conditional survey path required")

    def diameter(self, q1: float, q2: float) -> float:
        if not math.isfinite(q1) or q2 != self.q2 or not self.q1[0] <= q1 <= self.q1[-1]:
            raise ValueError("no extrapolation or unexcited Q2 change allowed")
        return float(np.interp(q1, self.q1, self.diameters_um))

    def range_report(self) -> dict:
        return dict(
            conditional_nominal_span_um=[min(self.diameters_um), max(self.diameters_um)],
            fixed_q2_ul_min=self.q2,
            flow_span_ul_min=[self.q1[0], self.q1[-1]],
            verified_user_selectable_range_um=None,
            physical_measurement_accepted=False,
            private_establishment_assumed=True,
            continuous_reachability_assumed=True,
            whole_chip_range_verified=False,
            control_authorized=False,
        )

    def suggest(self, target_um: float, *, current_q1: float) -> dict:
        if (
            isinstance(target_um, bool)
            or not math.isfinite(target_um)
            or target_um <= 0
            or not math.isfinite(current_q1)
            or not self.q1[0] <= current_q1 <= self.q1[-1]
        ):
            raise ValueError("positive target and supported current flow required")
        lo, hi = min(self.diameters_um), max(self.diameters_um)
        if not lo <= target_um <= hi:
            raise ValueError("target outside conditional local scope; additional measurements required")
        candidates = []
        for a, b, da, db in zip(self.q1, self.q1[1:], self.diameters_um, self.diameters_um[1:]):
            if min(da, db) <= target_um <= max(da, db):
                q = min(max(current_q1, a), b) if da == db else a + (target_um - da) * (b - a) / (db - da)
                candidates.append((abs(q - current_q1), q, [a, b]))
        _, q, bracket = min(candidates)
        return dict(
            target_um=float(target_um),
            nearest_bracketing_nodes_q1=bracket,
            suggested_q1_ul_min=float(q),
            suggested_q2_ul_min=self.q2,
            conditional_only=True,
            execute=False,
            control_authorized=False,
        )

    def suggest_band(self, lower_um: float, upper_um: float, *, current_q1: float) -> dict:
        if not (math.isfinite(lower_um) and math.isfinite(upper_um) and 0 < lower_um < upper_um):
            raise ValueError("ordered positive user target band required")
        # The setpoint must have model support. Its acceptance tolerance may
        # overlap a support boundary without requiring an extrapolated action.
        return dict(
            self.suggest((lower_um + upper_um) / 2, current_q1=current_q1),
            requested_band_um=[lower_um, upper_um],
            target_policy="band_midpoint_then_measured_feedback",
        )
