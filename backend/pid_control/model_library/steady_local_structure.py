"""Transfer normalized, locally validated steady shapes between chips."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import TYPE_CHECKING

import numpy as np
from scipy.interpolate import PchipInterpolator

from .models import valid_flows

if TYPE_CHECKING:
    from .steady_specialization import SteadyNode


_FRACTIONS = np.linspace(0., 1., 17)
_HISTORY_SHARE = .5
_MINIMUM_LOG_IMPROVEMENT = .0001
_MINIMUM_LOG_CONTRAST = .005


@dataclass(frozen=True)
class _Profile:
    chip: str
    interior: np.ndarray
    measured: np.ndarray
    anchor_change: float
    correction: np.ndarray


def _profile(chip: str, records: list[tuple[float, dict]], lo: float, hi: float,
             direction: float) -> _Profile | None:
    by_input = defaultdict(list)
    for coordinate, row in records:
        by_input[coordinate].append(row)
    q = np.array(sorted(by_input))
    inside = (q > lo + 1e-7) & (q < hi - 1e-7)
    low_match = np.flatnonzero(abs(q - lo) <= 1e-7)
    high_match = np.flatnonzero(abs(q - hi) <= 1e-7)
    if not inside.any() or len(low_match) != 1 or len(high_match) != 1:
        return None
    values = np.array([mean(np.log([r["mean_ratio"] for r in by_input[v]])) for v in q])
    start, end = values[[low_match[0], high_match[0]]]
    change = end - start
    if change * direction <= _MINIMUM_LOG_CONTRAST:
        return None
    fraction = (q[inside] - lo) / (hi - lo)
    measured = (values[inside] - start) / change - fraction
    # Build the structure from values inside the bracket. External slopes
    # must not introduce a turning point unsupported by measurements here.
    normalized = PchipInterpolator(np.r_[0., fraction, 1.],
                                   np.r_[0., measured + fraction, 1.])
    correction = normalized(_FRACTIONS) - _FRACTIONS
    correction[[0, -1]] = 0.
    return _Profile(chip, fraction, measured * change, float(change), correction)


def _validation(profiles: list[_Profile]) -> tuple[float, float]:
    private, assisted = [], []
    for index, held in enumerate(profiles):
        other = [p.correction for i, p in enumerate(profiles) if i != index]
        correction = np.median(other, axis=0)
        predicted = _HISTORY_SHARE * held.anchor_change * np.interp(
            held.interior, _FRACTIONS, correction
        )
        private.append(float(np.mean(abs(held.measured))))
        assisted.append(float(np.mean(abs(held.measured - predicted))))
    return mean(private), mean(assisted)


def fit_local_structure(ordered: Sequence[SteadyNode], q: np.ndarray, log_lengths: np.ndarray,
                        framework: dict, axis: int) -> dict:
    """Learn bracket-relative curvature with complete donor-chip holdout."""
    intervals = []
    current = ordered[0]
    origin = np.array(current.flow)
    displacement = np.array(ordered[-1].flow) - origin

    def coordinate(flow: Sequence[float]) -> float | None:
        if axis < 2:
            return flow[axis] if abs(flow[1 - axis] - origin[1 - axis]) <= 1e-6 else None
        offset = np.array(flow) - origin
        fraction = float(offset @ displacement / (displacement @ displacement))
        if np.max(abs(offset - fraction * displacement)) <= 1e-6:
            return fraction * q[-1]
        return None

    excluded = {s for node in ordered for s in node.source_sha256} | set(framework["reserved_sources"])
    donors = defaultdict(list)
    for row in framework.get("training_records", ()):
        if (row["chip"] == current.chip or row["domain"] != current.domain
                or row["quality_scope"] != current.quality_scope
                or excluded.intersection(row["source_sha256"])):
            continue
        if (value := coordinate(row["flow"])) is not None:
            donors[row["chip"]].append((value, row))

    for index, (lo, hi) in enumerate(zip(q[:-1], q[1:], strict=True)):
        change = log_lengths[index + 1] - log_lengths[index]
        if abs(change) <= _MINIMUM_LOG_CONTRAST:
            continue
        direction = np.sign(change)
        profiles = [p for chip, records in sorted(donors.items())
                    if (p := _profile(chip, records, lo, hi, direction)) is not None]
        if len(profiles) < 2:
            continue
        curves = np.array([p.correction for p in profiles])
        private_error, shared_error = (
            _validation(profiles) if len(profiles) >= 3 else (None, None)
        )
        accepted = shared_error is not None and shared_error + _MINIMUM_LOG_IMPROVEMENT < private_error
        intervals.append(dict(
            lower=float(lo), upper=float(hi), fractions=_FRACTIONS.tolist(),
            donor_chips=[p.chip for p in profiles], accepted=accepted,
            public_log_correction=(_HISTORY_SHARE * change * np.median(curves, axis=0)).tolist(),
            disagreement_log=(abs(change) * np.std(curves, axis=0)).tolist(),
            leave_chip_out_private_mae_log=private_error,
            leave_chip_out_shared_mae_log=shared_error,
        ))
    status = ("applied" if any(i["accepted"] for i in intervals) else
              "held_chip_benefit_unconfirmed" if intervals else "insufficient_local_measurements")
    return dict(status=status, share=_HISTORY_SHARE, intervals=intervals)


def adjustment(structure: dict, q: float) -> tuple[float, float]:
    """Return the permitted center offset and historical disagreement."""
    for interval in structure["intervals"]:
        if interval["lower"] < q < interval["upper"]:
            x = (q - interval["lower"]) / (interval["upper"] - interval["lower"])
            grid = interval["fractions"]
            center = np.interp(x, grid, interval["public_log_correction"]) if interval["accepted"] else 0.
            return float(center), float(np.interp(x, grid, interval["disagreement_log"]))
    return 0., 0.


def recommend_structure_probe(model: dict, candidates: Iterable[Sequence[float]], *,
                              current_flow: Sequence[float]) -> dict:
    """Rank prequalified, unmeasured workpoints by historical disagreement."""
    from .steady_specialization import flow_coordinate, input_values

    flow_coordinate(model, current_flow)
    structure = model.get("local_structure", {"intervals": []})
    hull = input_values(model)
    measured = {tuple(row["flow"]) for row in model["training_records"]}
    scores = []
    for flow in map(tuple, candidates):
        if flow in measured or not valid_flows(flow):
            continue
        try:
            q = flow_coordinate(model, flow)
        except ValueError:
            continue
        if hull[0] < q < hull[-1]:
            _, spread = adjustment(structure, q)
            if spread > _MINIMUM_LOG_IMPROVEMENT:
                travel = sum(abs(a - b) for a, b in zip(flow, current_flow, strict=True))
                scores.append((spread, travel, flow))
    if not scores:
        return dict(flow=None, status="insufficient_structure_disagreement", execute=False)
    spread, _, flow = min(scores, key=lambda row: (-row[0], row[1], row[2][0] / row[2][1], row[2]))
    return dict(flow=list(flow), historical_disagreement_log=spread,
                status="compare_local_structures", execute=False)
