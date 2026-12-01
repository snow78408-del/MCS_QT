"""Offline recommendations of dynamic structures, with private-only parameters."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
import math
from statistics import mean

import numpy as np

from . import differentiated_dynamics as dd
from .controlled_dynamics import DynamicsSpec, isolated_step
from .trajectory_learning import RecordedSequence


@dataclass(frozen=True, order=True)
class Structure:
    order: int
    independent_flows: bool


STRUCTURES = tuple(Structure(order, both) for order, both in product((1, 2), (False, True)))
_TIMING_GRID = tuple(product((3., 10., 30., 90., 180.), (0., 10., 20.)))
_RIDGE = .03**2
HISTORICAL_STRUCTURE_SHARE = .25
_MIN_LOSS_CONTRAST = .01**2


@dataclass(frozen=True)
class PrivateFit:
    structure: Structure
    tau_s: float
    delay_s: float
    coefficients: tuple[float, ...]
    selection_loss: float

    def forecast(self, capture: RecordedSequence, times_s: tuple[float, ...]) -> np.ndarray:
        return features(capture, times_s, self.structure, self.tau_s, self.delay_s) @ self.coefficients


def features(capture: RecordedSequence, times_s: tuple[float, ...], structure: Structure,
             tau_s: float, delay_s: float) -> np.ndarray:
    if not isolated_step(capture):
        raise ValueError('an isolated, recorded flow change is required')
    spec = DynamicsSpec(order=structure.order, tau_s=tau_s, delay_s=delay_s)
    rows = np.asarray([dd.features(capture, t, spec, known_through_s=0.,
                                   window_s=capture.window_duration_s) for t in times_s])
    return rows if structure.independent_flows else rows[:, :1] - rows[:, 1:2]


def _observed(capture: RecordedSequence) -> tuple[tuple[float, ...], np.ndarray]:
    rows = [(t, y) for t, y in zip(capture.end_times_s, capture.lengths_px)
            if t > capture.baseline_end_s and y is not None]
    if len(rows) < 6:
        raise ValueError('six completed private response windows are required')
    times, values = zip(*rows)
    return times, np.log(np.asarray(values) / capture.baseline_px)


def _coefficients(datasets: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray | None:
    # Normalize each independent capture's contribution rather than each frame's.
    x = np.vstack([x / np.sqrt(len(y)) for x, y in datasets])
    y = np.concatenate([y / np.sqrt(len(y)) for _, y in datasets])
    if np.linalg.matrix_rank(x, tol=1e-8) != x.shape[1]:
        return None
    # Use the same weak zero-centered shrinkage in both arms. Near-parallel
    # pump changes can have full numerical rank but give unstable gains.
    return np.linalg.solve(x.T @ x + _RIDGE * np.eye(x.shape[1]), x.T @ y)


def fit_private(calibration: tuple[RecordedSequence, ...], structure: Structure) -> PrivateFit | None:
    """Select time constants and coefficients using this chip's recordings only."""
    dd._cohort(calibration)
    if len({s.chip_group for s in calibration}) != 1:
        raise ValueError('private calibration must belong to one chip')
    observed = [_observed(s) for s in calibration]
    best = None
    for tau_s, delay_s in _TIMING_GRID:
        data = [(features(s, t, structure, tau_s, delay_s), y)
                for s, (t, y) in zip(calibration, observed)]
        coef = _coefficients(data)
        if coef is None:
            continue
        # Use the same chronological split for all candidate structures. With
        # two directions, leaving one out cannot identify two independent gains.
        early = [(x[:len(y)//2], y[:len(y)//2]) for x, y in data]
        local = _coefficients(early)
        if local is None:
            continue
        losses = [float(np.mean((x[len(y)//2:] @ local - y[len(y)//2:])**2)) for x, y in data]
        trial = PrivateFit(structure, tau_s, delay_s, tuple(coef.tolist()), mean(losses))
        if best is None or trial.selection_loss < best.selection_loss:
            best = trial
    return best


def _path(capture: RecordedSequence) -> np.ndarray:
    return np.log(np.asarray([capture.initial_flow, capture.inputs[0]['flow']]))


def _expert_trials(own: tuple[RecordedSequence, ...], structures: tuple[Structure, ...]
                   ) -> list[tuple[np.ndarray, dict[Structure, float]]]:
    if len(own) < 2:
        return []
    trials = []
    for held in own:
        fit_data = tuple(s for s in own if s.source_session != held.source_session)
        times, measured = _observed(held)
        errors = {}
        for structure in structures:
            fit = fit_private(fit_data, structure)
            if fit is not None:
                errors[structure] = float(np.mean((fit.forecast(held, times) - measured)**2))
        trials.append((_path(held), errors))
    return trials


class LocalStructureExperts:
    """Historical local structure scores, with donor parameters discarded."""

    def __init__(self, donors: tuple[RecordedSequence, ...], structures: tuple[Structure, ...] = STRUCTURES):
        dd._cohort(donors)
        self.domain = donors[0].measurement_domain, donors[0].quality_scope
        self.sessions = {s.source_session for s in donors}
        groups = defaultdict(list)
        for capture in donors:
            groups[capture.chip_group].append(capture)
        self.trials = {chip: _expert_trials(tuple(own), structures) for chip, own in sorted(groups.items())}

    def opinions(self, calibration: tuple[RecordedSequence, ...]) -> dict[str, dict[Structure, float]]:
        dd._cohort(calibration)
        if any((s.measurement_domain, s.quality_scope) != self.domain or s.chip_group in self.trials
               or s.source_session in self.sessions for s in calibration):
            raise ValueError('compatible donors must exclude the entire calibration chip and its sessions')
        paths = np.asarray([_path(s) for s in calibration])
        result = {}
        for chip, trials in self.trials.items():
            errors, weights = defaultdict(list), defaultdict(list)
            for action, scores in trials:
                distance = float(np.min(np.linalg.norm((paths - action).reshape(len(paths), -1), axis=1)))
                if distance > .45:
                    continue
                weight = float(np.exp(-.5 * (distance / .30)**2))
                for structure, score in scores.items():
                    errors[structure].append(score * weight)
                    weights[structure].append(weight)
            result[chip] = {s: sum(errors[s]) / sum(w) for s, w in weights.items()}
        return result


def select_structure(fits: list[PrivateFit], opinions: dict[str, dict[Structure, float]], *,
                     historical_share: float = HISTORICAL_STRUCTURE_SHARE) -> PrivateFit:
    """Use private fit quality and a bounded historical preference over structures."""
    if not fits:
        raise ValueError('no privately identifiable structures')
    if not math.isfinite(historical_share) or not 0 <= historical_share <= 1:
        raise ValueError('historical structure share must be between zero and one')
    structures = {fit.structure for fit in fits}
    # Only compare a donor on the structures it could all estimate. Missing
    # historical support must not count as a vote for a different family.
    peers = [item for item in opinions.values() if structures <= item.keys()]
    if not historical_share or not peers or len(fits) == 1:
        return min(fits, key=lambda fit: (fit.selection_loss, fit.structure))

    def scale(values: dict[Structure, float]) -> dict[Structure, float]:
        best, worst = min(values.values()), max(values.values())
        # A negligible private difference can break either way. In particular,
        # scaling two nearly tied candidates to 0 and 1 suppresses all advice.
        return {key: (value - best) / max(worst - best, _MIN_LOSS_CONTRAST)
                for key, value in values.items()}

    local = scale({fit.structure: fit.selection_loss for fit in fits})
    historical = [scale({s: peer[s] for s in structures}) for peer in peers]
    return min(fits, key=lambda fit: ((1 - historical_share) * local[fit.structure]
               + historical_share * mean(scores[fit.structure] for scores in historical), fit.structure))
