"""Episodic microfluidic evaluation interface; truth is released only after end."""
from __future__ import annotations

from dataclasses import asdict
from typing import Protocol

import numpy as np

from .offline_control import DOMAIN, ORIGIN, MeasuredWindow, SimulationCase, TwoLagPlant


class OfflineController(Protocol):
    def propose(self, now: float, target_um: float) -> dict: ...
    def commit(self, stamp_s: float, flow) -> None: ...
    def observe(self, observation: MeasuredWindow) -> None: ...


class OfflineDropletEnv:
    def __init__(self, case: SimulationCase, seed: int, *, duration_s: int = 300, noise_seed: int | None = None) -> None:
        if type(duration_s) is not int or not 180 <= duration_s <= 600 or duration_s % 10:
            raise ValueError("bounded ten-second virtual episode duration required")
        self._case, self._seed, self.duration_s = case, seed, duration_s
        self._noise_seed = seed + 50000 if noise_seed is None else noise_seed
        self._world: TwoLagPlant | None = None
        self._scoring_rows: list[dict] = []
        self._ended = False
        self._baseline_um: float | None = None

    def reset(self) -> tuple[MeasuredWindow, dict]:
        self._world = TwoLagPlant(self._case, self._seed, noise_seed=self._noise_seed)
        baseline = [self._world.advance() for _ in range(6)]
        if any(b.mean_um is None for b in baseline):
            raise ValueError("baseline requires valid measured observations")
        self._baseline_um = float(np.mean([b.mean_um for b in baseline]))
        self._scoring_rows, self._ended = [], False
        return MeasuredWindow(0., 60., self._baseline_um), dict(flow_ul_min=list(ORIGIN), hardware=False)

    def step(self, action) -> tuple[MeasuredWindow, bool, dict]:
        if self._world is None or self._ended:
            raise ValueError("reset before stepping, and do not step a completed episode")
        self._world.commit(action)
        observed = self._world.advance()
        self._scoring_rows.append(dict(observation=asdict(observed), flow=self._world.command.tolist()))
        self._ended = self._world.time_s >= self.duration_s
        return observed.controller_view(), self._ended, dict(requested_volume_ul=list(observed.commanded_volume_ul))

    def score(self, targets: list[float]) -> dict:
        if not self._ended or len(targets) != len(self._scoring_rows):
            raise ValueError("truth and scoring require a completed, aligned episode")
        errors = np.asarray([row["observation"]["true_mean_um"] - target for row, target in zip(self._scoring_rows, targets)])
        volume = np.sum([row["observation"]["commanded_volume_ul"] for row in self._scoring_rows], axis=0)
        previous = np.asarray(ORIGIN)
        violations, changes = 0, 0
        for row in self._scoring_rows:
            q = np.asarray(row["flow"])
            violations += int(not DOMAIN.contains(q) or np.max(abs(q - previous)) > 6. + 1e-8)
            changes += int(np.max(abs(q - previous)) > 1e-8)
            previous = q
        return dict(mae_um=float(np.mean(abs(errors))), rmse_um=float(np.sqrt(np.mean(errors ** 2))),
                    band_fraction=float(np.mean(abs(errors) <= 1.)), maximum_error_um=float(max(abs(errors))),
                    control_volume_ul=volume.tolist(), baseline_volume_ul=list(ORIGIN),
                    transactions=changes, constraint_violations=violations,
                    missing_windows=sum(r["observation"]["mean_um"] is None for r in self._scoring_rows))

    def scoring_trace(self) -> list[dict]:
        if not self._ended:
            raise ValueError("latent scoring trace cannot be released during control")
        import copy
        return copy.deepcopy(self._scoring_rows)


def run_episode(env: OfflineDropletEnv, controller: OfflineController, *, target_pair=(76.5, 74.5)) -> dict:
    # Caller resets and constructs controller using only reset's measured baseline.
    if env._world is None or env._world.time_s != 60.:
        raise ValueError("episode controller must start after a fresh measured baseline")
    if len(target_pair) != 2 or not np.isfinite(target_pair).all() or min(target_pair) <= 0:
        raise ValueError("two positive declared targets required")
    traces, targets = [], []
    now, ended = 60., False
    while not ended:
        target = target_pair[0] if now < 180. else target_pair[1]
        decision = controller.propose(now, target)
        controller.commit(now, decision["flow"])
        measured, ended, info = env.step(decision["flow"])
        controller.observe(measured)
        traces.append(dict(measured=asdict(measured), decision=decision, info=info,
                           target_um=target, decision_at_s=now))
        targets.append(target)
        now = measured.end_s
    metrics = env.score(targets)
    metrics["solve_p95_ms"] = float(np.quantile([r["decision"]["solve_ms"] for r in traces], .95))
    metrics["solver_failures"] = sum(not r["decision"].get("solver_success", True) for r in traces)
    return dict(metrics=metrics, trace=traces, scoring_trace=env.scoring_trace(),
                control_authorized=False, source_kind="synthetic_only")
