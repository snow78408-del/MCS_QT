"""Terminal conservative offline Q learning on logged steady-state actions.

No device IO. This is a one-step goal-conditioned policy, not a learned
long-horizon controller. Scores never authorise physical pump commands.
"""

from __future__ import annotations

from pathlib import Path
import math
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from ..pump_hardware.invariants import q1_is_strictly_above_q2


GOALS = (-0.10, -0.05, 0.0, 0.05, 0.10)


def features(row: dict[str, Any], goal: float, action: ArrayLike | None = None) -> np.ndarray:
    q = np.asarray(row["q0"], float)
    a = np.log(np.asarray(row["q1"], float) / q) if action is None else np.asarray(action, float)
    x = np.r_[np.log(q / [60.0, 20.0]), row["pre_cv"], row["pre_trend"], goal, a]
    if q.shape != (2,) or a.shape != (2,) or x.shape != (7,) or not np.isfinite(x).all():
        raise ValueError("Invalid logged state, goal or action")
    return x.astype(np.float32)


def reward(row: dict[str, Any], goal: float) -> float:
    outcome = math.log(row["after"] / row["before"])
    movement = float(np.abs(np.log(np.asarray(row["q1"]) / row["q0"])).sum())
    return -abs(outcome - goal) / 0.05 - 0.2 * row["post_cv"] / 0.05 - 0.02 * movement / 0.1


class ConservativeSteadyPolicy:
    """Small critic; sampled conservative regulariser over logged actions.

    All transitions are terminal: Q target is observed reward, gamma=0. Goal
    relabelling does not create additional independent environment episodes.
    """

    def __init__(self, seed: int = 101) -> None:
        import torch

        self.torch = torch
        torch.set_num_threads(2)
        torch.manual_seed(seed)
        self.network = torch.nn.Sequential(
            torch.nn.Linear(7, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
        )
        self.mean = np.zeros(7, np.float32)
        self.scale = np.ones(7, np.float32)
        self.rows = []
        self.loss = []

    def fit(self, rows: list[dict[str, Any]], *, epochs: int = 800, alpha: float = 0.2) -> None:
        if not rows or epochs < 1 or not math.isfinite(alpha) or alpha < 0:
            raise ValueError("Training records and nonnegative regularisation required")
        domains = {r["measurement_domain"] for r in rows}
        if len(domains) != 1:
            raise ValueError("Measurement domains must not be silently pooled")
        self.rows = rows
        self.domain = next(iter(domains))
        t = self.torch
        x = np.vstack([features(r, g) for r in rows for g in GOALS])
        y = np.array([reward(r, g) for r in rows for g in GOALS], np.float32)
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 0.02)
        # Equal total weight per acquisition group, not per frame or goal copy.
        from collections import Counter

        counts = Counter(r["group"] for r in rows)
        w = np.array([1 / counts[r["group"]] for r in rows for _ in GOALS], np.float32)
        w /= w.sum()
        actions = np.unique(np.array([np.log(np.asarray(r["q1"]) / r["q0"]) for r in rows]), axis=0)
        candidates = np.repeat(x[:, None, :], len(actions), axis=1)
        candidates[:, :, -2:] = actions
        tx = t.from_numpy((x - self.mean) / self.scale)
        ty = t.from_numpy(y)
        tw = t.from_numpy(w)
        alternatives = t.from_numpy(((candidates - self.mean) / self.scale).reshape(-1, 7).astype(np.float32))
        opt = t.optim.Adam(self.network.parameters(), lr=0.003, weight_decay=0.001)
        for epoch in range(epochs):
            opt.zero_grad()
            q = self.network(tx).ravel()
            qa = self.network(alternatives).reshape(len(x), len(actions))
            td = ((q - ty).square() * tw).sum()
            conservative = ((t.logsumexp(qa, dim=1) - math.log(len(actions)) - q) * tw).sum()
            loss = td + alpha * conservative
            if not t.isfinite(loss):
                raise ValueError("Nonfinite offline learning loss")
            loss.backward()
            opt.step()
            if epoch % 100 == 0 or epoch == epochs - 1:
                self.loss.append(
                    dict(
                        epoch=epoch + 1,
                        total=float(loss.detach()),
                        td=float(td.detach()),
                        conservative=float(conservative.detach()),
                    )
                )
        self.network.eval()

    def values(self, x: ArrayLike) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if x.ndim != 2 or x.shape[1] != 7 or not np.isfinite(x).all():
            raise ValueError("Invalid critic features")
        with self.torch.inference_mode():
            return self.network(self.torch.from_numpy((x - self.mean) / self.scale)).numpy().ravel()

    def recommend(self, row: dict[str, Any], goal: float) -> dict[str, Any]:
        if not self.rows:
            raise ValueError("Policy has not been fitted")
        if row.get("steady_window_accepted") is not True:
            return dict(
                action="hold",
                supported=False,
                reason="steady window not accepted",
                execute=False,
                control_authorized=False,
            )
        if row["measurement_domain"] != self.domain:
            return dict(
                action="hold",
                supported=False,
                reason="unknown measurement domain",
                execute=False,
                control_authorized=False,
            )
        q = np.asarray(row["q0"], float)
        supported = [r for r in self.rows if np.max(abs(np.log(np.asarray(r["q0"]) / q))) <= 0.12]
        candidates = []
        for r in supported:
            action = np.log(np.asarray(r["q1"]) / r["q0"])
            after = q * np.exp(action)
            if 20 <= after[0] <= 200 and 5 <= after[1] <= 25 and q1_is_strictly_above_q2(after[0], after[1]) and after.sum() <= 225:
                candidates.append((action, after))
        if not candidates:
            return dict(
                action="hold",
                supported=False,
                reason="no nearby logged action support",
                execute=False,
                control_authorized=False,
            )
        x = np.array([features(row, goal, a) for a, _ in candidates])
        scores = self.values(x)
        i = int(np.argmax(scores))
        action, after = candidates[i]
        return dict(
            action="logged_flow_delta",
            supported=True,
            q1=float(after[0]),
            q2=float(after[1]),
            delta_log_flow=action.tolist(),
            q_value=float(scores[i]),
            execute=False,
            control_authorized=False,
            needs_actuator_step_plan=True,
            physical_outcome_verified=False,
        )

    def save(self, path: Path) -> None:
        self.torch.save(
            dict(
                schema="terminal-conservative-steady-q-v1",
                state_dict=self.network.state_dict(),
                mean=self.mean.tolist(),
                scale=self.scale.tolist(),
                rows=self.rows,
                measurement_domain=self.domain,
                gamma=0.0,
                control_authorized=False,
            ),
            path,
        )

    @classmethod
    def load(cls, path: Path) -> ConservativeSteadyPolicy:
        m = cls()
        d = m.torch.load(path, map_location="cpu", weights_only=True)
        if (
            d.get("schema") != "terminal-conservative-steady-q-v1"
            or d.get("control_authorized") is not False
            or d.get("gamma") != 0.0
        ):
            raise ValueError("Unsupported offline policy contract")
        m.mean = np.asarray(d["mean"], np.float32)
        m.scale = np.asarray(d["scale"], np.float32)
        if (
            m.mean.shape != (7,)
            or m.scale.shape != (7,)
            or not np.isfinite(m.mean).all()
            or not np.isfinite(m.scale).all()
            or np.any(m.scale <= 0)
            or any(not m.torch.isfinite(v).all() for v in d["state_dict"].values())
        ):
            raise ValueError("Invalid policy weights or normalisation")
        m.network.load_state_dict(d["state_dict"])
        m.network.eval()
        m.rows = d["rows"]
        m.domain = d["measurement_domain"]
        return m


class EpisodicSteadyPolicy:
    """Data-efficient terminal episodic Q memory, with exact goal relabelling."""

    def fit(self, rows: list[dict[str, Any]]) -> None:
        if not rows or len({r["measurement_domain"] for r in rows}) != 1:
            raise ValueError("One measurement domain and nonempty episodes required")
        self.rows = rows
        self.domain = rows[0]["measurement_domain"]
        self.columns = [0, 1, 2, 3, 5, 6]
        self.x = np.array([features(r, 0.0)[self.columns] for r in rows])
        self.scale = np.maximum(self.x.std(0), 0.02)

    def values(self, x: ArrayLike) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if x.ndim != 2 or x.shape[1] != 7 or not np.isfinite(x).all():
            raise ValueError("Invalid Q query")
        # One neighbour per logged response, not three goal copies of one action.
        distance = (((x[:, None, self.columns] - self.x[None, :, :]) / self.scale) ** 2).sum(2)
        nearest = np.argsort(distance, axis=1)[:, : min(3, len(self.rows))]
        return np.array([np.mean([reward(self.rows[j], float(query[4])) for j in js]) for query, js in zip(x, nearest)])

    def recommend(self, row: dict[str, Any], goal: float) -> dict[str, Any]:
        # The common action support filter only needs rows/domain/values.
        return ConservativeSteadyPolicy.recommend(self, row, goal)

    def save(self, path: Path) -> None:
        import json

        path.write_text(
            json.dumps(
                dict(schema="episodic-steady-q-v1", rows=self.rows, gamma=0.0, neighbours=3, control_authorized=False),
                allow_nan=False,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> EpisodicSteadyPolicy:
        import json

        d = json.loads(path.read_text(encoding="utf-8"))
        if (
            d.get("schema") != "episodic-steady-q-v1"
            or d.get("control_authorized") is not False
            or d.get("gamma") != 0.0
            or d.get("neighbours") != 3
        ):
            raise ValueError("Unsupported episodic policy contract")
        m = cls()
        m.fit(d["rows"])
        return m
