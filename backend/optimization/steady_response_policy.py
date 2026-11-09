"""Regularized single-step offline neural policies; never execute devices."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .offline_policy import ConservativeSteadyPolicy, GOALS, features, reward


def _plain_numeric(value: Any) -> Any:
    """Keep numeric metadata compatible with weights-only checkpoint loading."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported record value: {type(value).__name__}")


class RegularizedSteadyPolicy(ConservativeSteadyPolicy):
    """A small neural residual over a ridge prior, fitted only to logged outcomes.

    Response mode learns log length change and final CV once per real action;
    goal-dependent reward is then computed analytically. Direct mode fits Q for
    comparison. Neither mode learns a multi-step transition/control model.
    """

    def __init__(
        self,
        *,
        mode: str = "response",
        width: int = 4,
        weight_decay: float = 0.1,
        residual_penalty: float = 1.0,
        ridge: float = 1.0,
        seed: int = 101,
    ) -> None:
        import torch

        if mode not in {"response", "direct"} or width not in {0, 4, 8}:
            raise ValueError("Unknown model structure")
        if (
            not np.isfinite([weight_decay, residual_penalty, ridge]).all()
            or min(weight_decay, residual_penalty, ridge) < 0
            or ridge == 0
        ):
            raise ValueError("Finite regularisation and positive ridge required")
        self.config = dict(
            mode=mode, width=width, weight_decay=weight_decay, residual_penalty=residual_penalty, ridge=ridge, seed=seed
        )
        self.mode = mode
        self.torch = torch
        torch.set_num_threads(2)
        torch.manual_seed(seed)
        self.columns = list(range(7)) if mode == "direct" else [0, 1, 2, 3, 5, 6]
        outputs = 1 if mode == "direct" else 2
        self.network = None
        if width:
            self.network = torch.nn.Sequential(
                torch.nn.Linear(len(self.columns), width), torch.nn.Tanh(), torch.nn.Linear(width, outputs)
            )
            # Start at the ridge prior; small-data fitting only learns a correction.
            torch.nn.init.zeros_(self.network[-1].weight)
            torch.nn.init.zeros_(self.network[-1].bias)
        self.rows: list[dict[str, Any]] = []
        self.loss: list[dict[str, float]] = []

    def fit(self, rows: list[dict[str, Any]], *, epochs: int = 150) -> None:
        if not rows or epochs < 1 or len({r["measurement_domain"] for r in rows}) != 1:
            raise ValueError("One measurement domain and nonempty training records required")
        if any(r.get("terminal") is not True or r.get("steady_window_accepted") is not True for r in rows):
            raise ValueError("Terminal accepted steady responses required")
        self.rows = rows
        self.domain = rows[0]["measurement_domain"]
        expanded = [(r, g) for r in rows for g in GOALS] if self.mode == "direct" else [(r, 0.0) for r in rows]
        x = np.array([features(r, g)[self.columns] for r, g in expanded])
        if self.mode == "direct":
            y = np.array([[reward(r, g)] for r, g in expanded])
        else:
            y = np.array([[np.log(r["after"] / r["before"]) / 0.05, r["post_cv"] / 0.05] for r, _ in expanded])
        if not np.isfinite(y).all():
            raise ValueError("Finite observed outcomes required")
        counts = Counter(r["group"] for r, _ in expanded)
        w = np.array([1 / counts[r["group"]] for r, _ in expanded])
        w /= w.sum()
        self.mean = np.sum(w[:, None] * x, axis=0)
        self.scale = np.maximum(np.sqrt(np.sum(w[:, None] * (x - self.mean) ** 2, axis=0)), 0.02)
        self.y_mean = np.sum(w[:, None] * y, axis=0)
        self.y_scale = np.maximum(np.sqrt(np.sum(w[:, None] * (y - self.y_mean) ** 2, axis=0)), 0.25)
        z = (x - self.mean) / self.scale
        target = (y - self.y_mean) / self.y_scale
        self.coefficients = np.linalg.solve(
            z.T @ (w[:, None] * z) + self.config["ridge"] * np.eye(z.shape[1]), z.T @ (w[:, None] * target)
        )
        self.loss = []
        if self.network is None:
            return
        t = self.torch
        tx = t.tensor(z, dtype=t.float32)
        ty = t.tensor(target - z @ self.coefficients, dtype=t.float32)
        tw = t.tensor(w[:, None], dtype=t.float32)
        optimizer = t.optim.AdamW(self.network.parameters(), lr=0.005, weight_decay=self.config["weight_decay"])
        self.network.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            correction = self.network(tx)
            fit_loss = (tw * (correction - ty).square()).sum() / y.shape[1]
            loss = fit_loss + self.config["residual_penalty"] * (tw * correction.square()).sum() / y.shape[1]
            if not t.isfinite(loss):
                raise ValueError("Nonfinite residual training loss")
            loss.backward()
            t.nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
            optimizer.step()
            if epoch == epochs - 1:
                self.loss.append(dict(epoch=epoch + 1, fit=float(fit_loss.detach()), total=float(loss.detach())))
        self.network.eval()

    def predictions(self, x: ArrayLike) -> np.ndarray:
        x = np.asarray(x, np.float32)
        if not self.rows or x.ndim != 2 or x.shape[1] != 7 or not np.isfinite(x).all():
            raise ValueError("Fitted model and finite seven-column queries required")
        z = (x[:, self.columns] - self.mean) / self.scale
        output = z @ self.coefficients
        if self.network is not None:
            with self.torch.inference_mode():
                output += self.network(self.torch.tensor(z, dtype=self.torch.float32)).numpy()
        return output * self.y_scale + self.y_mean

    def values(self, x: ArrayLike) -> np.ndarray:
        query = np.asarray(x, np.float32)
        output = self.predictions(query)
        if self.mode == "direct":
            return output[:, 0]
        change = output[:, 0] * 0.05
        cv = np.maximum(output[:, 1] * 0.05, 0.0)
        return -abs(change - query[:, 4]) / 0.05 - 0.2 * cv / 0.05 - 0.02 * abs(query[:, -2:]).sum(1) / 0.1

    def save(self, path: Path) -> None:
        if not self.rows:
            raise ValueError("Fit before saving")
        plain_rows = json.loads(json.dumps(self.rows, default=_plain_numeric, allow_nan=False))
        self.torch.save(
            dict(
                schema="regularized-steady-q-v1",
                config=self.config,
                state_dict=None if self.network is None else self.network.state_dict(),
                rows=plain_rows,
                mean=self.mean.tolist(),
                scale=self.scale.tolist(),
                y_mean=self.y_mean.tolist(),
                y_scale=self.y_scale.tolist(),
                coefficients=self.coefficients.tolist(),
                gamma=0.0,
                control_authorized=False,
            ),
            path,
        )

    @classmethod
    def load(cls, path: Path) -> RegularizedSteadyPolicy:
        import torch

        data = torch.load(path, map_location="cpu", weights_only=True)
        if (
            data.get("schema") != "regularized-steady-q-v1"
            or data.get("gamma") != 0.0
            or data.get("control_authorized") is not False
        ):
            raise ValueError("Unsupported offline policy contract")
        model = cls(**data["config"])
        model.rows = data["rows"]
        domains = {r["measurement_domain"] for r in model.rows}
        if len(domains) != 1:
            raise ValueError("One measurement domain required")
        model.domain = next(iter(domains))
        size = len(model.columns)
        outputs = 1 if model.mode == "direct" else 2
        for name, shape in [
            ("mean", (size,)),
            ("scale", (size,)),
            ("y_mean", (outputs,)),
            ("y_scale", (outputs,)),
            ("coefficients", (size, outputs)),
        ]:
            value = np.asarray(data[name], float)
            if value.shape != shape or not np.isfinite(value).all() or ("scale" in name and np.any(value <= 0)):
                raise ValueError("Invalid saved normalisation or coefficients")
            setattr(model, name, value)
        if model.network is not None:
            if any(not torch.isfinite(v).all() for v in data["state_dict"].values()):
                raise ValueError("Invalid saved neural weights")
            model.network.load_state_dict(data["state_dict"])
            model.network.eval()
        elif data["state_dict"] is not None:
            raise ValueError("Unexpected neural weights for ridge-only model")
        return model
