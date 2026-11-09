"""Cross-group neural retrieval on actual steady response records, offline only."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from numpy.typing import ArrayLike

from .offline_policy import ConservativeSteadyPolicy, GOALS, features, reward
from .steady_response_policy import _plain_numeric


class RetrievalSteadyPolicy(ConservativeSteadyPolicy):
    """Empirical reward distribution with bounded learned metric/correction.

    Each training query excludes its whole acquisition group from retrieval.
    The memory always contains observed responses, never synthetic outcomes.
    Goal copies are weighted as one response, not independent experiments.
    """

    columns = [0, 1, 2, 3, 5, 6]

    def __init__(
        self,
        *,
        neighbors: int = 3,
        bandwidth: float | None = None,
        balance_groups: bool = False,
        learn_metric: bool = False,
        width: int = 0,
        correction_limit: float = 0.25,
        residual_penalty: float = 1.0,
        metric_penalty: float = 1.0,
        seed: int = 101,
    ) -> None:
        import torch

        if not isinstance(neighbors, int) or neighbors < 1 or width not in {0, 4, 8}:
            raise ValueError("Positive neighbor count and supported width required")
        if bandwidth is not None and (not np.isfinite(bandwidth) or bandwidth <= 0):
            raise ValueError("Positive finite bandwidth required")
        if learn_metric and bandwidth is None:
            raise ValueError("Metric gradients require a smooth retrieval kernel")
        if (
            not np.isfinite([correction_limit, residual_penalty, metric_penalty]).all()
            or min(correction_limit, residual_penalty, metric_penalty) < 0
            or correction_limit == 0
        ):
            raise ValueError("Finite regularisation and positive correction bound required")
        self.config = dict(
            neighbors=neighbors,
            bandwidth=bandwidth,
            balance_groups=balance_groups,
            learn_metric=learn_metric,
            width=width,
            correction_limit=correction_limit,
            residual_penalty=residual_penalty,
            metric_penalty=metric_penalty,
            seed=seed,
        )
        self.torch = torch
        torch.set_num_threads(2)
        torch.manual_seed(seed)
        self.metric_logits = torch.nn.Parameter(torch.zeros(6), requires_grad=learn_metric)
        self.network = None
        if width:
            self.network = torch.nn.Sequential(torch.nn.Linear(7, width), torch.nn.Tanh(), torch.nn.Linear(width, 1))
            torch.nn.init.zeros_(self.network[-1].weight)
            torch.nn.init.zeros_(self.network[-1].bias)
        self.rows: list[dict[str, Any]] = []
        self.checkpoints: dict[int, dict[str, Any]] = {}
        self.loss: list[dict[str, float]] = []
        self.training_epoch = 0

    def _prepare(self, rows: list[dict[str, Any]]) -> None:
        if not rows or len({r["measurement_domain"] for r in rows}) != 1:
            raise ValueError("One measurement domain and nonempty records required")
        if any(r.get("terminal") is not True or r.get("steady_window_accepted") is not True for r in rows):
            raise ValueError("Terminal accepted steady records required")
        if len({r["uid"] for r in rows}) != len(rows):
            raise ValueError("Unique response IDs required")
        x = np.array([features(r, 0.0)[self.columns] for r in rows])
        outcomes = np.array([np.log(r["after"] / r["before"]) for r in rows])
        cv = np.array([r["post_cv"] for r in rows])
        if not np.isfinite(outcomes).all() or not np.isfinite(cv).all() or np.any(cv < 0):
            raise ValueError("Finite observed responses and nonnegative CV required")
        self.rows = rows
        self.domain = rows[0]["measurement_domain"]
        counts = Counter(r["group"] for r in rows)
        w = np.array([1 / counts[r["group"]] for r in rows])
        w /= w.sum()
        # Match the historical metric's train-only, equal-record scaling; group
        # balance is an explicit ablation for neighbor weighting and fitting.
        self.mean = x.mean(0)
        self.scale = np.maximum(x.std(0), 0.02)
        t = self.torch
        self.memory_x = t.tensor((x - self.mean) / self.scale, dtype=t.float32)
        self.memory_outcome = t.tensor(outcomes, dtype=t.float32)
        self.memory_cv = t.tensor(cv, dtype=t.float32)
        self.memory_prior = t.tensor(w if self.config["balance_groups"] else np.ones(len(rows)), dtype=t.float32)
        self.response_weights = w

    def _queries(self, x: ArrayLike) -> Any:
        query = np.asarray(x, np.float32)
        if not self.rows or query.ndim != 2 or query.shape[1] != 7 or not np.isfinite(query).all():
            raise ValueError("Fitted memory and finite seven-column queries required")
        return self.torch.tensor(query, dtype=self.torch.float32)

    def _scores(self, query: Any, exclusions: Any = None) -> tuple[Any, Any]:
        t = self.torch
        z = (query[:, self.columns] - t.tensor(self.mean, dtype=t.float32)) / t.tensor(self.scale, dtype=t.float32)
        metric = t.exp(np.log(2.0) * t.tanh(self.metric_logits))
        distance = ((z[:, None, :] - self.memory_x[None, :, :]).square() * metric).sum(2)
        if exclusions is not None:
            distance = distance.masked_fill(exclusions, float("inf"))
        nearest = t.topk(distance, min(self.config["neighbors"], len(self.rows)), dim=1, largest=False).indices
        chosen = distance.gather(1, nearest)
        allowed = t.isfinite(chosen)
        if not allowed.any(dim=1).all():
            raise ValueError("No independent acquisition group available for retrieval")
        logits = t.log(self.memory_prior[nearest])
        if self.config["bandwidth"] is not None:
            logits = logits - chosen / (2 * self.config["bandwidth"] ** 2)
        weights = t.softmax(logits.masked_fill(~allowed, float("-inf")), dim=1)
        # Goal error is averaged over observed outcomes, retaining their spread.
        # The queried action's movement cost is known exactly, not inferred from
        # neighboring actions that can have different movement magnitudes.
        returns = -abs(self.memory_outcome[nearest] - query[:, 4, None]) / 0.05 - 0.2 * self.memory_cv[nearest] / 0.05
        score = (weights * returns).sum(1) - 0.02 * abs(query[:, -2:]).sum(1) / 0.1
        correction = t.zeros_like(score)
        if self.network is not None:
            inputs = t.cat((z, query[:, 4, None] / 0.05), dim=1)
            correction = self.config["correction_limit"] * t.tanh(self.network(inputs).ravel())
        return score + correction, correction

    def fit(self, rows: list[dict[str, Any]], *, epochs: int = 150, checkpoint_epochs: Sequence[int] = ()) -> None:
        if epochs < 1 or any(e < 1 or e > epochs for e in checkpoint_epochs):
            raise ValueError("Valid training/checkpoint epochs required")
        self._prepare(rows)
        self.loss = []
        self.checkpoints = {}
        self.training_epoch = 0
        parameters = [self.metric_logits] if self.config["learn_metric"] else []
        if self.network is not None:
            parameters += list(self.network.parameters())
        if not parameters:
            return
        if len({r["group"] for r in rows}) < 2:
            raise ValueError("Cross-group fitting requires at least two acquisition groups")
        t = self.torch
        query = self._queries([features(r, g) for r in rows for g in GOALS])
        truth = t.tensor([reward(r, g) for r in rows for g in GOALS], dtype=t.float32)
        weights = t.tensor(np.repeat(self.response_weights / len(GOALS), len(GOALS)), dtype=t.float32)
        groups = [r["group"] for r in rows]
        exclusions = t.tensor([[group == other for other in groups] for group in groups for _ in GOALS])
        optimizer = t.optim.AdamW(parameters, lr=0.005, weight_decay=0.1)
        checkpoints = set(checkpoint_epochs) | {epochs}
        for epoch in range(1, epochs + 1):
            optimizer.zero_grad()
            prediction, correction = self._scores(query, exclusions)
            fit_loss = (weights * t.nn.functional.huber_loss(prediction, truth, reduction="none", delta=0.25)).sum()
            loss = fit_loss + self.config["residual_penalty"] * (weights * correction.square()).sum()
            if self.config["learn_metric"]:
                loss = loss + self.config["metric_penalty"] * self.metric_logits.square().mean()
            if not t.isfinite(loss):
                raise ValueError("Nonfinite retrieval training loss")
            loss.backward()
            t.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            self.training_epoch = epoch
            if epoch in checkpoints:
                self.loss.append(dict(epoch=epoch, fit=float(fit_loss.detach()), total=float(loss.detach())))
                self.checkpoints[epoch] = self._state()

    def _state(self) -> dict[str, Any]:
        return dict(
            metric=self.metric_logits.detach().clone(),
            network=None
            if self.network is None
            else {k: v.detach().clone() for k, v in self.network.state_dict().items()},
        )

    def _restore(self, state: dict[str, Any]) -> None:
        t = self.torch
        if state["metric"].shape != (6,) or not t.isfinite(state["metric"]).all():
            raise ValueError("Invalid retrieval metric")
        with t.no_grad():
            self.metric_logits.copy_(state["metric"])
        if self.network is not None:
            if state["network"] is None or any(not t.isfinite(v).all() for v in state["network"].values()):
                raise ValueError("Invalid residual weights")
            self.network.load_state_dict(state["network"])
        elif state["network"] is not None:
            raise ValueError("Unexpected residual weights")

    def select_checkpoint(self, epoch: int) -> None:
        self._restore(self.checkpoints[epoch])
        self.training_epoch = epoch

    def values(self, x: ArrayLike) -> np.ndarray:
        with self.torch.inference_mode():
            values, _ = self._scores(self._queries(x))
        return values.numpy()

    def save(self, path: Path) -> None:
        if not self.rows:
            raise ValueError("Fit before saving")
        self.torch.save(
            dict(
                schema="retrieval-steady-q-v1",
                config=self.config,
                state=self._state(),
                rows=json.loads(json.dumps(self.rows, default=_plain_numeric, allow_nan=False)),
                training_epoch=self.training_epoch,
                gamma=0.0,
                control_authorized=False,
            ),
            path,
        )

    @classmethod
    def load(cls, path: Path) -> RetrievalSteadyPolicy:
        import torch

        data = torch.load(path, map_location="cpu", weights_only=True)
        if (
            data.get("schema") != "retrieval-steady-q-v1"
            or data.get("gamma") != 0.0
            or data.get("control_authorized") is not False
        ):
            raise ValueError("Unsupported offline retrieval contract")
        model = cls(**data["config"])
        model._prepare(data["rows"])
        model._restore(data["state"])
        epoch = data["training_epoch"]
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Invalid saved training epoch")
        model.training_epoch = epoch
        return model


class RetrievalPolicyEnsemble:
    """Mean Q scores of compatible models; disagreement is not a confidence bound."""

    def __init__(self, models: Sequence[RetrievalSteadyPolicy]) -> None:
        if not models or not models[0].rows:
            raise ValueError("Nonempty fitted ensemble required")
        first = models[0]
        config = {k: v for k, v in first.config.items() if k != "seed"}
        if len({m.config["seed"] for m in models}) != len(models) or any(
            m.rows != first.rows
            or m.training_epoch != first.training_epoch
            or {k: v for k, v in m.config.items() if k != "seed"} != config
            for m in models
        ):
            raise ValueError("Same training records/configuration/epoch and distinct seeds required")
        self.models = list(models)
        self.rows = first.rows
        self.domain = first.domain

    def values(self, x: ArrayLike) -> np.ndarray:
        return np.mean([m.values(x) for m in self.models], axis=0)

    def recommend(self, row: dict[str, Any], goal: float) -> dict[str, Any]:
        result = ConservativeSteadyPolicy.recommend(self, row, goal)
        if result["supported"]:
            query = np.array([features(row, goal, result["delta_log_flow"])])
            result["ensemble_disagreement"] = float(np.std([m.values(query)[0] for m in self.models]))
            result["disagreement_is_confidence_bound"] = False
        return result

    def save(self, directory: Path) -> None:
        if directory.exists():
            raise ValueError("Refusing ensemble overwrite")
        directory.mkdir(parents=True)
        names = []
        for model in self.models:
            name = f"seed_{model.config['seed']}.pt"
            model.save(directory / name)
            names.append(name)
        (directory / "ensemble.json").write_text(
            json.dumps(
                dict(schema="retrieval-steady-ensemble-v1", files=names, aggregation="mean_Q", control_authorized=False)
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, directory: Path) -> RetrievalPolicyEnsemble:
        data = json.loads((directory / "ensemble.json").read_text(encoding="utf-8"))
        if (
            data.get("schema") != "retrieval-steady-ensemble-v1"
            or data.get("aggregation") != "mean_Q"
            or data.get("control_authorized") is not False
            or not isinstance(data.get("files"), list)
            or any(not isinstance(n, str) or Path(n).name != n for n in data["files"])
        ):
            raise ValueError("Unsupported ensemble contract")
        return cls([RetrievalSteadyPolicy.load(directory / name) for name in data["files"]])
