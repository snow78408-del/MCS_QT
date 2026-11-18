"""ALPaCA-style neural feature and Gaussian output-prior meta training.

This is a PyTorch implementation of conditional Bayesian predictive training,
not a port of the original TensorFlow experiment scripts. Inference is NumPy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np

from .models import canonical, digest
from .physical_features import FEATURE_SCHEMA, PhysicalContext


@dataclass(frozen=True)
class MetaTask:
    task_id: str
    chip_id: str
    features: np.ndarray
    labels: np.ndarray
    sample_ids: tuple[str, ...]
    source_kind: str = "synthetic_only"
    post_replacement_registered: bool = False
    measurement_valid: bool = True
    measurement_domain: str = "synthetic-offline-v1"

    def __post_init__(self) -> None:
        x, y = np.asarray(self.features, float), np.asarray(self.labels, float)
        if (not self.task_id or not self.chip_id or self.chip_id.strip().lower() in {"unknown", "unrecorded"}
                or x.ndim != 2 or x.shape[1] != 20 or y.shape != (len(x),) or len(x) < 4
                or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(abs(y) > 2.)
                or len(self.sample_ids) != len(x) or len(set(self.sample_ids)) != len(x)
                or any(not isinstance(v, str) or not v for v in self.sample_ids)
                or self.source_kind not in {"synthetic_only", "registered_experimental"}
                or type(self.measurement_valid) is not bool or not self.measurement_valid
                or not self.measurement_domain or type(self.post_replacement_registered) is not bool
                or self.source_kind == "registered_experimental" and not self.post_replacement_registered):
            raise ValueError("independent source-labelled, valid post-replacement/synthetic meta task required")
        object.__setattr__(self, "features", x.copy())
        object.__setattr__(self, "labels", y.copy())
        self.features.setflags(write=False)
        self.labels.setflags(write=False)


@dataclass(frozen=True)
class MetaSettings:
    hidden: int = 24
    feature_dim: int = 6
    iterations: int = 240
    batch_tasks: int = 4
    support_max: int = 8
    query_size: int = 6
    learning_rate: float = .008
    seed: int = 4242

    def __post_init__(self) -> None:
        for name, low, high in (("hidden", 4, 128), ("feature_dim", 2, 32), ("iterations", 1, 5000),
                                ("batch_tasks", 1, 32), ("support_max", 0, 32), ("query_size", 1, 32),
                                ("seed", 0, 2**31 - 1)):
            if type(getattr(self, name)) is not int or not low <= getattr(self, name) <= high:
                raise ValueError("bounded meta-training settings required")
        if not math.isfinite(self.learning_rate) or not 0 < self.learning_rate <= .1:
            raise ValueError("bounded positive learning rate required")


class GaussianBelief:
    def __init__(self, mean, covariance, noise_variance: float) -> None:
        self.mean = np.asarray(mean, float).copy()
        self.covariance = np.asarray(covariance, float).copy()
        if (self.mean.ndim != 1 or self.covariance.shape != (len(self.mean), len(self.mean))
                or not np.isfinite(self.mean).all() or not np.isfinite(self.covariance).all()
                or not np.allclose(self.covariance, self.covariance.T)
                or not math.isfinite(noise_variance) or noise_variance <= 0):
            raise ValueError("finite positive-definite Gaussian belief required")
        np.linalg.cholesky(self.covariance)
        self.noise_variance = noise_variance
        self.updates = 0
        self.information_weight = 0.

    def predict(self, features) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(features, float)
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError("finite compatible learned features required")
        return x @ self.mean, np.maximum(np.einsum("...i,ij,...j->...", x, self.covariance, x), 0.)

    def observe(self, features, label: float, *, weight: float = 1.) -> None:
        x = np.asarray(features, float)
        if (x.shape != self.mean.shape or not np.isfinite(x).all() or not math.isfinite(label)
                or not math.isfinite(weight) or not 0 < weight <= 1.):
            raise ValueError("finite observation with bounded information weight required")
        cross = self.covariance @ x
        variance = self.noise_variance / weight
        gain = cross / (variance + x @ cross)
        mean = self.mean + gain * (label - x @ self.mean)
        transition = np.eye(len(x)) - np.outer(gain, x)
        covariance = transition @ self.covariance @ transition.T + variance * np.outer(gain, gain)
        if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
            raise ValueError("nonfinite posterior update")
        self.mean, self.covariance = mean, (covariance + covariance.T) / 2
        self.updates += 1
        self.information_weight += weight

    @property
    def evidence(self) -> dict:
        return dict(mean=self.mean.tolist(), covariance=self.covariance.tolist(), noise_variance=self.noise_variance,
                    updates=self.updates, information_weight=self.information_weight, confidence_calibrated=False)


class NeuralPrior:
    def __init__(self, payload: dict) -> None:
        if payload.get("schema") != "alpaca-neural-prior-v1" or payload.get("feature_schema") != FEATURE_SCHEMA:
            raise ValueError("incompatible neural feature schema")
        if not isinstance(payload.get("measurement_domain"), str) or not payload["measurement_domain"]:
            raise ValueError("explicit neural measurement domain required")
        self.payload = json.loads(canonical(payload))
        self.w1, self.b1, self.w2, self.b2 = [np.asarray(payload[k], float) for k in ("w1", "b1", "w2", "b2")]
        self.mean = np.asarray(payload["mean"], float)
        self.covariance = np.asarray(payload["covariance"], float)
        self.noise_variance = float(payload["noise_variance"])
        if (self.w1.ndim != 2 or self.w1.shape[1] != 20 or self.b1.shape != (self.w1.shape[0],)
                or self.w2.shape != (len(self.mean), self.w1.shape[0]) or self.b2.shape != self.mean.shape
                or not all(np.isfinite(v).all() for v in (self.w1, self.b1, self.w2, self.b2))
                or type(payload.get("include_physics")) is not bool):
            raise ValueError("finite compatible neural tensors required")
        self.belief()

    @property
    def fingerprint(self) -> str:
        return digest(self.payload)

    def features(self, encoded) -> np.ndarray:
        x = np.asarray(encoded, float)
        if x.ndim not in (1, 2) or x.shape[-1] != 20 or not np.isfinite(x).all():
            raise ValueError("finite compatible physical features required")
        if not self.payload["include_physics"]:
            x = x.copy()
            x[..., 2:10] = 0.
            x[..., 12:20] = 0.
        # Each task is normalized at Q=(60,22); no learned intercept is allowed
        # to silently redefine that task's measured baseline.
        anchor = x.copy()
        anchor[..., :2] = 0.
        # Ca and Re depend linearly on flow and have scaled-log encoding.
        channel = self.payload.get("continuous_channel", 1)
        anchor[..., 7:9] -= x[..., channel - 1:channel] / 5. * x[..., 17:19]
        def network(values):
            return np.tanh(np.tanh(values @ self.w1.T + self.b1) @ self.w2.T + self.b2)
        return network(x) - network(anchor)

    def at(self, context: PhysicalContext, flow) -> np.ndarray:
        if context.measurement_domain != self.payload["measurement_domain"]:
            raise ValueError("model measurement domain does not match physical context")
        if context.continuous_channel is not None and context.continuous_channel != self.payload.get("continuous_channel", 1):
            raise ValueError("model phase-channel convention does not match context")
        return self.features(context.encode(flow, include_physics=self.payload["include_physics"]))

    def belief(self) -> GaussianBelief:
        return GaussianBelief(self.mean, self.covariance, self.noise_variance)

    def save(self, path: Path) -> None:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(canonical(self.payload) + "\n")

    @classmethod
    def load(cls, path: Path) -> NeuralPrior:
        return cls(json.loads(path.read_text(encoding="utf-8")))


def train_neural_prior(tasks: list[MetaTask], settings: MetaSettings | None = None,
                       *, include_physics: bool = True) -> tuple[NeuralPrior, dict]:
    import torch
    from torch import nn
    settings = settings or MetaSettings()
    if (len(tasks) < 3 or len({t.task_id for t in tasks}) != len(tasks)
            or len({t.chip_id for t in tasks}) < 3 or type(include_physics) is not bool
            or len({t.source_kind for t in tasks}) != 1 or len({t.measurement_domain for t in tasks}) != 1):
        raise ValueError("at least three explicitly distinct chips/tasks in one source domain required")
    all_sources = [source for task in tasks for source in task.sample_ids]
    if len(set(all_sources)) != len(all_sources):
        raise ValueError("meta tasks cannot share experimental source samples")
    rng = np.random.default_rng(settings.seed)
    dtype = torch.float64
    history = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(settings.seed)
        network = nn.Sequential(nn.Linear(20, settings.hidden, dtype=dtype), nn.Tanh(),
                                nn.Linear(settings.hidden, settings.feature_dim, dtype=dtype), nn.Tanh())
        mean = nn.Parameter(torch.zeros(settings.feature_dim, dtype=dtype))
        raw_precision = nn.Parameter(torch.eye(settings.feature_dim, dtype=dtype) * .54132485)
        raw_noise = nn.Parameter(torch.tensor(-4., dtype=dtype))
        optimizer = torch.optim.Adam([*network.parameters(), mean, raw_precision, raw_noise], lr=settings.learning_rate)
        prepared = []
        for task in tasks:
            x = task.features.copy()
            if not include_physics:
                x[:, 2:10] = x[:, 12:20] = 0.
            anchor = x.copy()
            anchor[:, :2] = 0.
            anchor[:, 7:9] -= x[:, :1] / 5. * x[:, 17:19]
            prepared.append((torch.tensor(x, dtype=dtype), torch.tensor(anchor, dtype=dtype),
                             torch.tensor(task.labels, dtype=dtype)))
        for iteration in range(settings.iterations):
            lower = torch.tril(raw_precision, diagonal=-1) + torch.diag(torch.nn.functional.softplus(raw_precision.diag()) + .001)
            precision = lower @ lower.T
            noise = (torch.nn.functional.softplus(raw_noise) + .002) ** 2
            losses = []
            for task_index in rng.integers(len(tasks), size=settings.batch_tasks):
                x, anchor, y = prepared[task_index]
                order = rng.permutation(len(x))
                maximum = min(settings.support_max, len(x) - 2)
                count = int(rng.integers(maximum + 1))
                support = order[:count]
                query = order[count:count + settings.query_size]
                phi = network(x) - network(anchor)
                a, b = phi[support], phi[query]
                posterior_precision = precision + a.T @ a / noise
                chol = torch.linalg.cholesky(posterior_precision)
                posterior_mean = torch.cholesky_solve((precision @ mean + a.T @ y[support] / noise)[:, None], chol)[:, 0]
                covariance = noise * torch.eye(len(query), dtype=dtype) + b @ torch.cholesky_solve(b.T, chol)
                predictive_chol = torch.linalg.cholesky(covariance)
                residual = y[query] - b @ posterior_mean
                nll = (residual @ torch.cholesky_solve(residual[:, None], predictive_chol)[:, 0]
                       + 2 * torch.log(predictive_chol.diag()).sum() + len(query) * math.log(2 * math.pi)) / (2 * len(query))
                losses.append(nll)
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite neural meta-training loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*network.parameters(), mean, raw_precision, raw_noise], 10.)
            optimizer.step()
            history.append(float(loss.detach()))
        with torch.no_grad():
            lower = torch.tril(raw_precision, diagonal=-1) + torch.diag(torch.nn.functional.softplus(raw_precision.diag()) + .001)
            covariance = torch.linalg.inv(lower @ lower.T)
            payload = dict(schema="alpaca-neural-prior-v1", feature_schema=FEATURE_SCHEMA,
                w1=network[0].weight.tolist(), b1=network[0].bias.tolist(), w2=network[2].weight.tolist(), b2=network[2].bias.tolist(),
                mean=mean.tolist(), covariance=covariance.tolist(), noise_variance=float((torch.nn.functional.softplus(raw_noise) + .002) ** 2),
                include_physics=include_physics, continuous_channel=1, settings=asdict(settings),
                training_tasks=[t.task_id for t in tasks], training_chips=sorted({t.chip_id for t in tasks}),
                training_sample_ids=all_sources, training_source_kind=tasks[0].source_kind,
                measurement_domain=tasks[0].measurement_domain,
                training_data_hash=digest([dict(task_id=t.task_id, chip_id=t.chip_id, features=t.features.tolist(),
                                                labels=t.labels.tolist(), sources=t.sample_ids) for t in tasks]),
                confidence_calibrated=False, control_authorized=False)
    return NeuralPrior(payload), dict(loss=history, tasks=len(tasks), chips=len({t.chip_id for t in tasks}),
                                      source_kind=tasks[0].source_kind, fixed_features=False, meta_training=True)
