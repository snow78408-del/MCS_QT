"""Real recorded-input kernel models and neural Bayesian priors, offline only."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from .models import digest
from .neural_prior import GaussianBelief


@dataclass(frozen=True)
class RecordedSequence:
    sequence_id: str
    chip_group: str
    source_session: str
    measurement_domain: str
    quality_scope: str
    end_times_s: tuple[float, ...]
    lengths_px: tuple[float | None, ...]
    initial_flow: tuple[float, float]
    inputs: tuple[dict, ...]
    baseline_px: float
    baseline_end_s: float
    source_sha256: dict[str, str]
    operator_excluded: bool = False
    pump_status: str = "verified_post_replacement"
    baseline_features: tuple[float, ...] = (0.,) * 8
    window_duration_s: float = 10.

    def __post_init__(self) -> None:
        times = np.asarray(self.end_times_s, float)
        if (not all((self.sequence_id, self.chip_group, self.source_session, self.measurement_domain))
                or self.quality_scope not in {"registered_candidate", "optical_consensus_candidate", "reviewed_optical_candidate"}
                or self.pump_status != "verified_post_replacement" or self.operator_excluded is not False
                or not len(times) or len(times) != len(self.lengths_px) or not np.isfinite(times).all()
                or times[0] <= 0 or np.any(np.diff(times) <= 0)
                or not all(v is None or math.isfinite(v) and v > 0 for v in self.lengths_px)
                or not math.isfinite(self.baseline_px) or self.baseline_px <= 0
                or not math.isfinite(self.baseline_end_s) or self.baseline_end_s < 0
                or not math.isfinite(self.window_duration_s) or not 0 < self.window_duration_s <= 10.
                or len(self.initial_flow) != 2 or not all(math.isfinite(q) and q > 0 for q in self.initial_flow)
                or len(self.baseline_features) != 8 or not np.isfinite(self.baseline_features).all()
                or not self.source_sha256 or any(len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in self.source_sha256.values())):
            raise ValueError("source-labelled, admitted offline sequence with finite clock and baseline required")
        previous = -math.inf
        for item in self.inputs:
            if (not math.isfinite(item["at_s"]) or item["at_s"] < previous or len(item["flow"]) != 2
                    or not all(math.isfinite(q) and q > 0 for q in item["flow"])):
                raise ValueError("ordered recorded device input history required")
            previous = item["at_s"]

    @property
    def version(self) -> str:
        payload = asdict(self)
        if self.window_duration_s == 10.:
            payload.pop("window_duration_s")
        return digest(payload)


def history_features(sequence: RecordedSequence, end_s: float, *, known_through_s: float | None = None) -> np.ndarray:
    if not math.isfinite(end_s) or end_s < 10 or known_through_s is not None and not math.isfinite(known_through_s):
        raise ValueError("finite completed ten-second prediction window required")
    nodes, weights = np.polynomial.legendre.leggauss(3)
    stamps = end_s - 5. + 5. * nodes
    result = np.zeros(8)
    previous = np.asarray(sequence.initial_flow, float)
    for event in sequence.inputs:
        if known_through_s is not None and event["at_s"] > known_through_s:
            break
        after = np.asarray(event["flow"], float)
        delta = np.log(after / previous)
        age = stamps - event["at_s"]
        for index, tau in enumerate((10., 30., 90.)):
            response = float((-np.expm1(-np.maximum(age, 0.) / tau)) @ weights / 2.)
            result[index * 2:index * 2 + 2] += response * delta
        for index, tau in enumerate((20., 60.)):
            result[6 + index] += float((np.where(age >= 0, np.exp(-np.maximum(age, 0.) / tau), 0.)) @ weights / 2.)
        previous = after
    return result - sequence.baseline_features


def sequence_arrays(sequence: RecordedSequence) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    positions = np.asarray([i for i, (t, value) in enumerate(zip(sequence.end_times_s, sequence.lengths_px))
                            if t > sequence.baseline_end_s and value is not None], int)
    features = np.asarray([history_features(sequence, sequence.end_times_s[i]) for i in positions])
    labels = np.asarray([math.log(sequence.lengths_px[i] / sequence.baseline_px) for i in positions])
    return features.reshape(-1, 8), labels, positions


def fit_kernel_prior(sequences: list[RecordedSequence], *, restart: bool = True) -> dict:
    if not sequences or len({s.sequence_id for s in sequences}) != len(sequences):
        raise ValueError("unique admitted training sequences required")
    if len({(s.measurement_domain, s.quality_scope) for s in sequences}) != 1:
        raise ValueError("fit each measurement definition and quality tier separately")
    if len({s.source_session for s in sequences}) != len(sequences):
        raise ValueError("multiple views of the same capture cannot add independent training weight")
    size = 8 if restart else 6
    precision, natural = np.eye(size) * .01, np.zeros(size)
    contributors = []
    for sequence in sequences:
        x, y, _ = sequence_arrays(sequence)
        if not len(y):
            continue
        x = x[:, :size]
        weight = 1. / len(y)
        precision += x.T @ x * weight / .02**2
        natural += x.T @ y * weight / .02**2
        contributors.append(sequence.sequence_id)
    if not contributors:
        raise ValueError("no usable training observations after baseline")
    covariance = np.linalg.inv(precision)
    mean = covariance @ natural
    return dict(schema="recorded-kernel-prior-v1", features=size, restart=restart, mean=mean.tolist(),
        covariance=covariance.tolist(), noise_variance=.02**2, training_sequences=contributors,
        training_chips=sorted({s.chip_group for s in sequences}), measurement_domain=sequences[0].measurement_domain,
        quality_scope=sequences[0].quality_scope, curve_information_budget=1., input_unit="device_setting_ul_min",
        physical_parameters_identified=False, physical_size_validated=False, control_authorized=False)


class KernelPrior:
    def __init__(self, payload: dict):
        self.payload = payload
        self.size = payload["features"]

    def features(self, values):
        return np.asarray(values)[..., :self.size]

    def belief(self) -> GaussianBelief:
        return GaussianBelief(self.payload["mean"], self.payload["covariance"], self.payload["noise_variance"])


class NeuralTrajectoryPrior:
    def __init__(self, payload: dict):
        if payload.get("schema") != "recorded-neural-prior-v1":
            raise ValueError("compatible recorded neural prior required")
        self.payload = payload
        self.w1, self.b1, self.w2, self.b2 = [np.asarray(payload[k], float) for k in ("w1", "b1", "w2", "b2")]
        if self.w1.shape[1] != 8 or self.w2.shape[1] != len(self.b1) or not all(np.isfinite(a).all() for a in (self.w1, self.b1, self.w2, self.b2)):
            raise ValueError("finite compatible trajectory features required")
        self.belief()

    def features(self, values):
        x = np.asarray(values, float)
        if x.ndim not in (1, 2) or x.shape[-1] != 8 or not np.isfinite(x).all():
            raise ValueError("finite recorded input-history features required")
        def network(v):
            return np.tanh(np.tanh(v @ self.w1.T + self.b1) @ self.w2.T + self.b2)
        return network(x) - network(np.zeros_like(x))

    def belief(self) -> GaussianBelief:
        return GaussianBelief(self.payload["mean"], self.payload["covariance"], self.payload["noise_variance"])


def fit_neural_trajectory_prior(sequences: list[RecordedSequence], *, iterations: int = 120, seed: int = 421) -> dict:
    import torch
    from torch import nn
    if type(iterations) is not int or not 1 <= iterations <= 2000:
        raise ValueError("bounded neural meta training iterations required")
    if len({(s.measurement_domain, s.quality_scope) for s in sequences}) != 1:
        raise ValueError("separate optical definition and quality tiers")
    by_chip = {}
    for sequence in sequences:
        x, y, _ = sequence_arrays(sequence)
        if len(y) >= 4:
            by_chip.setdefault(sequence.chip_group, []).append((sequence.sequence_id, sequence.source_session, x, y))
    by_chip = {k: v for k, v in by_chip.items() if len({row[1] for row in v}) >= 2}
    if len(by_chip) < 3:
        raise ValueError("neural meta prior requires three training chip groups with independent support/query sequences")
    rng, loss_history = np.random.default_rng(seed), []
    dtype = torch.float64
    groups = list(by_chip.values())
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        network = nn.Sequential(nn.Linear(8, 16, dtype=dtype), nn.Tanh(), nn.Linear(16, 6, dtype=dtype), nn.Tanh())
        mean = nn.Parameter(torch.zeros(6, dtype=dtype))
        raw = nn.Parameter(torch.eye(6, dtype=dtype) * .54)
        optimizer = torch.optim.Adam([*network.parameters(), mean, raw], lr=.008)
        for _ in range(iterations):
            lower = torch.tril(raw, diagonal=-1) + torch.diag(torch.nn.functional.softplus(raw.diag()) + .01)
            precision = lower @ lower.T
            losses = []
            for _ in range(3):
                group = groups[int(rng.integers(len(groups)))]
                first = int(rng.integers(len(group)))
                other = [i for i, row in enumerate(group) if row[1] != group[first][1]]
                second = int(rng.choice(other))
                _, _, a, ya = group[first]
                _, _, b, yb = group[second]
                sa = np.linspace(0, len(a) - 1, min(6, len(a)), dtype=int)
                sb = np.linspace(0, len(b) - 1, min(6, len(b)), dtype=int)
                a, b = torch.tensor(a[sa], dtype=dtype), torch.tensor(b[sb], dtype=dtype)
                ya, yb = torch.tensor(ya[sa], dtype=dtype), torch.tensor(yb[sb], dtype=dtype)
                def phi(v):
                    return network(v) - network(torch.zeros_like(v))
                a, b = phi(a), phi(b)
                if rng.uniform() < .25:
                    a, ya = a[:0], ya[:0]
                noise_a, noise_b = .02**2 * max(1, len(a)), .02**2 * len(b)
                chol = torch.linalg.cholesky(precision + a.T @ a / noise_a)
                posterior_mean = torch.cholesky_solve((precision @ mean + a.T @ ya / noise_a)[:, None], chol)[:, 0]
                predictive = noise_b * torch.eye(len(b), dtype=dtype) + b @ torch.cholesky_solve(b.T, chol)
                predictive_chol = torch.linalg.cholesky(predictive)
                error = yb - b @ posterior_mean
                loss = (error @ torch.cholesky_solve(error[:, None], predictive_chol)[:, 0]
                        + 2 * torch.log(predictive_chol.diag()).sum()) / (2 * len(b))
                losses.append(loss)
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss):
                raise ValueError("nonfinite neural trajectory training")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_([*network.parameters(), mean, raw], 10.)
            optimizer.step()
            loss_history.append(float(loss.detach()))
        with torch.no_grad():
            lower = torch.tril(raw, diagonal=-1) + torch.diag(torch.nn.functional.softplus(raw.diag()) + .01)
            payload = dict(schema="recorded-neural-prior-v1", w1=network[0].weight.tolist(), b1=network[0].bias.tolist(),
                w2=network[2].weight.tolist(), b2=network[2].bias.tolist(), mean=mean.tolist(),
                covariance=torch.linalg.inv(lower @ lower.T).tolist(), noise_variance=.02**2,
                training_sequences=[s.sequence_id for s in sequences], training_chips=sorted(by_chip),
                measurement_domain=sequences[0].measurement_domain, quality_scope=sequences[0].quality_scope,
                iterations=iterations, seed=seed, loss=loss_history, curve_information_budget=1.,
                physical_parameters_identified=False, physical_size_validated=False, control_authorized=False)
    return payload


def replay_sequence(sequence: RecordedSequence, model: KernelPrior | NeuralTrajectoryPrior, *, method: str) -> list[dict]:
    if method not in {"persistence", "shared", "residual_ema", "bayesian_private"}:
        raise ValueError("declared causal prediction method required")
    if model.payload["measurement_domain"] != sequence.measurement_domain or model.payload["quality_scope"] != sequence.quality_scope:
        raise ValueError("private prediction domain and quality tier mismatch")
    if sequence.chip_group in model.payload["training_chips"] or sequence.sequence_id in model.payload["training_sequences"]:
        raise ValueError("whole held-out chip leaked into the shared prior")
    belief = model.belief()
    last, residual, rows = 0., 0., []
    for index, now in enumerate(sequence.end_times_s):
        if now <= sequence.baseline_end_s:
            continue
        # Observe only the slot ending now, then forecast future completed slots.
        observed = sequence.lengths_px[index]
        if observed is not None:
            value = math.log(observed / sequence.baseline_px)
            x = model.features(history_features(sequence, now))
            nominal = float(x @ np.asarray(model.payload["mean"]))
            if method == "bayesian_private":
                # Fixed information budget, without inspecting future missing
                # labels or the eventual recording length. At most one unit is
                # consumed by the whole private sequence.
                weight = min(1. / 60., max(0., 1. - belief.information_weight))
                if weight > 1e-12:
                    belief.observe(x, value, weight=weight)
            if method == "residual_ema":
                residual = .75 * residual + .25 * (value - nominal)
            last = value
        for horizon in (10., 30., 60.):
            end = now + horizon
            target = next((j for j, time in enumerate(sequence.end_times_s) if abs(time - end) < 1e-6), None)
            if target is None:
                continue
            x = model.features(history_features(sequence, end, known_through_s=now))
            prediction = last if method == "persistence" else float(belief.predict(x)[0]) if method == "bayesian_private" else float(x @ np.asarray(model.payload["mean"]))
            if method == "residual_ema":
                prediction += residual
            # Future labels and future input changes are accessed only in this
            # scoring section, after the numerical prediction is finalized.
            actual = sequence.lengths_px[target]
            truth = math.log(actual / sequence.baseline_px) if actual is not None else None
            changed = any(now < e["at_s"] <= end for e in sequence.inputs)
            rows.append(dict(sequence_id=sequence.sequence_id, chip_group=sequence.chip_group, method=method,
                available_through_s=now, horizon_s=horizon, target_end_s=end, prediction_log_ratio=prediction,
                observed_log_ratio=truth, error=None if truth is None else prediction - truth,
                future_recorded_input_changed=changed, forecast_assumption="hold_latest_committed_setting",
                physical_size_validated=False, control_authorized=False))
    return rows
