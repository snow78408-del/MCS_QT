"""Capture-separated fitting of a bounded post-restart residual model."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.optimize import least_squares

from .restart_response import RestartResidualModel


@dataclass(frozen=True)
class RestartObservation:
    episode_id: str
    chip_id: str
    measurement_domain: str
    condition_id: str
    nominal_model_id: str
    source: str
    source_sha256: str
    pump_status: str
    quality_accepted: bool
    isolated_restart: bool
    role: str
    start_s: float
    end_s: float
    measured_um: float
    nominal_um: float

    def __post_init__(self) -> None:
        if (
            not all(
                (
                    self.episode_id,
                    self.chip_id,
                    self.measurement_domain,
                    self.condition_id,
                    self.nominal_model_id,
                    self.source,
                )
            )
            or len(self.source_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.source_sha256)
            or self.pump_status not in {"verified_post_replacement", "pre_replacement", "unknown"}
            or type(self.quality_accepted) is not bool
            or type(self.isolated_restart) is not bool
            or self.role not in {"adaptation", "validation", "archive"}
            or any(
                isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (self.start_s, self.end_s, self.measured_um, self.nominal_um)
            )
            or not 0 <= self.start_s < self.end_s <= 600
            or min(self.measured_um, self.nominal_um) <= 0
        ):
            raise ValueError("audited isolated restart windows and finite measurements required")

    @property
    def eligible(self) -> bool:
        return (
            self.pump_status == "verified_post_replacement"
            and self.quality_accepted
            and self.isolated_restart
            and self.role != "archive"
        )


def fit_restart_response(rows: list[RestartObservation]) -> dict:
    """Choose the shape on adaptation episodes, then check separate episodes.

    Nominal values must already include the changed flow's delayed size response.
    This estimates an output residual and does not identify hydraulic pressure.
    """
    accepted = [r for r in rows if r.eligible]
    contexts = {(r.chip_id, r.measurement_domain, r.condition_id, r.nominal_model_id) for r in accepted}
    if len(contexts) != 1:
        raise ValueError("one private chip, conditions and frozen nominal model required")
    train = [r for r in accepted if r.role == "adaptation"]
    validation = [r for r in accepted if r.role == "validation"]
    train_ids = {r.episode_id for r in train}
    validation_ids = {r.episode_id for r in validation}
    if len(train_ids) < 2 or not validation_ids or train_ids & validation_ids:
        raise ValueError("two adaptation episodes and separate validation episodes required")
    for episode in train_ids | validation_ids:
        group = sorted((r for r in accepted if r.episode_id == episode), key=lambda r: r.start_s)
        if (
            len(group) < 6
            or group[-1].end_s - group[0].start_s < 90
            or any(b.start_s < a.end_s for a, b in zip(group, group[1:]))
        ):
            raise ValueError("nonoverlapping recovery windows spanning at least 90 seconds required")
    nodes, weights = np.polynomial.legendre.leggauss(8)

    def prepare(group):
        start = np.array([r.start_s for r in group])
        end = np.array([r.end_s for r in group])
        return (start[:, None] + end[:, None]) / 2 + (end - start)[:, None] * nodes / 2

    times = prepare(train)
    target = np.array([r.measured_um - r.nominal_um for r in train])
    episode_weights = np.array([1 / math.sqrt(sum(x.episode_id == r.episode_id for x in train)) for r in train])

    def predict(parameters, timestamps):
        values = parameters[0] * np.exp(-timestamps / math.exp(parameters[1]))
        if len(parameters) == 4:
            values += parameters[2] * np.exp(-timestamps / math.exp(parameters[3]))
        return np.clip(values, -20.0, 20.0) @ weights / 2

    candidates = []
    for initial in (
        [1.0, math.log(30.0)],
        [-1.0, math.log(60.0)],
        [3.0, math.log(10.0), -1.5, math.log(60.0)],
        [-3.0, math.log(10.0), 1.5, math.log(60.0)],
    ):
        count = len(initial) // 2
        fitted = least_squares(
            lambda p: (predict(p, times) - target) * episode_weights,
            initial,
            bounds=([-20.0, math.log(2.0)] * count, [20.0, math.log(120.0)] * count),
            max_nfev=300,
            loss="soft_l1",
        )
        singular = np.linalg.svd(fitted.jac, compute_uv=False)
        if fitted.success and singular[-1] > 0.001 * singular[0]:
            loss = float(np.mean((predict(fitted.x, times) - target) ** 2))
            candidates.append((loss + 0.0025 * len(initial), fitted.x, loss))
    if not candidates:
        raise ValueError("restart shape is unresolved in these measurements")
    _, parameters, train_mse = min(candidates, key=lambda r: r[0])
    model = RestartResidualModel(
        float(parameters[0]),
        math.exp(parameters[1]),
        maximum_total_um=20.0,
        rebound_amplitude_um=float(parameters[2]) if len(parameters) == 4 else 0.0,
        rebound_tau_s=math.exp(parameters[3]) if len(parameters) == 4 else 60.0,
    )
    actual = np.array([r.measured_um - r.nominal_um for r in validation])
    prediction = predict(parameters, prepare(validation))
    mse = float(np.mean((prediction - actual) ** 2))
    baseline = float(np.mean(actual**2))
    passed = mse < 0.9 * baseline and math.sqrt(mse) <= 0.5
    return dict(
        schema="restart-response-identification-v1",
        model=asdict(model),
        training_episodes=sorted(train_ids),
        validation_episodes=sorted(validation_ids),
        training_rmse_um=math.sqrt(train_mse),
        validation_rmse_um=math.sqrt(mse),
        uncorrected_validation_rmse_um=math.sqrt(baseline),
        validation_passed=bool(passed),
        selected_shape="biphasic" if len(parameters) == 4 else "single_decay",
        excluded_windows=len(rows) - len(accepted),
        nominal_model_id=accepted[0].nominal_model_id,
        physical_pressure_identified=False,
        control_authorized=False,
    )
