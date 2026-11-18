"""Conditional fixed-Q2 dynamics fitting from timed observations, without IO."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SurveySimulationProfile:
    tau_s: float = 30.0
    delay_s: float = 10.0
    gain_scale: float = 1.0
    noise_contract: str = "window_mean_um"
    move_weight: float = 0.03
    transaction_penalty_um2: float = 0.005
    observer_noise_floor_um: float = 0.25
    observer_bias_walk_um: float = 0.08
    observer_transient_std_um: float = 0.35
    inner_zone_fraction: float = 0.3

    def __post_init__(self) -> None:
        limits = dict(
            tau_s=(5, 150),
            delay_s=(0, 35),
            gain_scale=(0.2, 2.5),
            move_weight=(0, 1),
            transaction_penalty_um2=(0, 1),
            observer_noise_floor_um=(0.001, 5),
            observer_bias_walk_um=(0.001, 2),
            observer_transient_std_um=(0.001, 5),
            inner_zone_fraction=(0.01, 1),
        )
        for name, (lo, hi) in limits.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError(f"bounded finite simulation setting required: {name}")
        if self.noise_contract not in {"legacy_um_as_cv", "relative_window_proxy_percent", "window_mean_um"}:
            raise ValueError("explicit simulation noise contract required")

    def noise_input(self, mean_um: float, sigma_um: float) -> tuple[float, float | None]:
        if not all(math.isfinite(v) and v > 0 for v in (mean_um, sigma_um)):
            raise ValueError("positive window mean and noise required")
        if self.noise_contract == "legacy_um_as_cv":
            return sigma_um, None  # Historical comparison only; deliberately preserves the old error.
        if self.noise_contract == "relative_window_proxy_percent":
            return 100 * sigma_um / mean_um, None  # Proxy, not a measured single-droplet CV.
        return 0.0, sigma_um  # Synthetic single-droplet spread is not modeled.


def response_windows(
    samples: list[dict], commands: list[dict], steady: Callable[[float], float], tau_s: float, delay_s: float
) -> np.ndarray:
    """Unit-gain FOPDT window means for committed inputs, with an equilibrium origin."""
    if not samples or len(commands) < 2 or not math.isfinite(tau_s) or tau_s <= 0 or delay_s < 0:
        raise ValueError("timed samples, committed steps and positive dynamics required")
    starts = np.array([r["start_s"] for r in samples], float)
    ends = np.array([r["end_s"] for r in samples], float)
    times = np.array([r["time_s"] for r in commands], float)
    flows = np.array([r["q1"] for r in commands], float)
    if (
        not np.isfinite(np.r_[starts, ends, times, flows, delay_s]).all()
        or np.any(starts >= ends)
        or np.any(starts < 0)
        or np.any(starts[1:] < ends[:-1])
        or times[0] != 0
        or np.any(np.diff(times) <= 0)
        or np.any(flows <= 0)
    ):
        raise ValueError("ordered nonoverlapping source windows and committed command times required")

    def primitive(z):
        z = np.maximum(z, 0)
        return z + tau_s * np.expm1(-z / tau_s)

    values = np.zeros(len(samples))
    for i in range(1, len(commands)):
        delta = steady(float(flows[i])) - steady(float(flows[i - 1]))
        origin = times[i] + delay_s
        values += delta * (primitive(ends - origin) - primitive(starts - origin)) / (ends - starts)
    return values


def fit_survey_dynamics(samples: list[dict], commands: list[dict], steady: Callable[[float], float]) -> dict:
    """Fit only measured window means; validation records are supplied separately."""
    if len(samples) < 20:
        raise ValueError("at least twenty calibration windows required")
    y = np.array([r["measured_um"] for r in samples], float)
    if not np.isfinite(y).all() or np.any(y <= 0):
        raise ValueError("finite positive measured calibration windows required")
    trials = []
    for tau in (10, 20, 30, 45, 60, 90, 120):
        for delay in (0, 5, 10, 15, 20, 30):
            x = response_windows(samples, commands, steady, tau, delay)
            if np.std(x) < 0.03:
                continue
            offset, gain = np.linalg.lstsq(np.c_[np.ones(len(x)), x], y, rcond=None)[0]
            if 0.2 < gain < 2.5:
                trials.append((float(np.mean((offset + gain * x - y) ** 2)), tau, delay, gain, offset))
    if not trials:
        raise ValueError("calibration did not resolve a supported positive local gain")
    _, tau, delay, gain, offset = min(trials)

    def residual(params):
        t, d, g, b = params
        return b + g * response_windows(samples, commands, steady, t, d) - y

    fitted = least_squares(
        residual,
        [tau, delay, gain, offset],
        bounds=([5, 0, 0.2, min(y) - 3], [150, 35, 2.5, max(y) + 3]),
        loss="soft_l1",
        f_scale=0.2,
        max_nfev=500,
    )
    if not fitted.success:
        raise ValueError("conditional dynamics fit did not converge")
    tau, delay, gain, offset = map(float, fitted.x)
    return dict(
        tau_s=tau,
        delay_s=delay,
        gain_scale=gain,
        offset_um=offset,
        calibration_rmse_um=float(np.sqrt(np.mean(residual(fitted.x) ** 2))),
        calibration_windows=len(samples),
        parameter_at_search_boundary=bool(tau < 5.01 or tau > 149.99 or delay > 34.99 or gain < 0.201 or gain > 2.499),
        initial_equilibrium_assumed=True,
        physical_parameters_identified=False,
        control_authorized=False,
        fitting_fields=["start_s", "end_s", "measured_um", "time_s", "q1"],
    )


def validate_survey_dynamics(
    fit: dict, samples: list[dict], commands: list[dict], steady: Callable[[float], float]
) -> dict:
    values = np.array([r["measured_um"] for r in samples], float)
    prediction = fit["offset_um"] + fit["gain_scale"] * response_windows(
        samples, commands, steady, fit["tau_s"], fit["delay_s"]
    )
    if not np.isfinite(values).all() or len(values) < 10:
        raise ValueError("independent validation windows required")
    rmse = float(np.sqrt(np.mean((prediction - values) ** 2)))
    return dict(
        validation_rmse_um=rmse,
        validation_windows=len(values),
        conditional_fit_usable=bool(rmse <= 0.4 and not fit["parameter_at_search_boundary"]),
        physical_validation_passed=False,
        control_authorized=False,
    )
