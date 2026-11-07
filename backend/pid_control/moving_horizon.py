"""Offline finite-window output-disturbance estimation; no controller authority."""
from __future__ import annotations

import math
import numpy as np


def disturbance_forecast(planned, completed, *, horizon_steps: int, window: int = 8,
                         smoothness: float = 10., drift_penalty: float = 1.,
                         drift_damping_steps: float = 3.) -> dict:
    """Estimate residual levels with level-increment dynamics and regularisation.

    The known-input response is supplied by `planned`. No future measurements
    enter the finite horizon. This estimates output disturbance only, not pump
    gains, unknown physical fluid states, or a complete nonlinear do-mpc MHE.
    """
    nominal = np.asarray(planned, float)
    if (nominal.ndim != 1 or not np.isfinite(nominal).all() or np.any(nominal <= 0)
            or type(horizon_steps) is not int or horizon_steps < 1
            or len(completed) + horizon_steps > len(nominal) or type(window) is not int or window < 3
            or not all(math.isfinite(v) and v >= 0 for v in (smoothness, drift_penalty, drift_damping_steps))):
        raise ValueError("Invalid moving-horizon contract")
    if any(v is not None and (not math.isfinite(v) or v <= 0) for v in completed):
        raise ValueError("Completed measurements must be positive or None")
    target = len(completed) + horizon_steps - 1
    start = max(0, len(completed) - window)
    observed = [(i - start, v - nominal[i]) for i, v in enumerate(completed)
                if i >= start and v is not None]
    if not observed:
        return dict(prediction=float(nominal[target]), level=0., drift=0., observations=0,
                    control_authorized=False)
    n = len(completed) - start
    eye = np.eye(n)
    x = eye[[i for i, _ in observed]]
    y = np.array([v for _, v in observed])
    first = np.diff(eye, axis=0)
    second = np.diff(eye, n=2, axis=0)
    a = np.vstack([x, math.sqrt(drift_penalty) * first, math.sqrt(smoothness) * second])
    b = np.r_[y, np.zeros(len(first) + len(second))]
    state = np.linalg.lstsq(a, b, rcond=None)[0]
    drift = float(state[-1] - state[-2]) if n >= 2 else 0.
    lead = (drift_damping_steps * (1 - math.exp(-horizon_steps / drift_damping_steps))
            if drift_damping_steps else 0.)
    prediction = nominal[target] + state[-1] + drift * lead
    if not math.isfinite(prediction) or prediction <= 0:
        raise ValueError("Nonphysical moving-horizon prediction")
    return dict(prediction=float(prediction), level=float(state[-1]), drift=drift,
                observations=len(observed), control_authorized=False)
