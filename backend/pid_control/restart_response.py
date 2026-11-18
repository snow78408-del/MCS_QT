"""Bounded restart residual predictions; not a pressure calibration."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class RestartResidualModel:
    amplitude_um: float
    tau_s: float
    activity_scale_ul_min: float = 0.25
    maximum_total_um: float = 5.0
    rebound_amplitude_um: float = 0.0
    rebound_tau_s: float = 60.0

    def __post_init__(self) -> None:
        if (
            not all(
                math.isfinite(x)
                for x in (
                    self.amplitude_um,
                    self.tau_s,
                    self.activity_scale_ul_min,
                    self.maximum_total_um,
                    self.rebound_amplitude_um,
                    self.rebound_tau_s,
                )
            )
            or abs(self.amplitude_um) > self.maximum_total_um
            or not 2 <= self.tau_s <= 120
            or abs(self.rebound_amplitude_um) > self.maximum_total_um
            or not 2 <= self.rebound_tau_s <= 120
            or not 0 < self.activity_scale_ul_min <= 1
            or not 0 < self.maximum_total_um <= 20
        ):
            raise ValueError("finite bounded experimental restart residual required")

    def kernel(self, elapsed: np.ndarray) -> np.ndarray:
        elapsed = np.asarray(elapsed, float)
        age = np.maximum(elapsed, 0.0)
        return np.where(
            elapsed >= 0,
            self.amplitude_um * np.exp(-age / self.tau_s)
            + self.rebound_amplitude_um * np.exp(-age / self.rebound_tau_s),
            0.0,
        )

    @property
    def recovery_tau_s(self) -> float:
        return max(self.tau_s, self.rebound_tau_s if self.rebound_amplitude_um else 0.0)

    @property
    def active(self) -> bool:
        return bool(self.amplitude_um or self.rebound_amplitude_um)

    def envelope(self, elapsed: float) -> float:
        age = max(0.0, elapsed)
        return abs(self.amplitude_um) * math.exp(-age / self.tau_s) + abs(self.rebound_amplitude_um) * math.exp(
            -age / self.rebound_tau_s
        )

    def window_mean(self, start: float, end: float, committed_times) -> float:
        """Average the bounded superposition of actual completed restart events."""
        times = np.asarray(committed_times, float)
        if (
            not math.isfinite(start)
            or not math.isfinite(end)
            or end <= start
            or times.ndim != 1
            or not np.isfinite(times).all()
        ):
            raise ValueError("ordered finite restart measurement window required")
        cuts = [start] + sorted(set(times[(times > start) & (times < end)].tolist())) + [end]
        nodes, weights = np.polynomial.legendre.leggauss(8)
        result = 0.0
        for left, right in zip(cuts, cuts[1:]):
            sample = (left + right) / 2 + (right - left) * nodes / 2
            values = np.sum(self.kernel(sample[:, None] - times), axis=1)
            result += (
                (right - left)
                / (2 * (end - start))
                * float(weights @ np.clip(values, -self.maximum_total_um, self.maximum_total_um))
            )
        return result

    def activity(self, moves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Smooth plan activation and analytic derivative, in request units.

        A final encoded first-move comparison treats an actual restart as a
        full event; this smooth surrogate is only for continuous optimization.
        """
        moves = np.asarray(moves, float)
        if moves.ndim != 2 or moves.shape[1] != 2 or not np.isfinite(moves).all():
            raise ValueError("finite two-channel plan increments required")
        squared = np.sum(moves * moves, axis=1)
        scale2 = self.activity_scale_ul_min**2
        return squared / (squared + scale2), 2 * scale2 * moves / (squared[:, None] + scale2) ** 2
