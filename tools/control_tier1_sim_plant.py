"""Independent conditional plant for the Control Tier 1 offline benchmark."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from backend.campaign.chapter3_runtime import encoded_flow
from backend.campaign.models import FlowPair, PumpTransactionRecord, WindowObservation
from backend.campaign.tier1_supervision import Tier1Metrology
from backend.vision.plug_geometry import motion_blur_length_um, plug_length_px_from_equivalent_diameter


@dataclass(frozen=True, slots=True)
class PlantShape:
    chip: str
    q1: tuple[float, ...]
    diameter_um: tuple[float, ...]
    source: str
    offset_um: float = 0.0
    curvature_um: float = 0.0
    safe_intervals: tuple[tuple[float, float], ...] = ()


class IndependentPlant:
    """PCHIP/curved equilibrium, asymmetric dynamics, independent pulses and sensor."""

    def __init__(self, shape: PlantShape, initial: FlowPair, metrology: Tier1Metrology, *,
                 seed: int, event: str = "none", amplitude_scale: float = 1.0,
                 time_scale: float = 1.0, noise_scale: float = 1.0,
                 plant_kappa: float | None = None, window_period_s: float = 10.0) -> None:
        self.shape, self._flow, self._anchor = shape, initial, initial
        self.metrology = metrology
        self.plant_kappa = metrology.slip_ratio_kappa if plant_kappa is None else plant_kappa
        if not math.isfinite(self.plant_kappa) or self.plant_kappa <= 0.0:
            raise ValueError("Simulated sensor kappa must be finite and positive")
        if not math.isfinite(window_period_s) or window_period_s <= 0.0:
            raise ValueError("Simulated window period must be finite and positive")
        self._window_period_s = float(window_period_s)
        self._event = event
        self._scale_a, self._scale_t, self._noise_scale = amplitude_scale, time_scale, noise_scale
        self._curve = PchipInterpolator(shape.q1, shape.diameter_um, extrapolate=False)
        self._start, self._end = shape.q1[0], shape.q1[-1]
        self._rng_sensor = np.random.default_rng(seed)
        self._rng_regime = np.random.default_rng(seed + 5197)
        self._time, self._epoch, self._window = 0.0, 0, 0
        self._oil, self._water = 1000.0, 2000.0
        self._bulk = self.equilibrium(initial)
        self._response_flow = initial
        self._pending_until = -1.0
        self._events: list[tuple[float, float]] = []
        self._last_run = -math.inf
        self._persistent_started = False
        self.last_truth_um: float | None = None
        self.last_event = None
        self.last_plant_evidence: dict = {}
        self._stopped = False

    def equilibrium(self, flow: FlowPair) -> float:
        safe = min(max(flow.q1_ul_min, self._start), self._end)
        x = math.log(flow.ratio / 2.5)
        # This plant needs a shape and curvature only. The controller sees neither.
        return float(self._curve(safe)) + self.shape.offset_um + self.shape.curvature_um * x**2

    @staticmethod
    def drift_at(time_s: float) -> float:
        return .32 * math.sin(time_s / 145.0)

    def current_flow(self) -> FlowPair:
        return self._flow

    def remaining_volume_ul(self) -> tuple[float, float]:
        return self._oil, self._water

    def _advance(self, length: float, rate: FlowPair, fraction: float = 1.0) -> None:
        self._time += length
        self._oil -= rate.q1_ul_min * length * fraction / 60.0
        self._water -= rate.q2_ul_min * length * fraction / 60.0

    def apply_flow(self, flow: FlowPair, *, kind: str) -> PumpTransactionRecord:
        if self._stopped or flow == self._flow or not math.isclose(flow.q2_ul_min, self._flow.q2_ul_min):
            raise ValueError("Refusing invalid simulated transition")
        encoded = encoded_flow(flow)
        sign = math.copysign(1.0, encoded.q1_ul_min - self._flow.q1_ul_min)
        # The five-part transaction consumes oil during running and ramp portions only.
        self._advance(.20, self._flow)
        began = self._time
        self._advance(.78, self._flow, .5)
        stopped = self._time
        self._advance(1.24, self._flow, 0.0)
        written = self._time
        self._advance(.72, self._flow, 0.0)
        started = self._time
        self._advance(1.65, encoded, .55)
        self._last_run = self._time
        self._flow, self._epoch = encoded, self._epoch + 1
        self._pending_until = self._time + (4.0 if sign > 0 else 6.0)
        self._events.append((self._time, sign))
        return PumpTransactionRecord(f"sim-{self._epoch:03d}", kind, flow, encoded, encoded, True,
                                     began, stopped, written, started, self._time)

    def _pulse(self) -> float:
        # Independent direct implementation with movement-direction dependence.
        return sum(self._scale_a * (2.7 * math.exp(-(self._time - time) / (11.0 * self._scale_t))
                                    - 1.52 * math.exp(-(self._time - time) / (52.0 * self._scale_t)))
                   * (1.0 if sign > 0 else .78) for time, sign in self._events)

    def _is_jetting(self, risk_draw: float) -> bool:
        phi = self._flow.ratio
        phi_min, phi_max = self._start / self._flow.q2_ul_min, self._end / self._flow.q2_ul_min
        excursion = max(phi_min - phi, phi - phi_max)
        return bool(excursion > 1e-6 and risk_draw < min(.95, .12 + 2.5 * excursion))

    def observe_window(self) -> WindowObservation:
        start = self._time
        self._window += 1
        samples, pulses = [], []
        substeps = max(4, int(round(self._window_period_s / 0.5)))
        dt = self._window_period_s / substeps
        for _ in range(substeps):
            self._advance(dt, self._flow)
            if self._time >= self._pending_until:
                self._response_flow = self._flow
            equilibrium = self.equilibrium(self._response_flow) + self.drift_at(self._time)
            delta = equilibrium - self._bulk
            tau = 17.0 + (3.0 if delta > 0 else 0.0) + 1.6 * abs(delta)
            self._bulk += -math.expm1(-dt / tau) * delta
            pulse = self._pulse()
            pulses.append(pulse)
            samples.append(self._bulk + pulse)
        occlusion = self._event == "occlusion" and (
            self._window in (13, 14)
            if math.isclose(self._window_period_s, 10.0, abs_tol=1e-6)
            else 120.0 <= start < 140.0
        )
        transient = self._event == "transient_filament" and self._epoch == 1 and 0 <= start - self._last_run < 10.0
        if (self._event == "persistent_filament" and self._window >= 6 and start >= self._last_run + 20.0
                and 0 < abs(self._flow.q1_ul_min - self._anchor.q1_ul_min) <= 22.0):
            self._persistent_started = True
        persistent = self._persistent_started
        natural = self._is_jetting(float(self._rng_regime.random()))
        filament = transient or persistent or natural
        self.last_event = ("occlusion" if occlusion else "transient_filament" if transient else
                           "persistent_filament" if persistent else "natural_filament" if natural else "none")
        self.last_truth_um = None if filament else float(np.mean(samples))
        self.last_plant_evidence = dict(steady_um=self.equilibrium(self._flow), drift_um=self.drift_at((start + self._time) / 2),
                                        pulse_um=float(np.mean(pulses)), initial_steady_um=self.equilibrium(self._anchor))
        m = self.metrology
        # Simulate independent end-point travel and optical noise at the frozen 80 us exposure.
        noise = np.clip(self._rng_sensor.normal(size=len(samples)), -2.75, 2.75) * (.64 * self._noise_scale)
        motion = motion_blur_length_um(self._flow.total, m.width_um, m.height_um, 80e-6, self.plant_kappa)
        if filament or occlusion:
            measured = None if filament else 44.0  # a false low measurement exposed only to the diagnostic arm
            average = measured
        else:
            observed = [m.diameter_um(plug_length_px_from_equivalent_diameter(
                exact, m.height_um, m.width_um, m.volume_correction_factor) + motion + error, self._flow)
                        for exact, error in zip(samples, noise, strict=True)]
            measured, average = float(np.median(observed)), float(np.mean(observed))
        return WindowObservation(self._epoch, self._window, start, self._time,
                                 0 if filament or occlusion else len(samples), len(samples), average, measured,
                                 regime_label="occluded" if occlusion else "unbroken_filament" if filament else "complete_droplet",
                                 measurement_quality="rejected" if filament or occlusion else "accepted",
                                 flow_readback=self._flow, filament_frame_fraction=float(filament),
                                 metrology=m.evidence(wall_status="centered", optical_fault=occlusion))

    def verify_stop(self) -> dict:
        self._stopped = True
        return dict(verified=True, timestamp_s=self._time, reason="simulated_verified_stop")
