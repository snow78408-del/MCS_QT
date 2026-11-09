"""Timestamp-aware spectral diagnostics; optical peaks are not pump diagnoses."""
from __future__ import annotations

import math
import numpy as np
from scipy.signal import lombscargle


def cadence_blocks(times, modes, *, gap_factor: float = 3.) -> list[tuple[int, int]]:
    t = np.asarray(times, float)
    if (t.ndim != 1 or len(t) < 2 or len(modes) != len(t) or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0) or not math.isfinite(gap_factor) or gap_factor <= 1):
        raise ValueError("Strict timestamps and acquisition mode per frame required")
    changes = [0] + [i for i in range(1, len(t)) if modes[i] != modes[i-1]] + [len(t)]
    blocks = []
    for start, stop in zip(changes, changes[1:]):
        if stop - start < 2:
            continue
        dt = np.diff(t[start:stop])
        typical = float(np.median(dt))
        cuts = [start] + (start + 1 + np.flatnonzero(dt > gap_factor * typical)).tolist() + [stop]
        blocks.extend((a, b) for a, b in zip(cuts, cuts[1:]) if b - a >= 2)
    return blocks


def spectrum_diagnostic(times, values, *, command_period_s: float = 10., minimum_samples: int = 64,
                        maximum_frequencies: int = 1536) -> dict:
    """Detrend and Lomb-Scargle within one declared cadence block.

    A conservative median-cadence ceiling limits this diagnostic search; it is
    not a general irregular-sampling Nyquist theorem. Missing values remain
    missing and poor coverage suppresses the spectral conclusion.
    """
    t, y = np.asarray(times, float), np.asarray(values, float)
    if (t.ndim != 1 or t.shape != y.shape or len(t) < 2 or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0) or not math.isfinite(command_period_s) or command_period_s <= 0
            or type(minimum_samples) is not int or minimum_samples < 8
            or type(maximum_frequencies) is not int or maximum_frequencies < 32):
        raise ValueError("Invalid spectral chronology or settings")
    good = np.isfinite(y)
    full_duration = float(t[-1] - t[0])
    result = dict(samples=len(t), finite_samples=int(good.sum()), coverage=float(good.mean()),
                  duration_s=full_duration, command_period_s=command_period_s,
                  command_sampling_ceiling_hz=.5 / command_period_s,
                  physical_control_bandwidth_verified=False, pump_cause_identified=False,
                  control_authorized=False)
    if good.sum() < minimum_samples or good.mean() < .7:
        return dict(result, status="insufficient_coverage", dominant_frequency_hz=None)
    cadence = float(np.median(np.diff(t)))
    tx, x = t[good] - t[0], y[good]
    if np.max(np.diff(tx)) > max(5 * cadence, .1 * full_duration):
        return dict(result, status="large_measurement_gap", dominant_frequency_hz=None)
    design = np.c_[np.ones(len(tx)), tx - tx.mean()]
    coef = np.linalg.lstsq(design, x, rcond=None)[0]
    residual = x - design @ coef
    result.update(linear_slope_per_s=float(coef[1]), trend_change=float(coef[1] * full_duration),
                  residual_rms=float(np.sqrt(np.mean(residual**2))),
                  median_interval_s=cadence, interval_jitter_fraction=float(np.std(np.diff(t)) / cadence))
    if np.var(residual) <= max(1e-12, np.var(x) * 1e-12):
        return dict(result, status="no_periodic_residual", dominant_frequency_hz=None)
    lower, upper = 2 / full_duration, .4 / cadence
    if lower >= upper:
        return dict(result, status="insufficient_frequency_span", dominant_frequency_hz=None)
    count = min(maximum_frequencies, max(64, int(math.ceil(full_duration * (upper-lower) * 4))))
    frequencies = np.linspace(lower, upper, count)
    # The classic API is available on the project's SciPy>=1.10 floor. The
    # intercept was already fitted above; no uniform resampling or zero filling.
    power = lombscargle(tx, residual, 2 * np.pi * frequencies, normalize=True)
    peak = int(np.argmax(power))
    frequency = float(frequencies[peak])
    sampling_window = abs(np.exp(-2j * np.pi * frequency * tx).mean())**2
    flags = []
    if power[peak] < .05:
        flags.append("weak_explained_variance_heuristic")
    if frequency * full_duration < 3:
        flags.append("fewer_than_three_cycles")
    if peak in (0, len(frequencies)-1):
        flags.append("frequency_search_boundary")
    if sampling_window > .1:
        flags.append("strong_sampling_window")
    if result["interval_jitter_fraction"] > .05:
        flags.append("large_timestamp_jitter")
    return dict(result, status="weak_spectral_peak" if power[peak] < .05 else "optical_periodicity_candidate",
                dominant_frequency_hz=frequency, reliability_flags=flags,
                period_s=1/frequency, normalized_peak_power=float(power[peak]),
                sampling_window_power_at_peak=float(sampling_window),
                above_command_sampling_ceiling=frequency > .5 / command_period_s,
                frequency_search_hz=[float(lower), float(upper)], frequency_resolution_hz=float(frequencies[1]-frequencies[0]),
                frequency_hz=frequencies.tolist(), normalized_power=power.tolist(),
                significance_calibrated=False, note="Peak may be droplet passage, optical variation, aliasing or drift residual; not pump attribution.")
