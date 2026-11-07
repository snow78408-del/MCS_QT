"""Isolated research snapshot of the phase profile with fractional row sampling.

Not imported by production vision. Kept to reproduce the rejected experiment.
"""
from __future__ import annotations

import cv2
import numpy as np


def _fractional_row_mean(gray: np.ndarray, start: float, stop: float) -> np.ndarray:
    """Integrate row cells across fractional boundaries without integer jumps."""
    edges = np.arange(gray.shape[0], dtype=float)
    weights = np.maximum(0., np.minimum(edges + 1., stop) - np.maximum(edges, start))
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError('Empty or invalid fractional row band')
    return np.sum(gray.astype(float) * weights[:, None], axis=0) / weights.sum()


def calibrated_phase_intervals(
    gray: np.ndarray,
    reference_width_px: float,
    *,
    support_fraction: float = .02,
    endpoint_support_fraction: float = .03,
    intensity_scale: float = 1.0,
    fractional_bands: bool = False,
    diagnostics: dict | None = None,
) -> list[tuple[int, int]]:
    """Measure weak outer menisci for the user-calibrated imaging phase.

    A zero crossing measures only the high-contrast body core. Recover the
    outer support relative to each local carrier plateau instead. Both sides
    must return to carrier; a strong centre/shoulder curvature in a flank is
    evidence of a connected thread, not an isolated droplet endpoint.

    Constants were calibrated on reviewed images, not per-frame coordinates.
    This profile assumes the reviewed upper/lower phase ordering. Other
    illumination or optics require new calibration; it is not phase agnostic.
    """
    if diagnostics is not None:
        diagnostics.update(status="geometry_unusable", offset_gray=0.0)
    if isinstance(intensity_scale, bool) or not np.isfinite(intensity_scale) or not 1 <= intensity_scale <= 4:
        raise ValueError("phase intensity scale must be finite and in [1, 4]")
    if not np.isfinite(support_fraction) or not 0 < support_fraction < .5:
        raise ValueError("phase support fraction must be finite and in (0, .5)")
    if not np.isfinite(endpoint_support_fraction) or not 0 < endpoint_support_fraction < .5:
        raise ValueError("endpoint support fraction must be finite and in (0, .5)")
    if gray.ndim != 2:
        raise ValueError("calibrated phase input must be grayscale")
    height, width = gray.shape
    channel = float(reference_width_px)
    if (height < 18 or width < max(100, height * 3)
            or not np.isfinite(channel) or not 14 <= channel <= height):
        return []
    # Explicit experimental option only. Integer band boundaries remain the
    # registered production definition until endpoint accuracy is established.
    if type(fractional_bands) is not bool:
        raise ValueError('fractional_bands must be a boolean')
    if fractional_bands:
        upper = _fractional_row_mean(gray, max(1., height * .08), height * .25)
        lower = _fractional_row_mean(gray, height * .76, height * .94)
        centre = _fractional_row_mean(gray, height * .35, height * .65)
    else:
        upper = np.mean(gray[max(1, int(height * .08)):int(height * .25)], axis=0)
        lower = np.mean(gray[int(height * .76):int(height * .94)], axis=0)
        centre = np.mean(gray[int(height * .35):int(height * .65)], axis=0)
    if diagnostics is not None:
        diagnostics['fractional_bands'] = fractional_bands
    if intensity_scale != 1.0:
        # An explicitly calibrated radiometric scale is constant for a study,
        # not estimated from each frame's contrast. Reject weak/noisy evidence
        # before scaling, and retain the original relative endpoint supports.
        raw_signal = lower - upper
        smooth = cv2.GaussianBlur(raw_signal.astype(np.float32).reshape(1, -1), (0, 0), 2.0).ravel()
        residual = raw_signal - smooth
        noise = float(1.4826 * np.median(np.abs(residual - np.median(residual))))
        span = float(np.diff(np.percentile(smooth, [10, 90]))[0])
        snr = span / max(noise, .25)
        if diagnostics is not None:
            diagnostics.update(intensity_scale=float(intensity_scale), raw_contrast_span_gray=span,
                               raw_noise_sigma_gray=noise, raw_contrast_snr=snr)
        if span < 6.0 or snr < 12.0:
            if diagnostics is not None:
                diagnostics['status'] = 'raw_signal_unresolved'
            return []
        upper, lower, centre = (v * intensity_scale for v in (upper, lower, centre))
    curvature = centre - (upper + lower) / 2
    signal = cv2.GaussianBlur(
        (lower - upper).astype(np.float32).reshape(1, -1), (0, 0), 2.0
    ).ravel()
    # A negative transverse illumination bias can hide otherwise resolved
    # menisci below the absolute peak gate. Correct that bias without scaling
    # contrast or moving relative-support endpoints. Do not centre positive
    # offsets: a connected water thread can dominate the field and centring
    # it would turn internal texture into artificial carrier gaps.
    low, high = np.percentile(signal, [10, 90])
    offset = min(0.0, float((low + high) / 2))
    if diagnostics is not None:
        diagnostics.update(status="phase_contrast_unresolved",
                           contrast_span_gray=float(high - low), offset_gray=offset)
    if high - low < 15.0:
        return []
    signal = signal - offset
    # An unbroken jet can occupy most of the field while detached droplets
    # coexist downstream. Establish carrier evidence around each candidate;
    # the global phase occupancy does not locate the pinch-off boundary.
    maxima = np.flatnonzero((signal[1:-1] >= signal[:-2])
                           & (signal[1:-1] > signal[2:])
                           & (signal[1:-1] > 8.0)) + 1
    peaks: list[int] = []
    for peak in sorted(maxima, key=lambda k: signal[k], reverse=True):
        if all(abs(peak - previous) >= channel for previous in peaks):
            peaks.append(int(peak))
    peaks.sort()
    # Internal intensity maxima without an intervening carrier phase are
    # one body seed, not two droplets. Keep the stronger maximum.
    grouped: list[int] = []
    for peak in peaks:
        if grouped and np.min(signal[grouped[-1]:peak + 1]) > 0:
            if signal[peak] > signal[grouped[-1]]:
                grouped[-1] = peak
        else:
            grouped.append(peak)
    peaks = grouped
    intervals: list[tuple[int, int]] = []
    reach = int(channel * 2.4)
    for index, peak in enumerate(peaks):
        lo = max(0, peak - reach,
                 (peaks[index - 1] + peak) // 2 if index else 0)
        hi = min(width - 1, peak + reach,
                 (peaks[index + 1] + peak) // 2
                 if index + 1 < len(peaks) else width - 1)
        if lo >= peak or hi <= peak:
            continue
        left_floor = float(np.percentile(signal[lo:peak], 15))
        right_floor = float(np.percentile(signal[peak + 1:hi + 1], 15))
        if (max(left_floor, right_floor) > -5.0
                or min(signal[peak] - left_floor, signal[peak] - right_floor) < 15.0):
            continue
        left, right = peak, peak
        left_level = left_floor + support_fraction * (signal[peak] - left_floor)
        right_level = right_floor + support_fraction * (signal[peak] - right_floor)
        left_crossings = np.flatnonzero(signal[lo:peak + 1] <= left_level)
        right_crossings = np.flatnonzero(signal[peak:hi + 1] <= right_level)
        left = lo + int(left_crossings[-1]) if left_crossings.size else lo
        right = peak + int(right_crossings[0]) if right_crossings.size else hi
        # Require room to observe carrier on both sides, regardless of flow
        # direction. This is an evidence margin, not a fixed formation zone.
        flank_margin = max(3, int(np.ceil(channel * .2)))
        if (left < flank_margin or right >= width - flank_margin
                or left == lo or right == hi or not channel < right - left < channel * 4):
            continue
        if max(abs(float(np.median(curvature[max(0, left - 10):left]))),
               abs(float(np.median(curvature[right:min(width, right + 10)])))) > 12.0:
            continue
        # Tighten weak optical tails only AFTER the original carrier and
        # completeness gates. Raising the candidate threshold itself creates
        # additional false positives in the reviewed development images.
        fraction = max(support_fraction, endpoint_support_fraction)
        if fraction > support_fraction:
            lc = np.flatnonzero(signal[left:peak + 1] <= left_floor + fraction * (signal[peak] - left_floor))
            rc = np.flatnonzero(signal[peak:right + 1] <= right_floor + fraction * (signal[peak] - right_floor))
            a = left + int(lc[-1]) if lc.size else left
            b = peak + int(rc[0]) if rc.size else right
            if (max(a - left, right - b) <= channel * .25 and b - a > channel
                    and max(abs(float(np.median(curvature[max(0, a - 10):a]))),
                            abs(float(np.median(curvature[b:min(width, b + 10)])))) <= 12.):
                left, right = a, b
        intervals.append((left, right))
    if diagnostics is not None:
        diagnostics.update(status="bounded_candidates" if intervals else "bounded_phase_unresolved",
                           seed_count=len(peaks), bounded_count=len(intervals),
                           endpoint_support_fraction=endpoint_support_fraction)
    return intervals
