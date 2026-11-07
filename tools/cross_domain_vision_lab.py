"""Offline illumination, local-noise and temporal evidence experiments.

No production imports this module. Proposals and tracks are not measurements.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from backend.vision.capsule_profile import calibrated_phase_intervals


def phase_components(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if gray.ndim != 2 or min(gray.shape) < 18 or not np.isfinite(gray).all():
        raise ValueError('Finite rectified grayscale image required')
    h = gray.shape[0]
    upper = gray[max(1, int(h*.08)):int(h*.25)].mean(axis=0)
    lower = gray[int(h*.76):int(h*.94)].mean(axis=0)
    centre = gray[int(h*.35):int(h*.65)].mean(axis=0)
    raw = lower-upper
    smooth = cv2.GaussianBlur(raw.astype(np.float32)[None], (0, 0), 2.).ravel()
    return raw, smooth, centre-(upper+lower)/2


def fit_spatial_bias(frames: list[np.ndarray]) -> np.ndarray:
    """Freeze a smooth transverse bias from a separate calibration block.

    This simplified additive model is inspired by shading correction, not BaSiC.
    Preserve the global phase offset; do not force a jet to become carrier.
    """
    if len(frames) < 10 or len({f.shape for f in frames}) != 1:
        raise ValueError('At least ten same-geometry calibration images required')
    signals = np.stack([phase_components(f)[1] for f in frames])
    low, high = np.percentile(signals, [10, 90], axis=0)
    midpoint = (low+high)/2
    bias = cv2.GaussianBlur(midpoint[None].astype(np.float32), (0, 0),
                            2.*(frames[0].shape[0]-1)).ravel()
    return bias-np.median(bias)


def correct_spatial_bias(gray: np.ndarray, bias: np.ndarray) -> np.ndarray:
    if bias.shape != (gray.shape[1],) or not np.isfinite(bias).all():
        raise ValueError('Bias must match registered axial geometry')
    h = gray.shape[0]
    row = np.arange(h, dtype=float)
    u = row[max(1, int(h*.08)):int(h*.25)].mean()
    l = row[int(h*.76):int(h*.94)].mean()
    # Float output avoids clipping/uint8 overflow; correction is radiometric.
    weights = (row-(u+l)/2)/(l-u)
    return gray.astype(float)-weights[:, None]*bias[None]


def local_noise_proposals(gray: np.ndarray, reference_width_px: float, *,
                          intensity_scale: float = 1., diagnostics: dict | None = None,
                          support_fraction: float = .02,
                          endpoint_support_fraction: float = .03) -> list[tuple[int, int]]:
    """Keep the baseline plus explicitly provisional local-evidence additions.

    CFAR-inspired noise normalization, without a CFAR false-alarm guarantee.
    Only revisit carrier rejections; keep contrast, curvature and edge checks.
    """
    trace: dict = {}
    base = calibrated_phase_intervals(gray, reference_width_px,
        intensity_scale=intensity_scale, diagnostics=trace,
        support_fraction=support_fraction, endpoint_support_fraction=endpoint_support_fraction)
    additions = []
    if trace.get('candidate_rejections'):
        raw, smooth, curvature = phase_components(gray)
        signal = smooth*intensity_scale-trace['offset_gray']
        residual = (raw-smooth)*intensity_scale
        curvature *= intensity_scale
        channel, width = reference_width_px, gray.shape[1]
        margin = max(3, int(np.ceil(channel*.2)))
        for rejection in trace['candidate_rejections']:
            if rejection['reason'] != 'carrier_evidence':
                continue
            peak, lo, hi = (rejection[k] for k in ('peak', 'lo', 'hi'))
            floors = [rejection['left_floor'], rejection['right_floor']]
            # Require both sides to remain negative; never re-centre a positive jet.
            if max(floors) > 0:
                continue
            lefts = np.flatnonzero(signal[lo:peak+1] <= floors[0]+support_fraction*(signal[peak]-floors[0]))
            rights = np.flatnonzero(signal[peak:hi+1] <= floors[1]+support_fraction*(signal[peak]-floors[1]))
            if not len(lefts) or not len(rights):
                continue
            a, b = lo+int(lefts[-1]), peak+int(rights[0])
            if a < margin or b >= width-margin or a == lo or b == hi or not channel < b-a < 4*channel:
                continue
            # Carrier-only training bands outside the candidate protect noise
            # estimation from target texture. Insufficient evidence stays rejected.
            flanks = [slice(max(lo, a-10), a), slice(b, min(hi+1, b+10))]
            if min(len(residual[s]) for s in flanks) < 5:
                continue
            noise = [max(.25*intensity_scale, 1.4826*float(np.median(np.abs(residual[s]-np.median(residual[s]))))) for s in flanks]
            if any(signal[peak]-floor < max(15., 6.*sigma) for floor, sigma in zip(floors, noise)):
                continue
            if max(abs(float(np.median(curvature[s]))) for s in flanks) > 12.:
                continue
            fraction = max(support_fraction, endpoint_support_fraction)
            lc = np.flatnonzero(signal[a:peak+1] <= floors[0]+fraction*(signal[peak]-floors[0]))
            rc = np.flatnonzero(signal[peak:b+1] <= floors[1]+fraction*(signal[peak]-floors[1]))
            aa = a+int(lc[-1]) if len(lc) else a
            bb = peak+int(rc[0]) if len(rc) else b
            if max(aa-a, b-bb) <= channel*.25 and bb-aa > channel:
                if max(abs(float(np.median(curvature[max(0, aa-10):aa]))),
                       abs(float(np.median(curvature[bb:min(width, bb+10)])))) <= 12.:
                    a, b = aa, bb
            if not any(min(b, d) > max(a, c) for c, d in base+additions):
                additions.append((a, b))
    if diagnostics is not None:
        diagnostics.update(trace, provisional_additions=additions,
                           experimental=True, measurement_accepted=False)
    return sorted(base+additions)


def associate_observations(previous: list, current: list, channel: float,
                           *, frame_gap: int, predicted_shift: float = 0.) -> list[tuple[int, int]]:
    """One-step evidence links only, no interpolation or fabricated endpoints."""
    if frame_gap != 1 or not previous or not current:
        return []
    if not np.isfinite(channel) or channel <= 0 or not np.isfinite(predicted_shift):
        raise ValueError('Finite positive geometry and finite displacement required')
    cost = np.full((len(previous), len(current)), 1e6)
    for i, (a, b) in enumerate(previous):
        for j, (c, d) in enumerate(current):
            displacement = abs((c+d-a-b)/2-predicted_shift)
            length_change = abs((d-c)-(b-a))
            if displacement <= .5*channel and length_change <= .3*channel:
                cost[i,j] = displacement+length_change
    ii,jj = linear_sum_assignment(cost)
    return [(int(i),int(j)) for i,j in zip(ii,jj) if cost[i,j] < 1e6]


def estimate_displacement(previous: np.ndarray, current: np.ndarray,
                          channel: float) -> dict:
    """Cross-correlation with explicit rejection of repetitive-pattern aliases.

    No speed/direction is inferred when multiple separated shifts fit similarly.
    """
    if (previous.ndim != 1 or current.shape != previous.shape or len(previous) < 100
            or not np.isfinite(previous).all() or not np.isfinite(current).all()
            or not np.isfinite(channel) or channel <= 0):
        raise ValueError('Equal finite axial profiles and positive channel required')
    limit = len(previous)//3
    scores = []
    for shift in range(-limit, limit+1):
        a = previous[max(0, -shift):min(len(previous), len(previous)-shift)]
        b = current[max(0, shift):min(len(current), len(current)+shift)]
        a, b = a-a.mean(), b-b.mean()
        norm = float(np.linalg.norm(a)*np.linalg.norm(b))
        scores.append(float(a@b)/norm if norm > 1e-8 else -1.)
    best = int(np.argmax(scores))
    exclusion = max(3, int(channel*.25))
    rival = max(score for i, score in enumerate(scores) if abs(i-best) > exclusion)
    accepted = bool(scores[best] >= .9 and scores[best]-rival >= .03
                    and best not in (0, len(scores)-1))
    return dict(accepted=accepted, shift_px=best-limit if accepted else None,
                best_shift_px=best-limit, correlation=scores[best],
                separated_peak_margin=scores[best]-rival)


def endpoint_uncertainty(left_sigma: float, right_sigma: float,
                         covariance: float = 0.) -> float:
    """Length SD from endpoint errors; inputs require separate calibration."""
    if not np.isfinite([left_sigma,right_sigma,covariance]).all() or min(left_sigma,right_sigma) < 0:
        raise ValueError('Invalid endpoint uncertainty')
    if abs(covariance) > left_sigma*right_sigma:
        raise ValueError('Endpoint covariance is not positive semidefinite')
    return float(np.sqrt(max(0.,left_sigma**2+right_sigma**2-2*covariance)))
