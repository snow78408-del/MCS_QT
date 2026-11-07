"""Fixed offline ablations; no production detector imports this module."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import median_filter, percentile_filter

from backend.vision.capsule_profile import calibrated_phase_intervals
from tools.cross_domain_vision_lab import (
    correct_spatial_bias, local_noise_proposals, phase_components,
)
from tools.experimental_fractional_phase import calibrated_phase_intervals as fractional_phase
from tools.fixed_measurement_review import endpoint_changes


METHODS = (
    'baseline', 'gaussian_06', 'gaussian_12', 'median_3', 'bilateral',
    'fractional_bands', 'local_quantile_4w', 'local_quantile_8w',
    'morphological_4w', 'local_noise', 'local_noise_median_3',
    'local_noise_consensus', 'multiscale_endpoints', 'weak_smoothing_guard',
)


def fast_displacement(previous: np.ndarray, current: np.ndarray, channel: float) -> dict:
    """Vectorized equivalent of the offline bounded Pearson shift search.

    Prefix sums remove repeated slicing/centering; correlation supplies all
    overlapping dot products. Search range and ambiguity gates are unchanged.
    """
    if (previous.ndim != 1 or current.shape != previous.shape or len(previous) < 100
            or not np.isfinite(previous).all() or not np.isfinite(current).all()
            or not np.isfinite(channel) or channel <= 0):
        raise ValueError('Equal finite axial profiles and positive channel required')
    # Global centering stabilizes the variance calculation for large DC levels.
    a, b = previous.astype(float), current.astype(float)
    a, b = a-a.mean(), b-b.mean()
    n = len(a); limit = n//3
    shifts = np.arange(-limit,limit+1)
    a0, a1 = np.maximum(0,-shifts), np.minimum(n,n-shifts)
    b0, b1 = np.maximum(0,shifts), np.minimum(n,n+shifts)
    sizes = n-np.abs(shifts)
    def sums(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        prefix = np.r_[0.,np.cumsum(x)]
        return prefix[hi]-prefix[lo]
    sa, sb = sums(a,a0,a1), sums(b,b0,b1)
    va = np.maximum(0.,sums(a*a,a0,a1)-sa*sa/sizes)
    vb = np.maximum(0.,sums(b*b,b0,b1)-sb*sb/sizes)
    cross = np.correlate(b,a,mode='full')[n-1+shifts]-sa*sb/sizes
    norm = np.sqrt(va*vb)
    scores = np.divide(cross,norm,out=np.full_like(cross,-1.),where=norm>1e-8)
    best = int(np.argmax(scores)); exclusion = max(3,int(channel*.25))
    alternatives = np.abs(np.arange(len(scores))-best)>exclusion
    rival = float(np.max(scores[alternatives]))
    accepted = bool(scores[best]>=.9 and scores[best]-rival>=.03
                    and best not in (0,len(scores)-1))
    return dict(accepted=accepted,shift_px=int(shifts[best]) if accepted else None,
                best_shift_px=int(shifts[best]),correlation=float(scores[best]),
                separated_peak_margin=float(scores[best]-rival))


def preprocess(gray: np.ndarray, method: str) -> np.ndarray:
    if gray.ndim != 2 or min(gray.shape) < 18 or not np.isfinite(gray).all():
        raise ValueError('Finite rectified grayscale image required')
    x = gray.astype(np.float32)
    if method.startswith('gaussian_'):
        sigma = {'gaussian_06': .6, 'gaussian_12': 1.2}[method]
        return cv2.GaussianBlur(x, (0,1), sigma)
    if method == 'median_3':
        return median_filter(x, size=(1,3), mode='reflect')
    if method == 'bilateral':
        return cv2.bilateralFilter(x, 5, 5., 1.)
    if method in ('local_quantile_4w', 'local_quantile_8w', 'morphological_4w'):
        signal = phase_components(gray)[1]
        multiple = 8 if method == 'local_quantile_8w' else 4
        size = int(multiple*(gray.shape[0]-1)) | 1
        if method == 'morphological_4w':
            kernel = np.ones((1,size),np.uint8)
            lower = cv2.morphologyEx(signal[None],cv2.MORPH_OPEN,kernel).ravel()
            upper = cv2.morphologyEx(signal[None],cv2.MORPH_CLOSE,kernel).ravel()
        else:
            lower = percentile_filter(signal,15,size=size,mode='reflect')
            upper = percentile_filter(signal,85,size=size,mode='reflect')
        bias = cv2.GaussianBlur(((lower+upper)/2)[None], (0,0), gray.shape[0]-1).ravel()
        return correct_spatial_bias(gray,bias-np.median(bias))
    if method == 'baseline':
        return gray
    raise ValueError('Unknown preprocessing method')


def detect_variant(gray: np.ndarray, reference_width_px: float, *, method: str,
                   **kwargs) -> list[tuple[int,int]]:
    if method not in METHODS:
        raise ValueError('Unknown offline variant')
    if method == 'fractional_bands':
        return fractional_phase(gray,reference_width_px,fractional_bands=True,**kwargs)
    if method in ('local_noise', 'local_noise_median_3'):
        data = preprocess(gray,'median_3') if method.endswith('median_3') else gray
        return local_noise_proposals(data,reference_width_px,**kwargs)
    if method == 'weak_smoothing_guard':
        # Follow-up hypothesis: use a mild perturbation only to veto unstable
        # candidates. Retain the raw-image endpoints, not smoothed boundaries.
        base = calibrated_phase_intervals(gray,reference_width_px,**kwargs)
        clean_kwargs = {k:v for k,v in kwargs.items() if k != 'diagnostics'}
        perturbed = calibrated_phase_intervals(preprocess(gray,'gaussian_06'),
                                              reference_width_px,**clean_kwargs)
        supported = {m['reference_index'] for m in endpoint_changes(base,perturbed)['matched']
                     if max(abs(m['left_shift']),abs(m['right_shift'])) <= .25*reference_width_px}
        return [pair for i,pair in enumerate(base) if i in supported]
    if method in ('multiscale_endpoints','local_noise_consensus'):
        base = calibrated_phase_intervals(gray,reference_width_px,**kwargs)
        clean_kwargs = {k:v for k,v in kwargs.items() if k != 'diagnostics'}
        scales = [preprocess(gray,m) for m in ('gaussian_06','gaussian_12')]
        if method == 'multiscale_endpoints':
            votes = [[pair] for pair in base]
            for data in scales:
                measured = calibrated_phase_intervals(data,reference_width_px,**clean_kwargs)
                for match in endpoint_changes(base,measured)['matched']:
                    i,j = match['reference_index'],match['candidate_index']
                    if max(abs(match['left_shift']),abs(match['right_shift'])) <= .25*reference_width_px:
                        votes[i].append(measured[j])
            return [tuple(int(round(v)) for v in np.median(pairs,axis=0)) for pairs in votes]
        proposed = local_noise_proposals(gray,reference_width_px,**clean_kwargs)
        others = [local_noise_proposals(data,reference_width_px,**clean_kwargs) for data in scales]
        consensus = set(range(len(proposed)))
        for measured in others:
            consensus &= {m['reference_index'] for m in endpoint_changes(proposed,measured)['matched']
                          if max(abs(m['left_shift']),abs(m['right_shift'])) <= .15*reference_width_px}
        additions = [p for i,p in enumerate(proposed) if i in consensus
                     and not any(min(p[1],b)>max(p[0],a) for a,b in base)]
        return sorted(base+additions)
    return calibrated_phase_intervals(preprocess(gray,method),reference_width_px,**kwargs)
