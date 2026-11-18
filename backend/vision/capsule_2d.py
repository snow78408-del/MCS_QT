"""Offline dark-rim capsule hypotheses; no phase or control qualification."""
from __future__ import annotations

from collections import deque
import math

import cv2
import numpy as np
from scipy.signal import find_peaks

from .rectified_roi import wall_line_quad


def extended_channel_view(raw: np.ndarray, walls: list[dict]) -> tuple[np.ndarray, float, np.ndarray]:
    """Keep both end arcs visible; return the explicit sensor-to-view transform."""
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError('finite grayscale original required')
    geometry = wall_line_quad(raw.shape[1], raw.shape[0], walls)
    if geometry is None:
        raise ValueError('valid registered geometry required')
    quad, width, channel = geometry
    top, bottom = quad[:2].copy(), quad[[3, 2]].copy()
    delta = bottom-top
    source = np.array([top[0]-.35*delta[0], top[1]-.35*delta[1],
                       bottom[1]+.35*delta[1], bottom[0]+.35*delta[0]], np.float32)
    height = round(channel*1.7)
    target = np.array([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]], np.float32)
    transform = cv2.getPerspectiveTransform(source, target)
    # A missing sensor margin cannot be filled by repeating pixels and called a rim.
    if np.any(source[:, 0] < 0) or np.any(source[:, 0] > raw.shape[1]-1) or np.any(source[:, 1] < 0) or np.any(source[:, 1] > raw.shape[0]-1):
        raise ValueError('extended geometry leaves original sensor')
    view = cv2.warpPerspective(raw, transform, (width, height), flags=cv2.INTER_LINEAR)
    return view, float(channel), transform


def _caps(gray: np.ndarray, channel: float) -> list[dict]:
    image = gray.astype(np.float32)
    smooth = cv2.GaussianBlur(image, (0, 0), .7)
    detail = cv2.GaussianBlur(smooth, (0, 1), channel*.22)-smooth
    detail -= np.median(detail, axis=1, keepdims=True)
    residual = image-smooth
    noise = max(.15, float(1.4826*np.median(abs(residual-np.median(residual)))))
    ridge = np.clip(detail/noise, -6, 20)
    width = gray.shape[1]
    columns = np.arange(width, dtype=np.float32)
    events = []
    for sign, kind in ((1, 'left'), (-1, 'right')):
        best = np.full(width, -1e6)
        parameters = np.zeros((width, 4), float)
        for offset in (-.12, 0., .12):
            for scale in (.4, .5, .6):
                radius = channel*scale
                centre = (gray.shape[0]-1)/2+channel*offset
                yy = centre+np.linspace(-.92*radius, .92*radius, 25, dtype=np.float32)
                dx = radius-np.sqrt(np.maximum(0, radius*radius-(yy-centre)**2))
                ys = np.broadcast_to(yy[:, None], (len(yy), width)).copy()
                xx = np.broadcast_to(columns, (len(yy), width))
                curve = cv2.remap(ridge, xx+sign*dx[:, None], ys, cv2.INTER_LINEAR)
                mirror = cv2.remap(ridge, xx-sign*dx[:, None], ys, cv2.INTER_LINEAR)
                strength = curve.mean(0)
                orientation = (curve-mirror).mean(0)
                support = (curve > 1).mean(0)
                value = strength+orientation
                value[(strength < 1.5) | (orientation < .5) | (support < .55)] = -1e6
                improved = value > best
                parameters[improved] = np.c_[np.full(width, centre), np.full(width, radius), strength, orientation][improved]
                best = np.maximum(best, value)
        peaks, _ = find_peaks(best, height=6., prominence=1., distance=max(3, round(channel*.5)))
        for point in peaks:
            if channel*.2 < point < width-channel*.2:
                centre, radius, strength, orientation = parameters[point]
                events.append(dict(x=int(point), kind=kind, score=float(best[point]),
                    centre_y=float(centre), radius=float(radius), ridge_strength=float(strength),
                    orientation=float(orientation)))
    return sorted(events, key=lambda event: event['x'])


def _events(peaks: list[dict], channel: float) -> list[dict]:
    clusters: list[list[dict]] = []
    for peak in peaks:
        if not clusters or peak['x']-clusters[-1][-1]['x'] > channel*.4:
            clusters.append([])
        clusters[-1].append(peak)
    result = []
    for cluster in clusters:
        left = max((p for p in cluster if p['kind'] == 'left'), key=lambda p:p['score'], default=None)
        right = max((p for p in cluster if p['kind'] == 'right'), key=lambda p:p['score'], default=None)
        winner = max(cluster, key=lambda p:p['score'])
        if left and right and max(left['score'], right['score']) < 1.3*min(left['score'], right['score']):
            result.append(dict(winner, kind='ambiguous', alternatives=cluster))
        else:
            result.append(dict(winner, alternatives=cluster))
    return result


def capsule_hypotheses(gray: np.ndarray, channel: float) -> dict:
    """Require oriented left then right dark arcs, rather than a bright axial gap.

    The returned polygon is a fitted shape hypothesis, not a segmentation label.
    Long bodies have no arbitrary five-width ceiling. An intervening ambiguous
    end or an incompatible cap prevents joining across necks or other bodies.
    """
    if (gray.ndim != 2 or not np.isfinite(gray).all() or not math.isfinite(channel)
            or not 14 <= channel <= gray.shape[0] or gray.shape[1] < 3*channel):
        raise ValueError('finite extended grayscale view and supported channel required')
    events = _events(_caps(gray, channel), channel)
    candidates, rejected = [], []
    for left, right in zip(events, events[1:]):
        if left['kind'] != 'left' or right['kind'] != 'right':
            continue
        length = right['x']-left['x']
        reasons = []
        if length < max(channel*.8, left['radius']+right['radius']):
            reasons.append('caps_overlap')
        if abs(left['centre_y']-right['centre_y']) > channel*.25:
            reasons.append('cap_centres_inconsistent')
        if max(left['radius'], right['radius']) > 1.51*min(left['radius'], right['radius']):
            reasons.append('cap_radii_inconsistent')
        if reasons:
            rejected.append(dict(interval=[left['x'], right['x']], reasons=reasons))
            continue
        theta = np.linspace(-np.pi/2, np.pi/2, 17)
        r, cy, x = right['radius'], right['centre_y'], right['x']
        polygon = [(x-r+r*np.cos(t), cy+r*np.sin(t)) for t in theta]
        r, cy, x = left['radius'], left['centre_y'], left['x']
        polygon += [(x+r+r*np.cos(t), cy+r*np.sin(t)) for t in theta+np.pi]
        polygon = [[float(x), float(y)] for x, y in polygon]
        if any(not 0 <= x < gray.shape[1] or not 0 <= y < gray.shape[0] for x, y in polygon):
            rejected.append(dict(interval=[left['x'], right['x']], reasons=['shape_outside_view']))
            continue
        candidates.append(dict(interval=[left['x'], right['x']], polygon=polygon,
            score=min(left['score'], right['score']), left_cap=left, right_cap=right,
            optical_mode='dark_rim_capsule', segmentation_ground_truth=False,
            physical_detachment_proven=False, control_qualified=False))
    return dict(status='shape_hypotheses' if candidates else 'unresolved', candidates=candidates,
                cap_events=events, rejected_pairs=rejected, control_qualified=False)


def _flow(previous: np.ndarray, current: np.ndarray, candidate: dict, channel: float) -> dict:
    lo, hi = np.percentile(previous, [1, 99])
    if hi-lo < 1:
        return dict(status='texture_unresolved', tracks=0)
    before = np.clip((previous.astype(float)-lo)*255/(hi-lo), 0, 255).astype(np.uint8)
    after = np.clip((current.astype(float)-lo)*255/(hi-lo), 0, 255).astype(np.uint8)
    mask = np.zeros_like(before)
    a, b = candidate['interval']
    mask[:, max(0, int(a-channel*.4)):min(mask.shape[1], int(b+channel*.4))] = 255
    points = cv2.goodFeaturesToTrack(before, maxCorners=50, qualityLevel=.02, minDistance=3, mask=mask, blockSize=3)
    if points is None or len(points) < 4:
        return dict(status='texture_unresolved', tracks=0)
    kwargs = dict(winSize=(15, 15), maxLevel=2,
                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 25, .01))
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(before, after, points, None, **kwargs)
    if forward is None or ok is None:
        return dict(status='texture_unresolved', tracks=0)
    backward, valid, _ = cv2.calcOpticalFlowPyrLK(after, before, forward, None, **kwargs)
    if backward is None or valid is None:
        return dict(status='texture_unresolved', tracks=0)
    finite = np.isfinite(forward).all((1, 2)) & np.isfinite(backward).all((1, 2))
    selected = ok.ravel().astype(bool) & valid.ravel().astype(bool) & finite
    selected &= np.linalg.norm((backward-points)[:, 0], axis=1) < .75
    selected &= (forward[:, 0, 0] >= 0) & (forward[:, 0, 0] < before.shape[1])
    selected &= (forward[:, 0, 1] >= 0) & (forward[:, 0, 1] < before.shape[0])
    displacement = (forward-points)[selected, 0]
    if len(displacement) < 4:
        return dict(status='texture_unresolved', tracks=len(displacement))
    median = np.median(displacement, axis=0)
    spread = float(np.median(np.linalg.norm(displacement-median, axis=1)))
    amplitude = float(np.linalg.norm(median))
    status = 'mixed_or_alias'
    if amplitude < .35 and spread < .5:
        status = 'stationary_or_alias'
    elif abs(median[0]) > .75 and spread < max(.75, abs(median[0])*.5):
        status = 'apparent_translation'
    return dict(status=status, tracks=len(displacement), median_displacement_px=median.tolist(),
                median_residual_px=spread, independent_motion_bound_available=False)


class OpticalMotionEvidence:
    """Bounded, past-only appearance evidence; never certifies droplet identity."""

    def __init__(self) -> None:
        self._past: deque[tuple[float, np.ndarray]] = deque(maxlen=2)
        self._shape: tuple | None = None
        self._last: float | None = None

    def observe(self, view: np.ndarray, channel: float, stamp: float, candidates: list[dict]) -> list[dict]:
        if view.ndim != 2 or not np.isfinite(view).all() or not math.isfinite(channel) or not 14 <= channel <= view.shape[0]:
            raise ValueError('finite grayscale view and positive channel required')
        if not math.isfinite(stamp) or self._last is not None and stamp <= self._last:
            raise ValueError('strictly increasing finite capture time required')
        if self._shape is not None and self._shape != (view.shape, channel):
            raise ValueError('geometry changed; create a new motion observer')
        for candidate in candidates:
            a, b = candidate['interval']
            if not np.isfinite([a, b]).all() or not 0 <= a < b < view.shape[1]:
                raise ValueError('candidate interval outside view')
        if self._last is not None and stamp-self._last > .5:
            self._past.clear()
        self._shape, self._last = (view.shape, channel), stamp
        rows = []
        for candidate in candidates:
            a, b = candidate['interval']
            evidence = []
            for time, image in self._past:
                evidence.append(dict(_flow(image, view, candidate, channel), elapsed_s=stamp-time))
            status = 'history_warmup'
            if len(evidence) == 2:
                if all(e['status'] == 'stationary_or_alias' for e in evidence):
                    status = 'stationary_or_alias'
                elif all(e['status'] == 'apparent_translation' for e in evidence):
                    speeds = [e['median_displacement_px'][0]/e['elapsed_s'] for e in evidence]
                    if min(speeds)*max(speeds) > 0 and max(map(abs, speeds)) < 2*min(map(abs, speeds)):
                        status = 'consistent_apparent_translation'
                    else:
                        status = 'mixed_or_alias'
                else:
                    status = 'mixed_or_alias'
            rows.append(dict(interval=[a, b], status=status, comparisons=evidence,
                identity_qualified=False, physical_detachment_proven=False, control_qualified=False))
        self._past.append((stamp, view.copy()))
        return rows
