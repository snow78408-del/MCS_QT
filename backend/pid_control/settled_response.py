"""Paired settled-window evidence; no device IO or automatic gain qualification."""
from __future__ import annotations

import math

import numpy as np


# User-approved experimental window limit, revised on 2026-11-10.
EXPERIMENTAL_STEADY_CV_MAX_PERCENT = 10.0


def _window(window: dict, flows, *, require_steady_cv: bool = True) -> tuple[np.ndarray, float]:
    periods = window['periods']
    if len(periods) != 6:
        raise ValueError('six complete settled periods required')
    means = []
    variances = []
    for i, p in enumerate(periods):
        numbers = [p[k] for k in ('q1', 'q2', 'window_start', 'window_end',
                   'source_start', 'source_end', 'mean_um', 'cv_percent',
                   'invalid_fraction', 'mean_length_px', 'max_source_gap_s')]
        if not all(math.isfinite(x) for x in numbers):
            raise ValueError('finite source-period evidence required')
        sampled = 'control_cycle_deadline' in p
        cycle_start = p.get('control_cycle_start', p['window_start'])
        cycle_end = p.get('control_cycle_deadline', p['window_end'])
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                for v in (cycle_start, cycle_end))
                or not cycle_start <= p['window_start'] < p['window_end'] <= cycle_end):
            raise ValueError('finite ordered source and control-cycle bounds required')
        duration = p['window_end'] - p['window_start']
        edge = min(1., duration / 5) if sampled else 1.
        if (p['complete'] is not True or p['invalid_fraction'] < 0 or p['invalid_fraction'] > .1
                or p['mean_um'] <= 0 or p['mean_length_px'] <= 0 or p['cv_percent'] < 0
                or p['valid_frames'] < (max(2, math.ceil(duration)) if sampled else 10)
                or not 0 <= p['max_source_gap_s'] <= .5
                or not np.allclose([p['q1'], p['q2']], flows, rtol=0., atol=1e-7)
                or abs(cycle_end-cycle_start-10.) > 1e-6
                or not p['window_start'] <= p['source_start'] <= p['window_start']+edge
                or not p['window_end']-edge <= p['source_end'] <= p['window_end']):
            raise ValueError('incomplete, invalid or mixed-workpoint source periods')
        if i and (p['epoch'] != periods[i-1]['epoch'] or p['index'] != periods[i-1]['index']+1
                  or abs(cycle_start-periods[i-1].get('control_cycle_deadline', periods[i-1]['window_end'])) > 1e-6):
            raise ValueError('consecutive same-epoch source periods required')
        means.append(p['mean_um'])
        variances.append((p['mean_um']*p['cv_percent']/100.)**2)
    values = np.asarray(means)
    center = np.arange(6)-2.5
    slope = float(center @ (values-values.mean()) / (center @ center))
    noise = float(np.linalg.norm(values-values.mean()-slope*center)/2.)
    combined_sd = float(np.sqrt(np.mean(variances+(values-values.mean())**2)))
    if ((require_steady_cv and combined_sd/values.mean()*100 > EXPERIMENTAL_STEADY_CV_MAX_PERCENT)
            or abs(slope)*5 > max(1., 2*noise)):
        raise ValueError('response window has not settled')
    if (not math.isfinite(window['mean_length_px']) or
            not math.isclose(window['mean_length_px'],
                             np.mean([p['mean_length_px'] for p in periods]), abs_tol=1e-7)):
        raise ValueError('length aggregate inconsistent with source periods')
    return values, combined_sd


def assess_settled_response(before: dict, after: dict, before_flows, after_flows,
                            *, transaction_started: float, transaction_completed: float,
                            not_before: float) -> dict:
    """Describe one verified step without treating frames as independent samples.

    The resolution floor is an engineering allowance, not a confidence interval.
    Even a resolved mixed step alone has rank one and cannot identify two gains.
    """
    q = np.asarray([before_flows, after_flows], float)
    if q.shape != (2, 2) or not np.isfinite(q).all() or np.any(q <= 0):
        raise ValueError('two finite verified workpoints required')
    if not all(math.isfinite(t) for t in (transaction_started, transaction_completed, not_before)):
        raise ValueError('finite transaction timing required')
    if not transaction_started <= transaction_completed <= not_before:
        raise ValueError('ordered transaction and response-wait timestamps required')
    pre, pre_sd = _window(before, q[0])
    post, post_sd = _window(after, q[1])
    if (before['periods'][-1]['source_end'] > transaction_started
            or after['periods'][0]['source_start'] < not_before
            or after['periods'][0]['window_start'] < not_before
            or before['periods'][0]['epoch'] == after['periods'][0]['epoch']):
        raise ValueError('response includes pre-transaction or restart-transient samples')
    delta_q = q[1]-q[0]
    if np.linalg.norm(delta_q) < 1e-6:
        raise ValueError('no verified flow change; not a response experiment')
    delta = float(post.mean()-pre.mean())
    resolution = max(1., math.hypot(pre_sd, post_sd), float(np.ptp(pre)+np.ptp(post)))
    return dict(before_flows_ul_min=q[0].tolist(), after_flows_ul_min=q[1].tolist(),
        delta_flows_ul_min=delta_q.tolist(), before_mean_um=float(pre.mean()),
        after_mean_um=float(post.mean()), observed_delta_um=delta,
        response_resolution_um=resolution, response_resolved=abs(delta) > resolution,
        resolution_is_confidence_interval=False, input_excitation_rank=1,
        independent_droplet_count=None, separate_channel_gains_identifiable=False,
        transaction_started_monotonic=transaction_started,
        transaction_completed_monotonic=transaction_completed, response_not_before=not_before,
        before_source_end=before['periods'][-1]['source_end'],
        after_source_start=after['periods'][0]['source_start'])
