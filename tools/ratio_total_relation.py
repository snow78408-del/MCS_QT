"""Offline, window-conditioned ratio/total-flow relation; no hardware or MPC writes."""
from __future__ import annotations

import numpy as np


def flow_features(flow: list[float]) -> np.ndarray:
    q = np.asarray(flow,dtype=float)
    if q.shape != (2,) or not np.isfinite(q).all() or np.any(q<=0):
        raise ValueError('Two finite positive flow rates required')
    return np.log([q[0]/q[1],q.sum()])


def design(before: list, after: list, family: str) -> np.ndarray:
    x = flow_features(after)-flow_features(before)
    if family == 'constant': return np.zeros(0)
    if family == 'ratio': return x[:1]
    if family == 'total': return x[1:]
    if family == 'ratio_total': return x
    raise ValueError('Unknown model family')


def fit_pairs(rows: list[dict], family: str = 'ratio_total') -> dict:
    if not rows: raise ValueError('No training pairs')
    x = np.array([design(r['qbefore'],r['qafter'],family) for r in rows])
    lengths = np.array([[r['before'],r['after']] for r in rows],float)
    if not np.isfinite(lengths).all() or np.any(lengths<=0):
        raise ValueError('Positive finite measured lengths required')
    y = np.log(lengths[:,1]/lengths[:,0])
    dates = [r['date'] for r in rows]
    weights = np.array([1./dates.count(d) for d in dates])
    coefficient = np.linalg.lstsq(x*np.sqrt(weights[:,None]),y*np.sqrt(weights),rcond=None)[0]
    changes = np.array([np.subtract(r['qafter'],r['qbefore']) for r in rows],float)
    points = np.array([q for r in rows for q in (r['qbefore'],r['qafter'])],float)
    return dict(family=family,coefficients=coefficient.tolist(),
                feature_rank=int(np.linalg.matrix_rank(x)) if x.size else 0,
                physical_input_rank=int(np.linalg.matrix_rank(changes)),
                condition_number=float(np.linalg.cond(x)) if x.size and np.linalg.matrix_rank(x)==x.shape[1] else None,
                input_changes=changes.tolist(),flow_min=points.min(axis=0).tolist(),
                flow_max=points.max(axis=0).tolist(),training_ids=[r['id'] for r in rows],
                observed_transitions=[[r['qbefore'],r['qafter']] for r in rows],
                weighting='equal total weight per date; dates are proxy domains',
                output_unit='candidate_axial_strip_px',physical_diameter_um=None,
                control_authorized=False,measurement_accepted=False)


def predict_pair(model: dict, before: list, after: list, length_before: float) -> dict:
    if not np.isfinite(length_before) or length_before<=0:
        raise ValueError('Positive measured baseline length required')
    x = design(before,after,model['family'])
    delta = np.subtract(after,before)
    span = np.asarray(model['input_changes'],float).T
    projected = span@np.linalg.lstsq(span,delta,rcond=None)[0]
    supported = bool(np.linalg.norm(delta-projected)<1e-7)
    q = np.array([before,after],float)
    outside = bool(np.any(q<model['flow_min']) or np.any(q>model['flow_max']))
    value = float(length_before*np.exp(x@model['coefficients']))
    observed = any(np.allclose(q,transition,atol=1e-8,rtol=0)
                   for transition in model['observed_transitions'])
    return dict(length_px=value if supported else None,input_direction_supported=supported,
                outside_flow_bounds=outside,conditional_on_measured_baseline=True,
                transition_observed=observed,
                simultaneous_change_unvalidated=bool(np.all(abs(delta)>1e-8) and not observed),
                requires_same_measurement_definition=True,
                physical_diameter_um=None,control_authorized=False)


def fit_absolute(rows: list[dict]) -> dict:
    x = np.array([np.r_[1.,flow_features(r['q'])-np.log([3.,90.])] for r in rows])
    y = np.array([r['length'] for r in rows],float)
    if not len(rows) or not np.isfinite(y).all() or np.any(y<=0):
        raise ValueError('Positive observed lengths required')
    if np.linalg.matrix_rank(x)<3:
        raise ValueError('Absolute two-input law requires a full-rank design')
    beta = np.linalg.lstsq(x,np.log(y),rcond=None)[0]
    return dict(reference_flow=[67.5,22.5],reference_length_px=float(np.exp(beta[0])),
                a=float(beta[1]),b=float(beta[2]),rank=int(np.linalg.matrix_rank(x)),
                flow_min=np.min([r['q'] for r in rows],axis=0).tolist(),
                flow_max=np.max([r['q'] for r in rows],axis=0).tolist(),
                training_ids=[r['id'] for r in rows],domain='20261030_first_six_original_view',
                physical_diameter_um=None,control_authorized=False)


def predict_absolute(model: dict, flow: list, *, domain: str) -> dict:
    if domain!=model['domain']: raise ValueError('Unknown imaging domain; recalibration required')
    x = flow_features(flow)-np.log([3.,90.])
    outside = bool(np.any(np.asarray(flow)<model['flow_min']) or np.any(np.asarray(flow)>model['flow_max']))
    return dict(length_px=float(model['reference_length_px']*np.exp(x@[model['a'],model['b']])),
                outside_flow_bounds=outside,physical_diameter_um=None,control_authorized=False)
