"""Invert a frozen chip model with ordered accuracy, move-count and ratio goals."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from scipy.optimize import brentq, minimize, minimize_scalar, LinearConstraint
from scipy.spatial import ConvexHull

from .controlled_dynamics import _basis
from .recorded_experts import FlowCoverage
from . import differentiated_dynamics as dd


PRIVATE_GOAL_PRIORITIES = ('target_center', 'nominal_move_count', 'q1_over_q2')


def steady_prediction(model: dict, history, flows, *, offset_log: float = 0.) -> dict:
    """Exact stable-block limit, using the same absolute-flow features as dd.

    Runtime histories start at a measured baseline with no earlier commands.
    A steady fit alone does not establish a dynamic or physical qualification.
    """
    if history.baseline_end_s != 0.:
        raise ValueError('Private goal inversion needs a zero-relative-time measured baseline')
    flows = np.asarray(flows,float)
    if flows.shape!=(2,) or not np.isfinite(flows).all() or np.any(flows<=0):
        raise ValueError('Two finite positive private flows required')
    candidate = model['candidates'][model['selected_index']]
    quadratic = candidate['spec']['quadratic']
    delta = _basis(np.log(np.asarray(flows)/[60.,20.]), quadratic) - _basis(
        np.log(np.asarray(history.initial_flow)/[60.,20.]), quadratic)
    blocks = len(candidate.get('basis_taus') or [candidate['spec']['tau_s']])
    feature = np.tile(delta, blocks)
    covariance = np.asarray(candidate['covariance'])
    std = math.sqrt(max(0., float(feature@covariance@feature)))
    directions = np.asarray(model['excited_directions'])
    direction = np.log(np.asarray(flows)/history.initial_flow)
    identified = np.linalg.norm(feature-feature@np.asarray(candidate['feature_projector'])) <= 1e-7*(1+np.linalg.norm(feature))
    supported = (FlowCoverage(model['private_support_flows']).supports(flows)
        and np.linalg.norm(direction-direction@np.linalg.pinv(directions)@directions) <= 1e-7
        and identified and std <= model['maximum_parameter_std_log'])
    value = math.log(history.baseline_px)+float(feature@candidate['mean'])+offset_log
    return dict(log_length=value, parameter_std_log=std, supported=bool(supported))


def _domain_constraints(domain):
    return (np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.],[1.,1.],[-1.,1.]]),
        np.array([domain.q1_max,-domain.q1_min,domain.q2_max,-domain.q2_min,
                  domain.total_max,-domain.minimum_gap]))


def _line_interval(start, end, matrix, bounds):
    lo, hi = 0., 1.
    for row, bound in zip(matrix, bounds):
        slope, remaining = float(row@(end-start)), float(bound-row@start)
        if abs(slope) < 1e-12:
            if remaining < -1e-8:
                return None
        elif slope > 0:
            hi = min(hi, remaining/slope)
        else:
            lo = max(lo, remaining/slope)
    return (max(0.,lo),min(1.,hi)) if lo <= hi+1e-10 else None


def plan_goal(model: dict, validation: dict, history, target_length: float, current,
              domain, *, offset_log: float = 0., length_interval: tuple[float,float] | None = None,
              encode: Callable | None = None) -> dict:
    """Find supported target roots; never trade target error for flow efficiency."""
    dd._check(model, history)
    if (validation.get('model_version') != model['version'] or validation.get('passed') is not True
            or not validation.get('changed_sessions')
            or history.source_session in validation.get('validation_sessions', [])
            or not math.isfinite(target_length) or target_length <= 0 or not math.isfinite(offset_log)
            or not domain.contains(current)):
        raise ValueError('Frozen private validation, target and supported current input required')
    prepared = dd._prediction_parameters(model)
    candidate = prepared['candidate']
    size = 5 if candidate['spec']['quadratic'] else 2
    coefficients = np.asarray(candidate['mean']).reshape(-1,size).sum(axis=0)
    origin = _basis(np.log(np.asarray(history.initial_flow)/[60.,20.]), candidate['spec']['quadratic'])
    desired = math.log(target_length/history.baseline_px)-offset_log

    def error(flow):
        values = _basis(np.log(np.asarray(flow)/[60.,20.]), candidate['spec']['quadratic'])
        return (values-origin)@coefficients-desired

    def gradient(flow):
        x,y = np.log(np.asarray(flow)/[60.,20.])
        a,b,c,d,e = np.pad(coefficients,(0,5-len(coefficients)))
        return np.array([(a+2*c*x+d*y)/flow[0],(b+d*x+2*e*y)/flow[1]])

    points = np.asarray(model['private_support_flows'])
    coverage = FlowCoverage(points)
    matrix,bounds = _domain_constraints(domain)
    segments = []
    if coverage.rank == 1:
        projection = (coverage.points-coverage.center)@coverage.axis
        start = coverage.center+projection.min()*coverage.axis
        end = coverage.center+projection.max()*coverage.axis
        interval = _line_interval(start,end,matrix,bounds)
        if interval is not None:
            segments.append((start+interval[0]*(end-start),start+interval[1]*(end-start)))
    elif coverage.rank == 2:
        hull = ConvexHull(points).equations
        matrix,bounds = np.vstack((matrix,hull[:,:2])),np.r_[bounds,-hull[:,2]]
        vertices = []
        for i in range(len(bounds)):
            for j in range(i):
                pair = matrix[[i,j]]
                if abs(np.linalg.det(pair)) < 1e-10:
                    continue
                q = np.linalg.solve(pair,bounds[[i,j]])
                if np.all(matrix@q <= bounds+1e-7):
                    vertices.append(q)
        if vertices:
            vertices = np.unique(np.round(vertices,10),axis=0)
            center = vertices.mean(axis=0)
            vertices = vertices[np.argsort(np.arctan2(vertices[:,1]-center[1],vertices[:,0]-center[0]))]
            segments.extend(zip(vertices,np.roll(vertices,-1,axis=0)))
            for q1 in np.linspace(vertices[:,0].min(),vertices[:,0].max(),17):
                start,end = np.array([q1,vertices[:,1].min()]),np.array([q1,vertices[:,1].max()])
                interval = _line_interval(start,end,matrix,bounds)
                if interval is not None:
                    segments.append((start+interval[0]*(end-start),start+interval[1]*(end-start)))
    roots = []
    boundary_candidates = []
    for start,end in segments:
        boundary_candidates.extend([start,end])
        fractions = np.linspace(0.,1.,65)
        values = np.asarray(error(start+fractions[:,None]*(end-start)))
        if np.max(abs(values)) < 1e-8:
            delta = end-start
            nearest = float(np.clip((np.asarray(current)-start)@delta/max(delta@delta,1e-20),0.,1.))
            roots.extend([start,end,start+nearest*delta])
            continue
        for index in range(len(values)):
            if abs(values[index]) < 1e-9:
                roots.append(start+fractions[index]*(end-start))
            if index and values[index-1]*values[index] < 0:
                fraction = brentq(lambda t:float(error(start+t*(end-start))),fractions[index-1],fractions[index],xtol=1e-12)
                roots.append(start+fraction*(end-start))
            if 0 < index < len(values)-1 and abs(values[index]) <= min(abs(values[index-1]),abs(values[index+1])):
                fit = minimize_scalar(lambda t:float(error(start+t*(end-start)))**2,
                    bounds=(fractions[index-1],fractions[index+1]),method='bounded',options={'xatol':1e-12})
                if fit.success and abs(error(start+fit.x*(end-start))) < 1e-8:
                    roots.append(start+fit.x*(end-start))
                if fit.success:
                    boundary_candidates.append(start+fit.x*(end-start))
    if abs(error(np.asarray(current))) < 1e-8:
        roots.append(np.asarray(current))
    vd = np.asarray(validation.get('validated_directions', []))
    def supported(flow):
        flow = np.asarray(flow,float)
        if flow.shape!=(2,) or not domain.contains(flow):
            return False
        direction = np.log(np.asarray(flow)/history.initial_flow)
        return (domain.contains(flow)
            and vd.size and np.linalg.norm(direction-direction@np.linalg.pinv(vd)@vd) <= 1e-7
            and steady_prediction(model,history,flow,offset_log=offset_log)['supported'])
    roots = [q for q in roots if supported(q)]
    exact_center = bool(roots)
    if not roots and length_interval is not None:
        lower,upper = length_interval
        if not 0 < lower <= target_length <= upper:
            raise ValueError('Positive target interval containing the preset center required')
        nearby = [q for q in boundary_candidates if supported(q)
                  and math.log(lower/target_length) <= error(q) <= math.log(upper/target_length)]
        if nearby:
            best_error = min(abs(error(q)) for q in nearby)
            roots = [q for q in nearby if abs(error(q)) <= best_error+1e-8]
    if not roots:
        return dict(status='no_supported_target_root',goal=None,model_version=model['version'],execute=False)
    steps = lambda q:max(0,math.ceil(float(np.max(abs(q-current)))/domain.max_step-1e-7))
    best_roots = list(roots)
    if coverage.rank == 2 and exact_center:
        # A sparse contour grid can miss roots inside the smallest move box.
        # Refine distance to the acknowledged input before optimizing the ratio.
        distance = lambda q: float(np.max(abs(q-current)))
        nearest = min(roots,key=distance)
        if steps(nearest)>1:
            flow_and_move = np.column_stack((matrix,np.zeros(len(bounds))))
            move_box = np.array([[1.,0.,-1.],[-1.,0.,-1.],[0.,1.,-1.],[0.,-1.,-1.]])
            move_limits = [current[0],-current[0],current[1],-current[1]]
            nearest_fit = minimize(lambda point:point[2],np.r_[nearest,distance(nearest)],
                jac=lambda point:np.array([0.,0.,1.]),method='SLSQP',
                bounds=[*zip(domain.lower,domain.upper),(0.,None)],
                constraints=[LinearConstraint(np.vstack((flow_and_move,move_box)),-np.inf,np.r_[bounds,move_limits]),
                    dict(type='eq',fun=lambda point:float(error(point[:2])),
                         jac=lambda point:np.r_[gradient(point[:2]),0.])],
                options={'maxiter':60,'ftol':1e-12})
            if nearest_fit.success and supported(nearest_fit.x[:2]) and abs(error(nearest_fit.x[:2]))<1e-8:
                best_roots.append(nearest_fit.x[:2])
        minimum_moves = min(map(steps,best_roots))
        step_span = minimum_moves*domain.max_step
        lower,upper = np.maximum(domain.lower,np.asarray(current)-step_span),np.minimum(domain.upper,np.asarray(current)+step_span)
        same_moves = [q for q in best_roots if minimum_moves and steps(q)==minimum_moves
                      and np.all(q>=lower-1e-8) and np.all(q<=upper+1e-8)]
        for seed in sorted(same_moves,key=lambda q:q[0]/q[1])[:5]:
            fitted = minimize(lambda q:q[0]/q[1],seed,
                jac=lambda q:np.array([1/q[1],-q[0]/q[1]**2]),method='SLSQP',
                bounds=list(zip(lower,upper)),
                constraints=[LinearConstraint(matrix,-np.inf,bounds),
                    dict(type='eq',fun=lambda q:float(error(q)),jac=gradient)],
                options={'maxiter':60,'ftol':1e-12})
            if fitted.success and supported(fitted.x) and steps(fitted.x)==minimum_moves and abs(error(fitted.x))<1e-8:
                best_roots.append(fitted.x)
    if encode is not None:
        encoded = [np.asarray(encode(q),float) for q in best_roots]
        encoded = [q for q in encoded if supported(q) and (length_interval is None and abs(error(q))<1e-7
            or length_interval is not None and math.log(length_interval[0]/target_length)<=error(q)<=math.log(length_interval[1]/target_length))]
        if not encoded:
            return dict(status='no_encoded_target_within_band',goal=None,model_version=model['version'],execute=False)
        closest = min(abs(error(q)) for q in encoded)
        best_roots = [q for q in encoded if abs(error(q))<=closest+1e-8]
        exact_center = closest<1e-7
    minimum_moves = min(map(steps,best_roots))
    chosen = min((q for q in best_roots if steps(q)==minimum_moves),
                 key=lambda q:(q[0]/q[1],float(np.linalg.norm(q-current))))
    prediction = steady_prediction(model,history,chosen,offset_log=offset_log)
    return dict(status='supported_nominal_target',goal=chosen.tolist(),
        predicted_length_px=math.exp(prediction['log_length']),
        nominal_minimum_moves=steps(chosen),q1_over_q2=float(chosen[0]/chosen[1]),
        model_parameter_std_log=prediction['parameter_std_log'],model_version=model['version'],
        priorities=list(PRIVATE_GOAL_PRIORITIES),
        root_candidates=len(roots),search_scope='supported private contours with bounded local ratio refinement',
        target_center_exact=exact_center,
        execute=False,physical_precision_verified=False)
