"""Historical log-length response in a declared measurement domain; no pump IO."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import Delaunay

from ..pump_hardware.invariants import STRICT_Q1_Q2_GAP_UL_MIN, q1_is_strictly_above_q2
from ..vision.plug_geometry import equivalent_sphere_diameter_px, plug_length_px_from_equivalent_diameter


def flow_features(q, quadratic: bool) -> np.ndarray:
    q = np.asarray(q, float)
    if q.shape != (2,) or not np.isfinite(q).all() or np.any(q <= 0):
        raise ValueError("Two positive finite flow values required")
    r, s = np.log([q[0]/q[1]/3, q.sum()/90])
    return np.array([r,s,r*r,r*s,s*s] if quadratic else [r,s])


@dataclass(frozen=True)
class MeasurementAnchor:
    q1: float
    q2: float
    length_px: float
    axial_um_per_px: float
    width_um: float
    depth_um: float
    measurement_domain: str
    source: str

    def __post_init__(self):
        if (not all(math.isfinite(x) and x>0 for x in
                (self.q1,self.q2,self.length_px,self.axial_um_per_px,self.width_um,self.depth_um))
                or not self.measurement_domain or not self.source):
            raise ValueError("Positive finite anchor values and explicit domain/source required")
        # Reject insufficient filled volume rather than replacing it with zero.
        self.diameter(self.length_px)

    def diameter(self, length_px: float) -> float:
        return equivalent_sphere_diameter_px(length_px*self.axial_um_per_px,self.depth_um,self.width_um)

    def length_for_target(self, target_um: float) -> float:
        if not math.isfinite(target_um) or target_um <= 0:
            raise ValueError("Positive finite target required")
        return plug_length_px_from_equivalent_diameter(target_um,self.depth_um,self.width_um)/self.axial_um_per_px


class HistoricalResponseAdapter:
    """Conditional prediction and BO hints; deliberately not a deployable calibration.

    An anchor fixes the absolute length offset, not uncertain historical gains,
    phase correctness, physical scale or cross-session transfer. Neither a hull
    nor full input rank proves a stable physical operating region.
    """

    def __init__(self, model: dict, support_points, measurement_domain: str):
        if model.get("output_unit") != "candidate_axial_strip_px" or not measurement_domain:
            raise ValueError("Historical pixel-length model and measurement domain required")
        if type(model.get("quadratic")) is not bool:
            raise ValueError("Explicit quadratic boolean required")
        self.quadratic=model["quadratic"]
        self.coefficients=np.asarray(model["coefficients"],float)
        self.tau=float(model["tau_s"]);self.delay=float(model["delay_s"])
        points=np.unique(np.asarray(support_points,float),axis=0)
        if (self.coefficients.shape != ((5,) if self.quadratic else (2,))
                or not np.isfinite(self.coefficients).all() or not math.isfinite(self.tau)
                or not math.isfinite(self.delay) or self.tau <= 0 or self.delay < 0
                or points.ndim != 2 or points.shape[1] != 2 or len(points)<2
                or not np.isfinite(points).all() or np.any(points<=0)):
            raise ValueError("Invalid model or support points")
        self.points=points;self.domain=measurement_domain
        self.center=points.mean(axis=0);self.scale=np.maximum(np.ptp(points,axis=0),1.)
        normalized=(points-self.center)/self.scale
        _,singular,vectors=np.linalg.svd(normalized,full_matrices=False)
        self.rank=int(np.sum(singular>1e-9));self.axes=vectors[:self.rank].T
        projected=normalized@self.axes
        self.projected=projected
        self.hull=Delaunay(projected) if self.rank==2 else None

    def supports(self, q) -> bool:
        q=np.asarray(q,float)
        if q.shape!=(2,) or not np.isfinite(q).all() or not q1_is_strictly_above_q2(*q):return False
        z=(q-self.center)/self.scale;u=z@self.axes
        if np.linalg.norm(z-u@self.axes.T)>1e-8:return False
        if self.rank==1:return bool(self.projected.min()-1e-8<=u[0]<=self.projected.max()+1e-8)
        return bool(self.hull is not None and self.hull.find_simplex(u,tol=1e-8)>=0)

    def _anchor(self, anchor: MeasurementAnchor):
        if anchor.measurement_domain!=self.domain:
            raise ValueError("Measurement definition/domain mismatch")
        if not self.supports([anchor.q1,anchor.q2]):raise ValueError("Anchor outside supported flow geometry")

    def predict(self, anchor: MeasurementAnchor, q_after, elapsed_s: float | None=None) -> dict[str,Any]:
        self._anchor(anchor)
        if not self.supports(q_after):raise ValueError("Requested flows outside supported flow geometry")
        if elapsed_s is not None and (not math.isfinite(elapsed_s) or elapsed_s<0):
            raise ValueError("Invalid elapsed time")
        gain=1. if elapsed_s is None else -math.expm1(-max(0.,elapsed_s-self.delay)/self.tau)
        delta=flow_features(q_after,self.quadratic)-flow_features([anchor.q1,anchor.q2],self.quadratic)
        length=float(anchor.length_px*np.exp(gain*(delta@self.coefficients)))
        return dict(predicted_length_px=length,conditional_diameter_um=anchor.diameter(length),
            elapsed_s=elapsed_s,measurement_domain=self.domain,physical_scale_verified=False,
            cross_session_transfer_validated=False,control_authorized=False)

    def local_mapping(self, anchor: MeasurementAnchor) -> dict:
        self._anchor(anchor)
        q=np.array([anchor.q1,anchor.q2]);r,s=flow_features(q,False)
        c=np.pad(self.coefficients,(0,5-len(self.coefficients)))
        dr=c[0]+2*c[2]*r+c[3]*s;ds=c[1]+c[3]*r+2*c[4]*s
        log_length=np.array([dr,-dr])+ds*q/q.sum()
        length=anchor.length_px*anchor.axial_um_per_px
        correction=length/(3*(length-anchor.width_um/3))
        return dict(q1_log_diameter_sensitivity=float(correction*log_length[0]),
            q2_log_diameter_sensitivity=float(correction*log_length[1]),
            baseline_conditional_diameter_um=anchor.diameter(anchor.length_px),
            baseline_q1=anchor.q1,baseline_q2=anchor.q2,tau_s=self.tau,delay_s=self.delay,
            timing_source='retrospective_binned_candidate_fit',delay_is_measured_device_response=False,
            cap_correction_factor=correction,source='historical_log_length_with_declared_anchor',
            schema='historical-local-mpc-candidate-v1',validated_for_mpc=False,control_authorized=False)

    def suggest_target(self, anchor: MeasurementAnchor, target_um: float) -> dict:
        self._anchor(anchor);target_length=anchor.length_for_target(target_um)
        baseline=flow_features([anchor.q1,anchor.q2],self.quadratic)
        desired=math.log(target_length/anchor.length_px)
        # Convex combinations keep suggestions inside measured input geometry.
        # This is geometric support only, not a certified continuous safe set.
        def objective(w):
            q=w@self.points
            residual=(flow_features(q,self.quadratic)-baseline)@self.coefficients-desired
            return float(residual*residual+1e-9*np.sum(((q-[anchor.q1,anchor.q2])/self.scale)**2))
        vertices=np.eye(len(self.points))
        starts=[np.full(len(self.points),1/len(self.points)),
                vertices[np.argmin(np.linalg.norm((self.points-[anchor.q1,anchor.q2])/self.scale,axis=1))],
                min(vertices,key=objective)]
        trials=[minimize(objective,start,method='SLSQP',bounds=[(0.,1.)]*len(self.points),
            constraints=[dict(type='eq',fun=lambda w:w.sum()-1),
            dict(type='ineq',fun=lambda w:float((w@self.points)[0]-(w@self.points)[1]-STRICT_Q1_Q2_GAP_UL_MIN))],
            options=dict(maxiter=300,ftol=1e-12)) for start in starts]
        successful=[r for r in trials if r.success and self.supports(r.x@self.points)]
        if not successful:raise ValueError("Workpoint hint optimisation failed")
        fitted=min(successful,key=lambda r:r.fun)
        q=fitted.x@self.points;result=self.predict(anchor,q)
        return dict(target_um=target_um,q1=float(q[0]),q2=float(q[1]),
            predicted_conditional_diameter_um=result['conditional_diameter_um'],
            model_residual_um=float(result['conditional_diameter_um']-target_um),
            within_one_um_model_residual=abs(result['conditional_diameter_um']-target_um)<=1.,
            global_optimality_proven=False,
            execute=False,control_authorized=False,stable_generation_verified=False)
