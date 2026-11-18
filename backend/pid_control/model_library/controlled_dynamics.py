"""Stable block-oriented response models and capture-disjoint private calibration.

RC denotes an effective setting-to-observation lag, not independently identified
hydraulic resistance/compliance or measured chip-end flow. Hammerstein/Wiener
blocks borrow the structure of dynamical-operator networks; this is not a full
dynoNet or SUBNET reproduction.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import math

import numpy as np

from .neural_prior import GaussianBelief
from .recorded_experts import FlowCoverage
from .trajectory_learning import RecordedSequence

_NODES,_WEIGHTS=np.polynomial.legendre.leggauss(5)


@dataclass(frozen=True)
class DynamicsSpec:
    placement: str = 'hammerstein'
    tau_s: float = 30.
    delay_s: float = 0.
    order: int = 1
    quadratic: bool = False

    def __post_init__(self) -> None:
        if (self.placement not in {'hammerstein','wiener'} or not math.isfinite(self.tau_s)
                or not 1<=self.tau_s<=600 or not math.isfinite(self.delay_s) or not 0<=self.delay_s<=60
                or type(self.order) is not int or self.order not in (1,2) or type(self.quadratic) is not bool):
            raise ValueError('bounded stable block-oriented dynamics required')


def isolated_step(sequence: RecordedSequence) -> bool:
    return (sequence.baseline_end_s==0. and len(sequence.inputs)==1
            and sequence.inputs[0]['at_s']==0. and sequence.inputs[0].get('kind')=='isolated_recorded_step')


def _basis(values: np.ndarray, quadratic: bool) -> np.ndarray:
    values=np.asarray(values,float)
    return np.concatenate((values,values[...,0:1]**2,values[...,0:1]*values[...,1:2],values[...,1:2]**2),axis=-1) if quadratic else values


def dynamic_features(sequence: RecordedSequence, end_s: float, spec: DynamicsSpec,
                     *, known_through_s: float = 0.) -> np.ndarray:
    if not isolated_step(sequence) or not math.isfinite(end_s) or end_s<10 or not math.isfinite(known_through_s):
        raise ValueError('registered isolated step and finite completed window required')
    nodes,weights=_NODES,_WEIGHTS
    stamps=end_s-5.+5.*nodes
    size=5 if spec.quadratic else 2
    values=np.zeros((len(nodes),size if spec.placement=='hammerstein' else 2))
    previous=np.zeros(2)
    for event in sequence.inputs:
        if event['at_s']>known_through_s:
            break
        current=np.log(np.asarray(event['flow'])/sequence.initial_flow)
        age=np.maximum(stamps-event['at_s']-spec.delay_s,0.)/spec.tau_s
        response=-np.expm1(-age) if spec.order==1 else 1-(1+age)*np.exp(-age)
        delta=_basis(current,spec.quadratic)-_basis(previous,spec.quadratic) if spec.placement=='hammerstein' else current-previous
        values+=response[:,None]*delta
        previous=current
    if spec.placement=='wiener':
        values=_basis(values,spec.quadratic)
    return values.T @ weights/2.


def _arrays(sequence: RecordedSequence,spec: DynamicsSpec,limit_s: float=math.inf):
    indices=[i for i,t in enumerate(sequence.end_times_s) if t<=limit_s and sequence.lengths_px[i] is not None]
    x=np.asarray([dynamic_features(sequence,sequence.end_times_s[i],spec) for i in indices])
    y=np.asarray([math.log(sequence.lengths_px[i]/sequence.baseline_px) for i in indices])
    return x.reshape(-1,5 if spec.quadratic else 2),y


def fit_dynamic_prior(sequences: list[RecordedSequence],spec: DynamicsSpec,*,ridge: float=1.,noise: float=.02) -> dict:
    if (not sequences or any(not isolated_step(s) for s in sequences)
            or len({s.source_session for s in sequences})!=len(sequences)
            or len({(s.measurement_domain,s.quality_scope) for s in sequences})!=1
            or not math.isfinite(ridge) or ridge<=0 or not math.isfinite(noise) or noise<=0):
        raise ValueError('unique admitted isolated captures in one measurement definition required')
    size=5 if spec.quadratic else 2
    precision=np.eye(size)*ridge
    natural=np.zeros(size)
    counts=Counter(s.chip_group for s in sequences)
    per_chip={}
    for sequence in sequences:
        x,y=_arrays(sequence,spec)
        if len(y)<4:
            raise ValueError('four observed step windows required')
        weight=1/(len(y)*counts[sequence.chip_group]*noise**2)
        precision+=weight*x.T @ x
        natural+=weight*x.T @ y
        if sequence.chip_group not in per_chip:
            per_chip[sequence.chip_group]=[np.eye(size)*ridge,np.zeros(size)]
        per_chip[sequence.chip_group][0]+=weight*x.T @ x
        per_chip[sequence.chip_group][1]+=weight*x.T @ y
    covariance=np.linalg.inv(precision)
    mean=covariance @ natural
    chip_means=np.asarray([np.linalg.solve(a,b) for a,b in per_chip.values()])
    between=np.cov(chip_means,rowvar=False) if len(chip_means)>1 else np.zeros((size,size))
    covariance=covariance+between+np.eye(size)*.05**2
    points=[q for s in sequences for q in [s.initial_flow,s.inputs[0]['flow']]]
    return dict(schema='recorded-controlled-prior-v1',spec=asdict(spec),mean=mean.tolist(),covariance=covariance.tolist(),
        noise_variance=noise**2,training_sequences=[s.sequence_id for s in sequences],
        training_sessions=[s.source_session for s in sequences],training_chips=sorted(counts),
        measurement_domain=sequences[0].measurement_domain,quality_scope=sequences[0].quality_scope,
        support_flows=np.unique(np.asarray(points),axis=0).tolist(),equal_chip_and_capture_weight=True,
        hydraulic_resistance_and_compliance_separately_identified=False,
        physical_flow_measured=False,physical_size_validated=False,control_authorized=False)


def calibrate_private(prior: dict,calibration: list[RecordedSequence],*,seconds: float=60.) -> dict:
    if not math.isfinite(seconds) or not 10<=seconds<=300:
        raise ValueError('bounded observed private experiment prefix required')
    if calibration and (len({s.chip_group for s in calibration})!=1
            or len({s.source_session for s in calibration})!=len(calibration)):
        raise ValueError('distinct calibration captures from one private chip required')
    spec=DynamicsSpec(**prior['spec'])
    belief=GaussianBelief(prior['mean'],prior['covariance'],prior['noise_variance'])
    loss,used=0.,0
    directions=[]
    points=[]
    for sequence in calibration:
        if (sequence.chip_group in prior['training_chips'] or sequence.sequence_id in prior['training_sequences']
                or sequence.source_session in prior['training_sessions']
                or sequence.measurement_domain!=prior['measurement_domain'] or sequence.quality_scope!=prior['quality_scope']):
            raise ValueError('private calibration leaked or has incompatible measurement definition')
        x,y=_arrays(sequence,spec,seconds)
        if len(y)<3:
            raise ValueError('three completed private windows required')
        residual=x @ belief.mean-y
        loss+=float(np.mean(residual**2))
        for xx,yy in zip(x,y):
            belief.observe(xx,float(yy),weight=1/len(y))
        used+=len(y)
        directions.append(np.log(np.asarray(sequence.inputs[0]['flow'])/sequence.initial_flow).tolist())
        points.extend([sequence.initial_flow,sequence.inputs[0]['flow']])
    return dict(schema='recorded-controlled-private-v1',prior=prior,mean=belief.mean.tolist(),
        covariance=belief.covariance.tolist(),calibration_sequences=[s.sequence_id for s in calibration],
        calibration_sessions=[s.source_session for s in calibration],
        private_chip=calibration[0].chip_group if calibration else None,observed_prefix_s=seconds,
        observed_windows=used,information_weight=belief.information_weight,
        calibration_preupdate_rmse=math.sqrt(loss/len(calibration)) if calibration else None,
        excited_directions=directions,private_support_flows=np.unique(points,axis=0).tolist() if points else [],
        physical_state_carried_between_captures=False,control_authorized=False)


def predict_private(state: dict,query: RecordedSequence,end_s: float) -> dict:
    prior=state['prior']
    if (query.chip_group in prior['training_chips'] or query.sequence_id in prior['training_sequences']
            or query.source_session in prior['training_sessions'] or query.sequence_id in state['calibration_sequences']
            or query.source_session in state['calibration_sessions']
            or state['private_chip'] is not None and query.chip_group!=state['private_chip']
            or query.measurement_domain!=prior['measurement_domain'] or query.quality_scope!=prior['quality_scope']):
        raise ValueError('entire query capture must be absent from shared fit and private calibration')
    x=dynamic_features(query,end_s,DynamicsSpec(**prior['spec']))
    mean=float(x @ np.asarray(state['mean']))
    variance=float(x @ np.asarray(state['covariance']) @ x)
    inputs=[query.initial_flow,query.inputs[0]['flow']]
    shared_covered=all(FlowCoverage(prior['support_flows']).supports(q) for q in inputs)
    private_covered=bool(state['private_support_flows']) and all(FlowCoverage(state['private_support_flows']).supports(q) for q in inputs)
    vector=np.log(np.asarray(query.inputs[0]['flow'])/query.initial_flow)
    directions=np.asarray(state['excited_directions'])
    residual=vector if not len(directions) else vector-vector @ np.linalg.pinv(directions) @ directions
    direction_supported=bool(len(directions) and np.linalg.norm(residual)<1e-7*(1+np.linalg.norm(vector)))
    return dict(prediction_log_ratio=mean,predictive_parameter_std=math.sqrt(max(variance,0.)),
        shared_input_supported=shared_covered,private_input_supported=private_covered,
        private_direction_supported=direction_supported,model_supported=shared_covered and private_covered and direction_supported,
        response_sign='positive' if mean>2*math.sqrt(max(variance,0.)) else 'negative' if mean< -2*math.sqrt(max(variance,0.)) else 'unresolved',
        confidence_calibrated=False,query_post_step_observations=0,control_authorized=False)


def candidate_specs() -> list[DynamicsSpec]:
    # Linear Wiener/Hammerstein forms coincide, so include them only once.
    return [DynamicsSpec(placement,tau,delay,order,quad) for quad in (False,True)
        for placement in (('hammerstein','wiener') if quad else ('hammerstein',))
        for tau in (10.,30.,90.) for delay in (0.,10.) for order in (1,2)]
