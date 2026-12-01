"""Absolute-workpoint dynamics with private identification and capture validation.

The shared framework supplies candidate dynamics structures. The current chip
supplies the fitted response and the independently observed domain.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
import math

import numpy as np

from .chip_specialization import _cohort, verify_model_version
from .controlled_dynamics import DynamicsSpec, _basis
from .models import digest, valid_flows
from .neural_prior import GaussianBelief
from .recorded_experts import FlowCoverage
from .trajectory_learning import RecordedSequence

SHARED_SCHEMA = "shared-chip-dynamic-framework-v2"
PRIVATE_SCHEMA = "specialized-chip-dynamic-model-v2"
PRIVATE_PARAMETER_SOURCE = "private_calibration_only"
SHARED_ADAPTED_PARAMETER_SOURCE = "historical_prior_adapted_with_private_calibration"
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(5)


@lru_cache(maxsize=50000)
def _feature(initial, events, baseline_end, end_s, known_through_s, spec, window_s):
    anchor = np.log(np.asarray(initial)/[60., 20.])
    def raw(at, duration):
        times = at - duration / 2 + duration / 2 * _NODES
        values = np.zeros((5, 5 if spec.quadratic and spec.placement == "hammerstein" else 2))
        previous = anchor
        for stamp, flow in events:
            if stamp > known_through_s:
                break
            current = np.log(np.asarray(flow)/[60., 20.])
            age = np.maximum(times-stamp-spec.delay_s, 0.)/spec.tau_s
            response = -np.expm1(-age) if spec.order == 1 else 1-(1+age)*np.exp(-age)
            delta = (_basis(current, spec.quadratic)-_basis(previous, spec.quadratic)
                     if spec.placement == "hammerstein" else current-previous)
            values += response[:, None]*delta
            previous = current
        if spec.placement == "wiener":
            values = _basis(values+anchor, spec.quadratic)-_basis(anchor, spec.quadratic)
        return values.T @ _WEIGHTS/2
    result = raw(end_s, window_s)-raw(baseline_end, 10.)
    result.setflags(write=False)
    return result


def features(sequence: RecordedSequence, end_s: float, spec: DynamicsSpec, *, known_through_s: float,
             window_s: float = 10.):
    if (isinstance(window_s, bool) or not isinstance(window_s, (int, float))
            or not math.isfinite(window_s) or not 0 < window_s <= 10.
            or not math.isfinite(end_s) or end_s < window_s or not math.isfinite(known_through_s)
            or known_through_s < sequence.baseline_end_s):
        raise ValueError("completed output window and known input cutoff required")
    events = tuple((float(e["at_s"]), tuple(e["flow"])) for e in sequence.inputs)
    return _feature(tuple(sequence.initial_flow), events, sequence.baseline_end_s, end_s, known_through_s, spec, window_s)


def arrays(sequence, spec, through=math.inf):
    indices = [i for i,t in enumerate(sequence.end_times_s) if sequence.baseline_end_s < t <= through
               and sequence.lengths_px[i] is not None]
    x = np.asarray([features(sequence, sequence.end_times_s[i], spec,
                             known_through_s=sequence.end_times_s[i],
                             window_s=sequence.window_duration_s) for i in indices])
    y = np.asarray([math.log(sequence.lengths_px[i]/sequence.baseline_px) for i in indices])
    return x.reshape(-1, 5 if spec.quadratic else 2), y


def model_features(sequence, end_s, config, *, known_through_s, window_s=10.):
    spec=DynamicsSpec(**config['spec'])
    taus=config.get('basis_taus') or [spec.tau_s]
    return np.concatenate([features(sequence,end_s,replace(spec,tau_s=tau),known_through_s=known_through_s, window_s=window_s)
                           for tau in taus])


def model_arrays(sequence, config, through=math.inf):
    indices=[i for i,t in enumerate(sequence.end_times_s) if sequence.baseline_end_s<t<=through
             and sequence.lengths_px[i] is not None]
    size=(5 if config['spec']['quadratic'] else 2)*len(config.get('basis_taus') or [config['spec']['tau_s']])
    x=np.asarray([model_features(sequence,sequence.end_times_s[i],config,
                                 known_through_s=sequence.end_times_s[i],
                                 window_s=sequence.window_duration_s) for i in indices])
    y=np.asarray([math.log(sequence.lengths_px[i]/sequence.baseline_px) for i in indices])
    return x.reshape(-1,size),y


def _fit_shared(records, config):
    size = (5 if config['spec']['quadratic'] else 2)*len(config.get('basis_taus') or [config['spec']['tau_s']])
    counts = Counter(s.chip_group for s in records)
    precision, natural = np.eye(size), np.zeros(size)
    individual = {c: [np.eye(size), np.zeros(size)] for c in counts}
    for s in records:
        x,y = model_arrays(s, config)
        if len(y) < 4:
            raise ValueError("four valid completed windows per shared capture required")
        w = 1/(len(y)*counts[s.chip_group]*.03**2)
        p,n = x.T @ x*w, x.T @ y*w
        precision += p; natural += n
        individual[s.chip_group][0] += p; individual[s.chip_group][1] += n
    covariance = np.linalg.inv(precision)
    means = np.asarray([np.linalg.solve(p,n) for p,n in individual.values()])
    between = np.cov(means, rowvar=False) if len(means)>1 else np.zeros((size,size))
    return dict(**config, mean=(covariance @ natural).tolist(),
                covariance=(covariance+between+np.eye(size)*.05**2).tolist(), noise_variance=.03**2)


def train_framework(records: list[RecordedSequence], specs: list[DynamicsSpec] | None = None, *, feature_configs=None):
    _cohort(records)
    chips = sorted({s.chip_group for s in records})
    if len(chips) < 3:
        raise ValueError("three shared chip tasks required")
    if feature_configs is None:
        explicit=specs is not None
        specs = specs or [DynamicsSpec(tau_s=tau, quadratic=quad) for quad in (False,True) for tau in (1.,3.,10.,30.,90.)]
        feature_configs=[dict(spec=asdict(s),basis_taus=[]) for s in specs]
        if not explicit:
            feature_configs += [dict(spec=asdict(DynamicsSpec(tau_s=taus[0],quadratic=quad)),basis_taus=list(taus))
                                for quad in (False,True) for taus in [(1.,30.),(3.,90.)]]
    if not 1 <= len(feature_configs) <= 36 or len({digest(c) for c in feature_configs}) != len(feature_configs):
        raise ValueError("bounded distinct dynamics candidates required")
    for config in feature_configs:
        spec=DynamicsSpec(**config['spec'])
        for tau in config.get('basis_taus',[]):replace(spec,tau_s=tau)
    models = []
    chip_excluded = {chip: [] for chip in chips}
    for config in feature_configs:
        errors = []
        for chip in chips:
            prior = _fit_shared([s for s in records if s.chip_group != chip], config)
            chip_excluded[chip].append(prior)
            losses = []
            for s in records:
                if s.chip_group == chip:
                    x,y=model_arrays(s,config); losses.append(float(np.mean((x @ prior["mean"]-y)**2)))
            errors.append(float(np.mean(losses)))
        models.append(dict(**_fit_shared(records,config), whole_chip_log_rmse=math.sqrt(float(np.mean(errors)))))
    models.sort(key=lambda m:m["whole_chip_log_rmse"])
    payload = dict(schema=SHARED_SCHEMA, artifact_role="model_generator", requires_private_data=True,
        direct_mpc_supported=False, feature_schema="absolute-log-flow-block-v2", models=models,
        training_chips=chips, training_sessions=[s.source_session for s in records],
        training_ids=[s.sequence_id for s in records], source_versions={s.sequence_id:s.version for s in records},
        training_sequences=[asdict(s) for s in records],
        source_chips={s.sequence_id:s.chip_group for s in records}, source_sessions={s.sequence_id:s.source_session for s in records},
        chip_excluded_models=chip_excluded,
        measurement_domain=records[0].measurement_domain, quality_scope=records[0].quality_scope,
        support_flows=np.unique([q for s in records for q in [s.initial_flow,*[e["flow"] for e in s.inputs]]],axis=0).tolist(),
        physical_size_validated=False,control_authorized=False)
    return dict(**payload,version=digest(payload))


def _structure_prior(config: dict) -> dict:
    spec = config['spec']
    taus = config.get('basis_taus', [])
    size = (5 if spec['quadratic'] else 2) * max(1, len(taus))
    # Retain the engine's existing conservative likelihood scale without
    # importing gain, covariance or noise estimates from other chips.
    return dict(spec=spec, basis_taus=taus, mean=[0.] * size,
                covariance=np.eye(size).tolist(), noise_variance=.03**2)


def structural_transfer(shared: dict, measurement_domain: str, quality_scope: str) -> dict:
    """Reuse dynamic families across optical definitions, without transferring gains.

    Absolute pixel scales/phase extractors are not declared equivalent. The
    target chip must identify its own coefficients and pass its own unchanged
    independent-response requirements. This generator never controls directly.
    """
    legacy = shared.get('schema') == 'shared-chip-dynamic-framework-v1'
    verify_model_version(shared, 'shared-chip-dynamic-framework-v1' if legacy else SHARED_SCHEMA)
    if not measurement_domain or quality_scope not in {
            'registered_candidate','optical_consensus_candidate','reviewed_optical_candidate'}:
        raise ValueError('explicit target measurement definition and quality required')
    if not legacy and (measurement_domain, quality_scope) == (shared['measurement_domain'], shared['quality_scope']):
        return shared
    models = [dict(_structure_prior(source), whole_chip_log_rmse=source['whole_chip_log_rmse'])
              for source in shared['models']]
    payload=dict(schema=SHARED_SCHEMA,artifact_role='model_generator',requires_private_data=True,
        direct_mpc_supported=False,feature_schema='absolute-log-flow-block-v2',models=models,
        measurement_domain=measurement_domain,quality_scope=quality_scope,
        training_chips=[],training_ids=[],training_sessions=[],source_versions={},support_flows=shared['support_flows'],
        transfer_mode='dynamic_structure_only_no_cross_domain_numeric_gains',
        structure_source_version=shared['version'],structure_source_domain=shared['measurement_domain'],
        structure_source_chips=shared['training_chips'],physical_size_validated=False,control_authorized=False)
    return dict(**payload,version=digest(payload))


def _posterior(prior, captures, through, covariance_scale):
    return _fit_observations(prior,[model_arrays(s,prior,through) for s in captures],covariance_scale)


def _fit_observations(prior, datasets, covariance_scale):
    covariance=np.asarray(prior['covariance'])*covariance_scale
    precision=np.linalg.inv(covariance);natural=precision @ prior['mean']
    count=0;information=0.
    # Every label subtracts the same measured baseline. Its error is shared
    # across a capture, not independent frame noise. Half the declared variance
    # is a capture-level offset; total information for a constant regressor is
    # bounded by two observations even for arbitrarily many windows.
    rho=.5
    for x,y in datasets:
        if not len(y):continue
        n=len(y)
        weight=(np.eye(n)-rho/(1-rho+n*rho)*np.ones((n,n)))/(prior['noise_variance']*(1-rho))
        precision+=x.T @ weight @ x;natural+=x.T @ weight @ y
        count+=n;information+=n/(1+(n-1)*rho)
    covariance=np.linalg.inv(precision)
    belief=GaussianBelief(covariance @ natural,covariance,prior['noise_variance'])
    belief.updates=count;belief.information_weight=information
    return belief


def _changed(sequence, through=math.inf):
    previous=np.asarray(sequence.initial_flow)
    for e in sequence.inputs:
        if e["at_s"] > through:
            break
        if np.linalg.norm(np.asarray(e["flow"])-previous)>1e-7:
            return True
        previous=np.asarray(e["flow"])
    return False


def structure_family(candidate):
    """Identify the response form independently of timing and gain values."""
    spec = candidate['spec']
    return digest(dict(order=spec['order'], quadratic=spec['quadratic'],
                       placement=spec['placement'] if spec['quadratic'] else 'linear',
                       response_blocks=max(1, len(candidate.get('basis_taus') or []))))


def _apply_structure_advice(candidates, historical_scores):
    if any(not math.isfinite(value) or value < 0 for value in historical_scores.values()):
        raise ValueError('historical structure losses must be finite and nonnegative')
    private_scores = {}
    for candidate in candidates:
        private_scores.setdefault(structure_family(candidate), candidate['adaptation_score'])
    if len(private_scores) < 2 or not private_scores.keys() <= historical_scores.keys():
        return False

    def normalized(scores):
        lo, hi = min(scores.values()), max(scores.values())
        return {family: (score - lo) / max(hi - lo, .01**2) for family, score in scores.items()}

    local = normalized(private_scores)
    historical = normalized({f: historical_scores[f] for f in private_scores})
    # Stable sorting keeps private model and timing selection within each family.
    candidates.sort(key=lambda c: .75 * local[structure_family(c)] + .25 * historical[structure_family(c)])
    return True


def specialize(shared, calibration, *, through_s=300., use_historical_parameters=False, structure_advice=None):
    if use_historical_parameters and structure_advice:
        raise ValueError('structure advice comparison requires private numerical parameters')
    verify_model_version(shared,SHARED_SCHEMA); _cohort(calibration)
    original_version = shared['version']
    chip = calibration[0].chip_group
    excluded_current_chip = chip in shared['training_chips']
    if excluded_current_chip:
        if chip not in shared.get('chip_excluded_models',{}):
            raise ValueError('rebuild generator with chip-excluded priors before differentiating a previously trained chip')
        owned={uid for uid,value in shared['source_chips'].items() if value==chip}
        shared=dict(shared,models=shared['chip_excluded_models'][chip],
            training_chips=[c for c in shared['training_chips'] if c!=chip],
            training_ids=[uid for uid in shared['training_ids'] if uid not in owned],
            training_sessions=[session for uid,session in shared['source_sessions'].items() if uid not in owned])
    if (not math.isfinite(through_s) or not 30 <= through_s <= 3600
            or len({s.chip_group for s in calibration})!=1
            or calibration[0].chip_group in shared["training_chips"]
            or any(s.source_session in shared["training_sessions"] or s.sequence_id in shared["training_ids"]
                   or (s.measurement_domain,s.quality_scope)!=(shared["measurement_domain"],shared["quality_scope"])
                   for s in calibration)):
        raise ValueError("disjoint private chip and compatible measurements required")
    if any(len(arrays(s,DynamicsSpec(),through_s)[1])<3 for s in calibration):
        raise ValueError("three valid private windows per capture required")
    changed=[s for s in calibration if _changed(s,through_s)]
    if not changed:
        raise ValueError("nonconstant private excitation required")
    historical_parameters = bool(use_historical_parameters and shared.get("training_chips")
                                 and not shared.get("transfer_mode", "").startswith("dynamic_structure_only"))
    directions=np.array([np.log(np.asarray(e["flow"])/s.initial_flow) for s in calibration
                         for e in s.inputs if e["at_s"]<=through_s])
    rank=np.linalg.matrix_rank(directions,tol=1e-8)
    candidates=[]
    for framework_model in shared["models"]:
        prior = framework_model if historical_parameters else _structure_prior(framework_model)
        spec=DynamicsSpec(**prior["spec"])
        x=np.vstack([model_arrays(s,prior,through_s)[0] for s in calibration])
        needed=int(((2 if rank==1 else 5) if spec.quadratic else rank)*len(prior.get('basis_taus') or [spec.tau_s]))
        if np.linalg.matrix_rank(x,tol=1e-8)<needed:
            continue
        # Select regularization using private captures only. Independent
        # validation and query labels never influence this choice.
        for scale in (1.,10.,100.):
            losses=[]
            if len(changed)>=2:
                for held in changed:
                    fit=[s for s in calibration if s.source_session!=held.source_session]
                    belief=_posterior(prior,fit,through_s,scale)
                    xx,yy=model_arrays(held,prior,through_s)
                    losses.append(float(np.mean((xx @ belief.mean-yy)**2)))
            else:
                s=changed[0];xx,yy=model_arrays(s,prior,through_s)
                count=max(1,len(yy)//2)
                belief=_fit_observations(prior,[(xx[:count],yy[:count])],scale)
                losses.append(float(np.mean((xx[count:] @ belief.mean-yy[count:])**2)))
            belief=_posterior(prior,calibration,through_s,scale)
            projector=np.linalg.pinv(x) @ x
            candidates.append(dict(spec=prior["spec"],basis_taus=prior.get('basis_taus',[]),**belief.evidence,covariance_scale=scale,
                adaptation_score=float(np.mean(losses)),feature_projector=projector.tolist(),private_feature_rank=needed))
    if not candidates:
        raise ValueError("no privately identified candidate")
    candidates.sort(key=lambda c:(c['adaptation_score'], c['covariance_scale'],
                                  digest(dict(spec=c['spec'], basis_taus=c['basis_taus']))))
    # Group scoring can move an earlier, privately ranked family only as a whole.
    advice_applied = bool(structure_advice and _apply_structure_advice(candidates, structure_advice['family_losses']))
    payload=dict(schema=PRIVATE_SCHEMA,artifact_role="chip_specific_model",parent_version=shared["version"],
        chip_id=calibration[0].chip_group,measurement_domain=shared["measurement_domain"],quality_scope=shared["quality_scope"],
        feature_schema="absolute-log-flow-block-v2",support_policy="private_identification_and_uncertainty",
        parameter_source=SHARED_ADAPTED_PARAMETER_SOURCE if historical_parameters else PRIVATE_PARAMETER_SOURCE,
        candidates=candidates,selected_index=0,adaptation_ids=[s.sequence_id for s in calibration],
        adaptation_sessions=[s.source_session for s in calibration],source_versions={s.sequence_id:s.version for s in calibration},
        shared_training_chips=shared["training_chips"],shared_training_sessions=shared["training_sessions"],
        shared_support_flows=shared["support_flows"],private_support_flows=np.unique([q for s in calibration for q in
            [s.initial_flow,*[e["flow"] for e in s.inputs if e["at_s"]<=through_s]]],axis=0).tolist(),
        excited_directions=directions.tolist(),observed_through_s=through_s,maximum_parameter_std_log=.03,
        selection="private_capture_leaveout_or_causal_prefix_only",physical_size_validated=False,control_authorized=False)
    payload['likelihood']='Gaussian with shared measured-baseline error, within-capture correlation0.5; not calibrated'
    payload.update(parent_version=original_version,shared_prior_excluded_current_chip=excluded_current_chip,
        transfer_mode=shared.get('transfer_mode','same_measurement_domain'),
        structure_source_version=shared.get('structure_source_version'),
        historical_structure_scores={
            digest(dict(spec=m['spec'], basis_taus=m.get('basis_taus') or [])): m['whole_chip_log_rmse']
            for m in shared['models'] if m.get('whole_chip_log_rmse') is not None
        })
    if historical_parameters:
        payload['historical_source_versions'] = {
            key: shared['source_versions'][key] for key in shared['training_ids']
        }
    if structure_advice is not None:
        payload['local_structure_advice'] = dict(**structure_advice, applied=advice_applied, share=.25)
        if advice_applied:
            payload['selection'] = 'private_fit_with_local_historical_structure_advice'
    result = dict(**payload,version=digest(payload))
    from .private_refinement import refine_private_model
    if historical_parameters:
        # Replacing the selected posterior with a private-only fit here would
        # silently discard the parameter transfer used to choose it.
        return result
    result, review = refine_private_model(result,calibration)
    if 'private_dynamic_refinement' not in result:
        result['private_dynamic_review'] = review
        result.pop('version')
        result['version'] = digest(result)
    return result


def _check(model,query):
    verify_model_version(model,PRIVATE_SCHEMA)
    if (not model["adaptation_ids"] or query.chip_group!=model["chip_id"]
            or query.source_session in [*model["adaptation_sessions"],*model["shared_training_sessions"]]
            or query.sequence_id in model["adaptation_ids"]
            or (query.measurement_domain,query.quality_scope)!=(model["measurement_domain"],model["quality_scope"])):
        raise ValueError("independent capture of the privately differentiated chip required")


def predict(model,query,end_s,*,known_through_s,window_s=None):
    _check(model,query)
    return _predict_checked(model,query,end_s,known_through_s=known_through_s,
                            prepared=_prediction_parameters(model),
                            window_s=query.window_duration_s if window_s is None else window_s)


def _prediction_parameters(model):
    c=model['candidates'][model['selected_index']]
    directions=np.asarray(model['excited_directions'])
    return dict(candidate=c,mean=np.asarray(c['mean']),covariance=np.asarray(c['covariance']),
        private=FlowCoverage(model['private_support_flows']),shared=FlowCoverage(model['shared_support_flows']),
        direction_projector=np.linalg.pinv(directions) @ directions,feature_projector=np.asarray(c['feature_projector']))


def _predict_checked(model,query,end_s,*,known_through_s,prepared,window_s=10.):
    """Only for derived queries after the caller verified the frozen model once."""
    c=prepared['candidate']
    x=model_features(query,end_s,c,known_through_s=known_through_s,window_s=window_s)
    mean=float(x @ prepared['mean']);std=math.sqrt(max(0.,float(x @ prepared['covariance'] @ x)))
    points=[query.initial_flow,*[e["flow"] for e in query.inputs if e["at_s"]<=min(end_s,known_through_s)]]
    private=all(prepared['private'].supports(q) for q in points)
    shared=all(prepared['shared'].supports(q) for q in points)
    direction=True
    for q in points:
        delta=np.log(np.asarray(q)/query.initial_flow)
        direction &= np.linalg.norm(delta-delta @ prepared['direction_projector'])<=1e-7
    identified=np.linalg.norm(x-x @ prepared['feature_projector'])<=1e-7*(1+np.linalg.norm(x))
    details=dict(private_flow_covered=private,private_direction_identified=bool(direction),
        private_features_identified=bool(identified),parameter_uncertainty_accepted=std<=model["maximum_parameter_std_log"],
        shared_prior_in_range=shared)
    supported=all(v for k,v in details.items() if k!='shared_prior_in_range')
    return dict(prediction_log_ratio=mean,predicted_length_px=query.baseline_px*math.exp(np.clip(mean,-20,20)),
        predictive_parameter_std_log=std,model_supported=bool(supported),support_details=details,
        prediction_bounded=abs(mean)<=20,query_outputs_used=0,control_authorized=False)


def validate(model,captures):
    _cohort(captures);rows=[];changed_sessions=[];directions=[]
    for s in captures:
        _check(model,s)
        prepared=_prediction_parameters(model)
        if not _changed(s):continue
        if len(model_arrays(s,model['candidates'][model['selected_index']])[1])<3:
            return dict(model_version=model['version'],validation_sessions=[s.source_session for s in captures],
                changed_sessions=[],passed=False,reason='insufficient_changed_windows',rows=[],control_authorized=False)
        changed_sessions.append(s.source_session)
        directions.extend(np.log(np.asarray(e["flow"])/s.initial_flow).tolist() for e in s.inputs)
        for end,value in zip(s.end_times_s,s.lengths_px):
            if end<=s.baseline_end_s or value is None:continue
            p=_predict_checked(model,s,end,known_through_s=end,prepared=prepared,
                               window_s=s.window_duration_s);truth=math.log(value/s.baseline_px)
            rows.append(dict(session=s.source_session,end_s=end,error=p["prediction_log_ratio"]-truth,
                baseline_error=-truth,supported=p["model_supported"] and p["prediction_bounded"],support_details=p["support_details"]))
    if not rows:
        return dict(model_version=model["version"],validation_sessions=[s.source_session for s in captures],
            changed_sessions=[],passed=False,reason="no_independent_changed_response",rows=[],control_authorized=False)
    avg=lambda key:float(np.mean([np.mean([r[key]**2 for r in rows if r["session"]==session]) for session in changed_sessions]))
    rmse,baseline=math.sqrt(avg("error")),math.sqrt(avg("baseline_error"))
    passed=all(r["supported"] for r in rows) and rmse<.03 and rmse<.95*baseline
    return dict(model_version=model["version"],validation_sessions=[s.source_session for s in captures],
        changed_sessions=changed_sessions,validated_directions=directions,rows=rows,log_rmse=rmse,
        baseline_log_rmse=baseline,passed=passed,reason="changed_response_passed" if passed else "changed_response_failed",
        physical_size_validated=False,control_authorized=False)


def validated_input_direction(validation, sequence, through=math.inf):
    directions=np.asarray(validation.get('validated_directions',[]),float)
    if not validation.get('passed') or not directions.size:return False
    previous=np.asarray(sequence.initial_flow)
    for event in sequence.inputs:
        if event['at_s']>through:break
        delta=np.log(np.asarray(event['flow'])/previous)
        if np.linalg.norm(delta-delta @ np.linalg.pinv(directions) @ directions)>1e-7:return False
        previous=np.asarray(event['flow'])
    return True


def propose(model,validation,history,*,now_s,measured_length_px,target_length_px,candidates,
            max_step_ul_min=5.,horizon_steps=None,window_s=10.,source_end_s=None):
    _check(model,history)
    prepared=_prediction_parameters(model)
    chosen=model['candidates'][model['selected_index']]
    source_end = now_s if source_end_s is None else source_end_s
    if horizon_steps is None:
        taus=chosen.get('basis_taus') or [chosen['spec']['tau_s']]
        horizon_steps=min(30,max(6,math.ceil((chosen['spec']['delay_s']+3*max(taus))/10)))
    if (validation.get("model_version")!=model["version"] or validation.get("passed") is not True
            or not validation.get("changed_sessions") or history.source_session in validation['validation_sessions']
            or not all(not isinstance(v,bool) and math.isfinite(v) and v>0 for v in (now_s,measured_length_px,target_length_px,max_step_ul_min))
            or type(horizon_steps) is not int or not 1<=horizon_steps<=30
            or isinstance(source_end, bool) or not isinstance(source_end, (int, float))
            or not math.isfinite(source_end) or not 0 <= now_s-source_end < 10.
            or not isinstance(candidates,(list,tuple)) or not 1<=len(candidates)<=256):
        raise ValueError("frozen independent changed-response validation and valid MPC context required")
    committed=tuple(e for e in history.inputs if e["at_s"]<=now_s)
    current=committed[-1]['flow'] if committed else history.initial_flow
    current_query=replace(history,inputs=committed)
    start=_predict_checked(model,current_query,now_s,known_through_s=now_s,prepared=prepared,window_s=window_s)
    if not start['model_supported'] or not start['prediction_bounded']:raise ValueError('unsupported current private history')
    offset=math.log(measured_length_px/start['predicted_length_px']);rows=[]
    vd=np.asarray(validation['validated_directions'])
    hold_feature=model_features(current_query,source_end+10*horizon_steps,chosen,known_through_s=now_s,window_s=window_s)
    for action in candidates:
        if (not isinstance(action,(tuple,list)) or len(action)!=2
                or any(isinstance(v,bool) or not isinstance(v,(int,float)) for v in action)
                or not valid_flows(action) or max(action)>5000
                or max(abs(np.asarray(action)-current))>max_step_ul_min):continue
        delta=np.log(np.asarray(action)/current)
        if np.linalg.norm(delta-delta @ np.linalg.pinv(vd) @ vd)>1e-7:continue
        query=replace(current_query,inputs=committed+(dict(at_s=now_s,flow=list(action)),))
        response_feature=model_features(query,source_end+10*horizon_steps,chosen,known_through_s=now_s,window_s=window_s)-hold_feature
        response_mean=float(response_feature @ chosen['mean'])
        response_std=math.sqrt(max(0.,float(response_feature @ np.asarray(chosen['covariance']) @ response_feature)))
        if np.linalg.norm(delta)>1e-10 and abs(response_mean)<=2*response_std:
            continue
        predictions=[_predict_checked(model,query,source_end+10*i,known_through_s=now_s,prepared=prepared,window_s=window_s)
                     for i in range(1,horizon_steps+1)]
        if not all(p['model_supported'] and p['prediction_bounded'] for p in predictions):continue
        errors=[math.log(p['predicted_length_px']/target_length_px)+offset for p in predictions]
        # Normalize movement by the allowed step. Squared raw uL/min made a
        # five-unit move cost more than a useful percent-scale output correction.
        cost=float(np.mean(np.square(errors))+.1*np.mean([p['predictive_parameter_std_log']**2 for p in predictions])
                   +.0001*np.sum(((np.asarray(action)-current)/max_step_ul_min)**2))
        rows.append(dict(flow=list(action),objective=cost,predicted_lengths_px=[p['predicted_length_px']*math.exp(offset) for p in predictions]))
    selected=min(rows,key=lambda p:p['objective']) if rows else None
    return dict(schema='differentiated-chip-mpc-proposal-v2',model_version=model['version'],selected=selected,
        candidates=rows,horizon_steps=horizon_steps,horizon_period_s=10.,measurement_window_s=window_s,
        first_prediction_end_s=source_end+10.,execute=False,control_authorized=False)
