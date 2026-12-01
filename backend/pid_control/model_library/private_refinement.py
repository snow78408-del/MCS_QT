"""Source-grouped continuous dynamic refinement before independent validation."""
from __future__ import annotations

from copy import deepcopy
import math

import numpy as np
from scipy.optimize import least_squares

from .controlled_dynamics import _basis
from .models import digest


def refine_private_model(model: dict, calibration: list) -> tuple[dict,dict]:
    """Fit only private calibration prefixes; never accept query or validation data.

    Stable time constants and delay are estimated jointly with coefficients.
    Capture-equal fitting and capture leaveout prevent repeated windows from
    counting as independent calibrations. Independent validation is still required.
    """
    from .chip_specialization import verify_model_version
    verify_model_version(model,'specialized-chip-dynamic-model-v2')
    chosen = model['candidates'][model['selected_index']]
    sources = {s.sequence_id:s.version for s in calibration}
    if sources != model['source_versions']:
        raise ValueError('Refinement must use exactly the frozen private calibration sources')
    if (len({s.source_session for s in calibration})<4
            or chosen['spec']['placement']=='wiener' and chosen['spec']['quadratic']):
        return model,dict(status='insufficient_sources_or_unsupported_family')
    through = model['observed_through_s']
    packs = []
    for capture in calibration:
        take = [(t,v) for t,v in zip(capture.end_times_s,capture.lengths_px)
                if capture.baseline_end_s<t<=through and v is not None]
        if len(take)<3:
            return model,dict(status='insufficient_prefix_windows')
        events = [e for e in capture.inputs if e['at_s']<=through]
        previous = np.log(np.asarray(capture.initial_flow)/[60.,20.])
        deltas = []
        for event in events:
            current = np.log(np.asarray(event['flow'])/[60.,20.])
            deltas.append(_basis(current,chosen['spec']['quadratic'])-_basis(previous,chosen['spec']['quadratic']))
            previous = current
        if not deltas:
            return model,dict(status='no_identification_input')
        times = np.array([t for t,_ in take])
        packs.append(dict(session=capture.source_session,
            ages=times[:,None]-np.array([e['at_s'] for e in events])[None,:],
            baseline_ages=capture.baseline_end_s-np.array([e['at_s'] for e in events]),
            window_duration_s=capture.window_duration_s,
            deltas=np.asarray(deltas),target=np.log([v/capture.baseline_px for _,v in take])))
    if max(np.ptp(p['target']) for p in packs)<.005:
        return model,dict(status='dynamic_excitation_too_small')
    initial_taus = np.asarray(chosen.get('basis_taus') or [chosen['spec']['tau_s']])
    block_count = len(initial_taus)
    size = len(chosen['mean'])

    def features(pack,taus,delay):
        def primitive(age,tau):
            t = np.maximum(age-delay,0.)
            if chosen['spec']['order']==1:
                return t+tau*np.expm1(-t/tau)
            return t-2*tau+(t+2*tau)*np.exp(-t/tau)
        values = []
        for tau in taus:
            duration = pack['window_duration_s']
            response = (primitive(pack['ages'],tau)-primitive(pack['ages']-duration,tau))/duration
            baseline = (primitive(pack['baseline_ages'],tau)-primitive(pack['baseline_ages']-10.,tau))/10.
            values.append((response-baseline)@pack['deltas'])
        return np.concatenate(values,axis=1)

    initial_x = np.vstack([features(p,initial_taus,chosen['spec']['delay_s']) for p in packs])
    _,singular,vectors = np.linalg.svd(initial_x,full_matrices=False)
    rank = int(np.sum(singular>max(singular[0]*1e-7,1e-10)))
    if not rank:
        return model,dict(status='rank_deficient')
    basis = vectors[:rank].T
    initial = np.r_[basis.T@np.asarray(chosen['mean']),np.log(initial_taus),chosen['spec']['delay_s']]
    lower = np.r_[np.full(rank,-10.),np.zeros(block_count),0.]
    upper = np.r_[np.full(rank,10.),np.full(block_count,math.log(600.)),60.]

    def fit(selected):
        def residual(parameters):
            coef = basis@parameters[:rank]
            taus = np.exp(parameters[rank:rank+block_count])
            return np.concatenate([(features(p,taus,parameters[-1])@coef-p['target'])/math.sqrt(len(p['target']))
                                   for p in selected])
        try:
            fitted = least_squares(residual,np.clip(initial,lower,upper),bounds=(lower,upper),
                loss='soft_l1',f_scale=.005,max_nfev=120,ftol=1e-9,xtol=1e-9,gtol=1e-9)
        except (ValueError,FloatingPointError,OverflowError):
            return None
        if not fitted.success or not np.isfinite(fitted.x).all():
            return None
        sensitivities = np.linalg.svd(fitted.jac,compute_uv=False)
        if len(sensitivities)<len(initial) or sensitivities[-1]<1e-7*sensitivities[0]:
            return None
        return fitted.x

    folds = []
    for session in sorted({p['session'] for p in packs}):
        parameters = fit([p for p in packs if p['session']!=session])
        if parameters is None:
            return model,dict(status='private_leaveout_parameters_not_separable')
        new_errors,old_errors = [],[]
        for pack in [p for p in packs if p['session']==session]:
            prediction = features(pack,np.exp(parameters[rank:rank+block_count]),parameters[-1])@(basis@parameters[:rank])
            old = features(pack,initial_taus,chosen['spec']['delay_s'])@np.asarray(chosen['mean'])
            new_errors.append(float(np.mean((prediction-pack['target'])**2)))
            old_errors.append(float(np.mean((old-pack['target'])**2)))
        folds.append(dict(source_session=session,new_mse=float(np.mean(new_errors)),old_mse=float(np.mean(old_errors))))
    old_mse,new_mse = [float(np.mean([f[k] for f in folds])) for k in ('old_mse','new_mse')]
    diagnostic = dict(status='heldout_no_improvement',folds=folds,old_mse=old_mse,new_mse=new_mse,
        selection='private calibration source leaveout only; no validation or control query labels')
    if new_mse>=.9*old_mse or old_mse-new_mse<1e-7:
        return model,diagnostic
    parameters = fit(packs)
    if parameters is None:
        return model,dict(diagnostic,status='full_fit_unresolved')
    taus,coef = np.exp(parameters[rank:rank+block_count]),basis@parameters[:rank]
    x = np.vstack([features(p,taus,parameters[-1])@basis/math.sqrt(len(p['target'])) for p in packs])
    covariance = np.asarray(chosen['covariance'])+basis@np.linalg.pinv(x.T@x+np.eye(rank)*1e-8)@basis.T*max(new_mse,1e-6)
    result = deepcopy(model)
    updated = result['candidates'][result['selected_index']]
    updated['spec'].update(tau_s=float(taus[0]),delay_s=float(parameters[-1]))
    if updated.get('basis_taus'):
        updated['basis_taus'] = taus.tolist()
    updated.update(mean=coef.tolist(),covariance=covariance.tolist(),adaptation_score=new_mse)
    diagnostic.update(status='private_dynamics_refined',tau_s=taus.tolist(),delay_s=float(parameters[-1]),
        coefficient_rank=rank,through_s=through,
        covariance_scope='conservative coefficient covariance sum; dynamic uncertainty not calibrated')
    result['private_dynamic_refinement'] = diagnostic
    result['refinement_parent_version'] = model['version']
    result.pop('version')
    result['version'] = digest(result)
    return result,diagnostic
