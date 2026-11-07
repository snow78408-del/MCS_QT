from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from tools.physics_response_lab import (
    BASELINE, CANDIDATES, choose, evaluate, fit, inputs, plan, predict_package, response,
)


def pair(uid: str, q0: list, q1: list, date: str = 'a', cascade: bool = False) -> dict:
    family = 'ratio_total_cascade' if cascade else 'ratio_total_rc'
    effect = (inputs(q1, family) - inputs(q0, family)) @ np.array([-.15, .1])
    return dict(uid=uid, group=date + '/' + uid, date=date, block=uid,
                q0=np.array(q0, float), q1=np.array(q1, float), base=70., pre=np.full(30, 70.),
                post=70 * np.exp(effect * response(30., 10., cascade)))


def training(cascade: bool = False) -> list:
    return [pair('q1', [70, 20], [60, 20], cascade=cascade),
            pair('q2', [70, 20], [70, 25], cascade=cascade),
            pair('back', [70, 25], [70, 20], cascade=cascade)]


@pytest.mark.parametrize('cascade', [False, True])
def test_stable_lag_recovers_synthetic_response(cascade):
    family = 'ratio_total_cascade' if cascade else 'ratio_total_rc'
    rows = training(cascade)
    model = fit(rows, family)
    assert model['tau'] == 30.
    assert model['delay'] == 10.
    assert model['input_rank'] == 2
    result = plan(model, 70., [70, 20], [70, 25])
    np.testing.assert_allclose(result['values'], rows[1]['post'], atol=.001)
    shape = response(30, 10, cascade)
    assert shape[0] == 0 and np.all(np.diff(shape) >= 0) and np.all(shape < 1)
    np.testing.assert_allclose(plan(model, 70., [70, 20], [70, 20])['values'], 70.)


def test_dimensionless_fit_does_not_change_with_pixel_scale_or_duplicate_group():
    rows = training()
    model = fit(rows, 'ratio_total_rc')
    altered = deepcopy(rows)
    for p in altered:
        p['base'] *= 3
        p['pre'] *= 3
        p['post'] *= 3
    other = fit(altered + deepcopy(altered[:1]), 'ratio_total_rc')
    np.testing.assert_allclose(model['coefficients'], other['coefficients'], atol=1e-10)


def test_nonlinear_feature_rank_does_not_invent_q1_excitation():
    rows = [pair(str(q), [70, 20], [70, q]) for q in (22, 25, 30)]
    model = fit(rows, 'ratio_total_rc')
    assert model['feature_rank'] == 2 and model['input_rank'] == 1
    result = plan(model, 70, [70, 20], [65, 25])
    assert result['values'] is None
    assert 'unidentified_input_direction' in result['unsupported_reasons']


def test_causal_api_preserves_missing_time_and_rejects_invalid_inputs():
    model = fit(training(), 'ratio_total_rc')
    package = dict(schema='physics-response-offline-v1', models={'ratio_total_rc': model},
                   baseline_model=None, policy={'30': 'ratio_total_rc'}, flow_bounds=[[60, 20], [70, 25]])
    before = deepcopy(package)
    result = predict_package(package, pre_bins=[70.] * 30, completed_bins=[69., None, 68.],
                             q_before=[70, 20], q_after=[70, 25])
    assert result['target_interval_s'] == [50, 60]
    assert package == before
    assert not result['control_authorized']
    unsupported = predict_package(package, pre_bins=[70.] * 30, completed_bins=[],
                                  q_before=[70, 20], q_after=[100, 25])
    assert unsupported['method'] == BASELINE and unsupported['fallback_reasons']
    for kwargs in [dict(q_after=[0, 25]), dict(completed_bins=[70.] * 29), dict(pre_bins=[None] * 30)]:
        args = dict(pre_bins=[70.] * 30, completed_bins=[], q_before=[70, 20], q_after=[70, 25])
        args.update(kwargs)
        with pytest.raises(ValueError):
            predict_package(package, **args)


def test_selector_requires_consistent_prior_date_improvement():
    scores = [dict(date=d, group=d, horizon_s=30, method=m, relative_rmse=1. if m == BASELINE else .9)
              for d in ('a', 'b') for m in (BASELINE, *CANDIDATES)]
    assert choose(scores, 30) in CANDIDATES
    assert choose([r for r in scores if r['date'] == 'a'], 30) == BASELINE
    for r in scores:
        if r['date'] == 'b' and r['method'] != BASELINE:
            r['relative_rmse'] = 1.1
    assert choose(scores, 30) == BASELINE


def test_forward_date_model_and_switch_prediction_ignore_target_outcomes():
    rows = training() + [pair('test', [70, 20], [70, 25], date='b')]
    first, folds = evaluate(rows)
    rows[-1]['post'][:] = 200.
    second, changed = evaluate(rows)
    assert folds == changed
    assert all(r['predictions'][0] == s['predictions'][0] for r, s in zip(first, second))
    assert first[0]['rmse_px'] != second[0]['rmse_px']
    for model in folds['b']['models'].values():
        assert 'test' not in model['training_ids']
