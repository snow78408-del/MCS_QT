from __future__ import annotations

from dataclasses import replace
import numpy as np
import pytest

from backend.optimization import OptimizationObservation
from backend.optimization.noisy_search import NoisyConstrainedOptimizer,NoisySearchSettings
from tools.range_noisy_search_lab import config


def observation(c,**kwargs):
    return replace(OptimizationObservation(c.candidate_id,c.q1,c.q2,72.,10.,2.,20,
        period_count=3,diameter_standard_error_um=.1,maximum_period_cv_percent=2.,
        maximum_period_invalid_fraction=.02),**kwargs)


def test_missing_sem_never_uses_frame_count_to_fabricate_noise():
    bo=NoisyConstrainedOptimizer(config(),initial_point=(60.,20.))
    c=bo.ask();bo.tell(observation(c,diameter_standard_error_um=None))
    c=bo.ask();bo.tell(observation(c,diameter_standard_error_um=None))
    with pytest.raises(ValueError,match='SEM'):bo.training_arrays()


def test_explicit_noise_scales_are_variances_in_the_normalised_output_domain():
    bo=NoisyConstrainedOptimizer(config(),initial_point=(60.,20.))
    for _ in range(2):c=bo.ask();bo.tell(observation(c))
    x,y,variance=bo.training_arrays()
    assert x.shape==y[:,:2].shape==(2,2)
    assert variance[:,0]==pytest.approx([(.1/.6)**2]*2)
    assert variance[:,1]==pytest.approx([(.5/5.)**2]*2)
    assert not bo.status().completed


def test_noisy_search_does_not_weaken_success_or_flow_binding():
    bo=NoisyConstrainedOptimizer(config(),initial_point=(60.,20.))
    c=bo.ask();bo.tell(observation(c,diameter_um=70.,diameter_standard_error_um=.5))
    assert bo.status().confirmation_count==0
    c=bo.ask();bo.tell(observation(c,q1=c.q1+1.))
    assert bo.status().invalid_observation_count==1


def test_actual_qlognei_produces_a_finite_feasible_candidate():
    pytest.importorskip('botorch');import torch
    prior=torch.get_num_threads();torch.set_num_threads(2)
    try:
        cfg=config(3);cfg.initial_sample_count=2;cfg.acquisition_candidates=32
        bo=NoisyConstrainedOptimizer(cfg,initial_point=(60.,20.),
            settings=NoisySearchSettings(monte_carlo_samples=16,fitting_iterations=3))
        for _ in range(2):c=bo.ask();bo.tell(observation(c))
        candidate=bo.ask()
        assert bo.is_feasible(candidate.q1,candidate.q2)
        assert np.isfinite(bo.last_noisy_acquisition['log_noisy_expected_improvement'])
        assert bo.last_noisy_acquisition['q']==1
    finally:torch.set_num_threads(prior)
