"""Opt-in q=1 constrained qLogNEI on measured size and quality outputs."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .optimizer import SafeBayesianOptimizer


@dataclass(frozen=True)
class NoisySearchSettings:
    monte_carlo_samples: int = 128
    fitting_iterations: int = 40
    diameter_noise_floor_um: float = .05
    assumed_cv_standard_error_percent: float = .5
    assumed_invalid_standard_error: float = .02

    def __post_init__(self):
        if (type(self.monte_carlo_samples) is not int or self.monte_carlo_samples < 16
                or type(self.fitting_iterations) is not int or self.fitting_iterations < 1
                or any(not math.isfinite(v) or v <= 0 for v in (self.diameter_noise_floor_um,
                    self.assumed_cv_standard_error_percent,self.assumed_invalid_standard_error))):
            raise ValueError("Invalid noisy-search research settings")


class NoisyConstrainedOptimizer(SafeBayesianOptimizer):
    """Explicit experiment class; initialization and success gates are inherited.

    CV/invalid noise scales are declared research assumptions until independent
    window error estimates exist. Nonfinite or absent SEM is not imputed from
    frame count. No hardware, UI registration or model-authority change occurs.
    """

    def __init__(self, config, *, initial_point=None, settings: NoisySearchSettings | None = None):
        if config.target_frequency_hz is not None:
            raise ValueError("This research acquisition supports size/quality, not frequency objectives")
        super().__init__(config,initial_point=initial_point)
        self.settings=settings or NoisySearchSettings()
        self.last_noisy_acquisition=None

    def training_arrays(self):
        rows=[]
        for o in self._observations:
            quality=(o.maximum_period_cv_percent,o.maximum_period_invalid_fraction)
            if (o.period_count < self.config.evaluation_window_periods or o.diameter_standard_error_um is None
                    or not math.isfinite(o.diameter_standard_error_um) or o.diameter_standard_error_um < 0
                    or any(v is None or not math.isfinite(v) for v in quality)
                    or quality[0] < 0 or not 0 <= quality[1] <= 1):
                continue
            rows.append(o)
        if len(rows)<2:
            raise ValueError("At least two valid size/quality windows with SEM are required")
        cfg,s=self.config,self.settings
        scales=np.array([cfg.diameter_tolerance_um,cfg.maximum_diameter_cv_percent,max(cfg.maximum_invalid_fraction,.01)])
        centers=np.array([cfg.target_diameter_um,cfg.maximum_diameter_cv_percent,cfg.maximum_invalid_fraction])
        x=self._normalize(np.array([[o.q1,o.q2] for o in rows]))
        y=(np.array([[o.mean_period_diameter_um if o.mean_period_diameter_um is not None else o.diameter_um,
                     o.maximum_period_cv_percent,o.maximum_period_invalid_fraction] for o in rows])-centers)/scales
        variance=(np.array([[max(s.diameter_noise_floor_um,o.diameter_standard_error_um),
            s.assumed_cv_standard_error_percent,s.assumed_invalid_standard_error] for o in rows])/scales)**2
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite noisy-search outcome")
        return x,y,variance

    def _acquire_expected_improvement(self):
        import torch
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.outcome import Standardize
        from botorch.fit import fit_gpytorch_mll
        from gpytorch.mlls import ExactMarginalLogLikelihood
        from botorch.acquisition.logei import qLogNoisyExpectedImprovement
        from botorch.acquisition.objective import GenericMCObjective
        from botorch.sampling.normal import SobolQMCNormalSampler

        x,y,variance=self.training_arrays()
        pool=self._random_feasible(self.config.acquisition_candidates*3)[:self.config.acquisition_candidates]
        if len(pool)<32:
            raise RuntimeError("Noisy acquisition feasible pool is too small")
        query=self._normalize(np.asarray(pool))
        # Repeats are reserved for the base class's independent success confirmation.
        keep=np.min(np.linalg.norm(query[:,None,:]-x[None,:,:],axis=2),axis=1)>1e-4
        query=query[keep];pool=np.asarray(pool)[keep]
        if not len(pool):
            raise RuntimeError("No unobserved candidate in noisy acquisition pool")
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.config.random_seed)+len(self._observations))
            tx=torch.tensor(x,dtype=torch.double)
            model=SingleTaskGP(tx,torch.tensor(y,dtype=torch.double),
                train_Yvar=torch.tensor(variance,dtype=torch.double),outcome_transform=Standardize(m=3))
            mll=ExactMarginalLogLikelihood(model.likelihood,model)
            fit_gpytorch_mll(mll,optimizer_kwargs={"options":{"maxiter":self.settings.fitting_iterations}})
            sampler=SobolQMCNormalSampler(torch.Size([self.settings.monte_carlo_samples]),
                                         seed=int(self.config.random_seed)+len(self._observations))
            # Samples are in the explicit normalised output domain after untransform.
            objective=GenericMCObjective(lambda samples,X=None: -samples[...,0].abs())
            acquisition=qLogNoisyExpectedImprovement(model=model,X_baseline=tx,sampler=sampler,
                objective=objective,constraints=[lambda z:z[...,1],lambda z:z[...,2]],
                prune_baseline=False,cache_root=False)
            with torch.no_grad():
                values=[]
                for chunk in np.array_split(query,max(1,math.ceil(len(query)/64))):
                    values.append(acquisition(torch.tensor(chunk,dtype=torch.double).unsqueeze(-2)).cpu().numpy())
            score=np.concatenate(values)
        if not np.isfinite(score).all():
            raise RuntimeError("Nonfinite constrained qLogNEI score")
        index=int(np.argmax(score))
        self.last_noisy_acquisition=dict(log_noisy_expected_improvement=float(score[index]),
            q=1,monte_carlo_samples=self.settings.monte_carlo_samples,
            training_windows=len(x),cv_noise_is_assumed=True,invalid_noise_is_assumed=True,
            control_authorized=False)
        return tuple(map(float,pool[index]))
