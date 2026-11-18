"""Finite-action Bayesian dual lookahead with explicit time/liquid constraints."""
from __future__ import annotations

from dataclasses import dataclass
from dataclasses import asdict
import math

import numpy as np

from .neural_prior import GaussianBelief, NeuralPrior
from .models import digest
from .offline_control import ORIGIN, SimulationCase, TwoLagPlant, probe_pool
from .physical_features import PhysicalContext
from .research_tasks import anchor_for_context


@dataclass(frozen=True)
class DesignSettings:
    liquid_weight: float = .001
    time_weight: float = .0005
    risk_weight: float = .2
    horizon_tasks: int = 5
    maximum_probes: int = 8

    def __post_init__(self) -> None:
        if (not all(math.isfinite(v) and v >= 0 for v in (self.liquid_weight, self.time_weight, self.risk_weight))
                or type(self.horizon_tasks) is not int or not 1 <= self.horizon_tasks <= 20
                or type(self.maximum_probes) is not int or not 0 <= self.maximum_probes <= 8):
            raise ValueError("bounded nonnegative dual objective settings required")


def conditional_diameter(log_ratio, context: PhysicalContext) -> np.ndarray:
    anchor = anchor_for_context(context)
    # The static finite pool is bounded. Values outside the model's declared
    # numerical envelope are ineligible, rather than silently clipped labels.
    values = np.asarray(log_ratio, float)
    if not np.isfinite(values).all() or np.any(abs(values) > 1.):
        raise ValueError("static Bayesian lookahead exceeds declared log-length envelope")
    return np.asarray([anchor.diameter(anchor.length_px * math.exp(float(v))) for v in values.ravel()]).reshape(values.shape)


def select_dual_probe(prior: NeuralPrior, belief: GaussianBelief, context: PhysicalContext, *,
                      target_um: float, used: list, remaining_liquid_ul: float, remaining_time_s: float,
                      settings: DesignSettings | None = None) -> dict:
    settings = settings or DesignSettings()
    if (not math.isfinite(target_um) or target_um <= 0 or not math.isfinite(remaining_liquid_ul)
            or remaining_liquid_ul < 0 or not math.isfinite(remaining_time_s) or remaining_time_s < 0):
        raise ValueError("finite task target and nonnegative remaining budgets required")
    pool = probe_pool()
    phi = np.asarray([prior.at(context, q) for q in pool])
    mean, variance = belief.predict(phi)
    def loss(means, variances):
        diameter = conditional_diameter(means, context)
        epsilon = 1e-5
        gradient = (conditional_diameter(means + epsilon, context) - conditional_diameter(means - epsilon, context)) / (2 * epsilon)
        return (diameter - target_um) ** 2 + settings.risk_weight * gradient ** 2 * variances
    baseline = float(np.min(loss(mean, variance))) * settings.horizon_tasks
    scores = []
    # Observation at the end of a 120s probe; known nominal 20s delay and 35s
    # response map are an approximation, not access to the simulator dynamics.
    gain = -math.expm1(-100. / 35.)
    for index, q in enumerate(pool):
        if any(np.allclose(q, old, rtol=0., atol=1e-8) for old in used):
            continue
        liquid = float((120 * q.sum() + 60 * sum(ORIGIN)) / 60.)
        if liquid > remaining_liquid_ul + 1e-9 or remaining_time_s < 180. or len(used) >= settings.maximum_probes:
            continue
        x = gain * phi[index]
        cross = belief.covariance @ x
        predictive_variance = float(belief.noise_variance + x @ cross)
        posterior_covariance = belief.covariance - np.outer(cross, cross) / predictive_variance
        post_variances = np.maximum(np.einsum("ni,ij,nj->n", phi, posterior_covariance, phi), 0.)
        expected = 0.
        # Three-point Gaussian quadrature of future observations, followed by
        # a fresh optimizing action for each resulting posterior belief.
        for z, probability in ((-math.sqrt(3.), 1 / 6), (0., 2 / 3), (math.sqrt(3.), 1 / 6)):
            hypothetical_mean = belief.mean + cross / math.sqrt(predictive_variance) * z
            expected += probability * float(np.min(loss(phi @ hypothetical_mean, post_variances)))
        probe_tracking = float((conditional_diameter(gain * mean[index], context) - target_um) ** 2) * (120. / 180.)
        objective = (probe_tracking + settings.horizon_tasks * expected
                     + settings.liquid_weight * liquid + settings.time_weight * 180.)
        scores.append(dict(flow=q.tolist(), objective=objective, future_expected_loss=expected,
                           diagnostic_volume_ul=liquid, diagnostic_time_s=180.,
                           diagnostic_tracking_cost=probe_tracking,
                           information_gain=.5 * math.log(predictive_variance / belief.noise_variance)))
    best = min(scores, key=lambda r: r["objective"]) if scores else None
    chosen = best if best is not None and best["objective"] < baseline else None
    return dict(flow=chosen["flow"] if chosen else None, selected=chosen, candidates=scores,
                no_diagnostic_objective=baseline, reason="expected_control_value" if chosen else
                "budget_or_count_exhausted" if not scores else "diagnostic_cost_exceeds_expected_value",
                branch_observation_count=3, future_reoptimization=True, control_authorized=False,
                uncertainty_calibrated=False, method="finite_pool_two_stage_bayesian_dual")


def collect_neural_probe(case: SimulationCase, seed: int, index: int, flow, context: PhysicalContext,
                         *, noise_seed: int | None = None) -> dict:
    pool = probe_pool()
    if type(index) is not int or not 0 <= index < 8 or not any(np.allclose(flow, q) for q in pool):
        raise ValueError("bounded independent diagnostic flow required")
    noise = seed + 20000 + index if noise_seed is None else noise_seed
    world = TwoLagPlant(case, seed, noise_seed=noise)
    anchor = anchor_for_context(context)
    world.commit(flow)
    times, labels, previous = [10, 30, 60, 120], [], 0
    for end in times:
        measured = world.advance(end - previous).last_measured_um
        labels.append(None if measured is None else math.log(anchor.length_for_target(measured) / anchor.length_px))
        previous = end
    source = digest(dict(case=asdict(case), seed=seed, noise=noise, index=index,
                         flow=list(flow), physical_context=context.fingerprint))
    return dict(q_after=list(flow), times_s=times, log_lengths=labels,
                source_id=f"synthetic-neural-probe/{source}", source_kind="synthetic_only",
                declared_cost_ul=float((120 * sum(flow) + 60 * sum(ORIGIN)) / 60.),
                physical_context=context.fingerprint)


def assimilate_curves(prior: NeuralPrior, belief: GaussianBelief, context: PhysicalContext, curves: list[dict]) -> None:
    seen = set()
    validated = []
    for curve in curves:
        if (not isinstance(curve["source_id"], str) or not curve["source_id"] or curve["source_id"] in seen
                or curve["physical_context"] != context.fingerprint):
            raise ValueError("duplicate source or mismatched physical context")
        seen.add(curve["source_id"])
        features = prior.at(context, curve["q_after"])
        times, values = np.asarray(curve["times_s"], float), curve["log_lengths"]
        if (times.ndim != 1 or not len(times) or len(times) != len(values) or not np.isfinite(times).all()
                or times[0] < 0 or np.any(np.diff(times) <= 0)
                or any(v is not None and not math.isfinite(v) for v in values)):
            raise ValueError("finite aligned ordered diagnostic observations required")
        validated.append((features, times, values))
    for features, times, values in validated:
        for elapsed, observed in zip(times, values):
            if observed is None:
                continue
            gain = -math.expm1(-max(elapsed - 20., 0.) / 35.)
            belief.observe(gain * features, observed, weight=1. / len(times))
