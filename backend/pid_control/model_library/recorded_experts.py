"""Prefix-only expert selection with explicit abstention for recorded research."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.spatial import Delaunay

from .trajectory_learning import RecordedSequence, fit_kernel_prior, history_features


@dataclass(frozen=True)
class ExpertPolicy:
    minimum_observations: int = 6
    minimum_relative_gap: float = .15
    maximum_baseline_ratio: float = .95
    residual_rate: float = .25
    maximum_staleness_s: float = 20.

    def __post_init__(self):
        if (type(self.minimum_observations) is not int or self.minimum_observations < 3
                or not 0 < self.minimum_relative_gap < 1 or not 0 < self.maximum_baseline_ratio < 1
                or not 0 < self.residual_rate <= 1 or not math.isfinite(self.maximum_staleness_s)
                or self.maximum_staleness_s <= 0):
            raise ValueError("finite conservative expert gate settings required")


def fit_expert_bank(sequences: list[RecordedSequence]) -> dict:
    if not sequences or len({(s.measurement_domain, s.quality_scope) for s in sequences}) != 1:
        raise ValueError("one admitted measurement domain and quality tier required")
    models = []
    for chip in sorted({s.chip_group for s in sequences}):
        rows = [s for s in sequences if s.chip_group == chip]
        model = fit_kernel_prior(rows)
        model["expert_id"] = chip
        model["support_flows"] = np.unique(np.asarray([q for s in rows for q in
            [s.initial_flow, *[e["flow"] for e in s.inputs]]]), axis=0).tolist()
        models.append(model)
    return dict(schema="recorded-expert-bank-v1", experts=models,
        measurement_domain=sequences[0].measurement_domain, quality_scope=sequences[0].quality_scope,
        training_chips=sorted({s.chip_group for s in sequences}), control_authorized=False)


class FlowCoverage:
    def __init__(self, points):
        self.points = np.unique(np.asarray(points, float), axis=0)
        self.center = self.points.mean(axis=0)
        _, singular, axes = np.linalg.svd(self.points-self.center, full_matrices=False)
        self.rank = int(np.sum(singular > 1e-8))
        self.axis = axes[0] if self.rank else np.array([1., 0.])
        self.hull = Delaunay(self.points) if self.rank == 2 else None

    def supports(self, q) -> bool:
        q = np.asarray(q, float)
        if self.hull is not None:
            return bool(self.hull.find_simplex(q, tol=1e-8) >= 0)
        if not self.rank:
            return bool(np.linalg.norm(q-self.center) < 1e-7)
        offset = q-self.center
        projection = (self.points-self.center) @ self.axis
        value = float(offset @ self.axis)
        return bool(np.linalg.norm(offset-value*self.axis) < 1e-7
                    and projection.min()-1e-7 <= value <= projection.max()+1e-7)


def replay_expert_gate(sequence: RecordedSequence, bank: dict, policy: ExpertPolicy | None = None) -> list[dict]:
    """Select one expert, or persist; never average opposing expert predictions.

    Fit scores use only already completed windows and their committed settings.
    They are engineering diagnostics, not calibrated chip-membership probabilities.
    Thresholds are fixed before replay; held-out errors never tune the gate.
    """
    policy = policy or ExpertPolicy()
    if (bank.get("schema") != "recorded-expert-bank-v1" or not bank["experts"]
            or bank["measurement_domain"] != sequence.measurement_domain
            or bank["quality_scope"] != sequence.quality_scope
            or sequence.chip_group in bank["training_chips"]
            or any(sequence.sequence_id in m["training_sequences"] for m in bank["experts"])):
        raise ValueError("compatible bank trained without the whole target chip required")
    models = bank["experts"]
    coverage = [FlowCoverage(m["support_flows"]) for m in models]
    residuals = np.zeros(len(models))
    loss, baseline_loss = np.zeros(len(models)), np.zeros(len(models))
    counts = np.zeros(len(models), int)
    last, last_at, observed_count, rows = 0., sequence.baseline_end_s, 0, []
    for i, now in enumerate(sequence.end_times_s):
        if now <= sequence.baseline_end_s:
            continue
        x = history_features(sequence, now)
        nominal = np.asarray([x @ np.asarray(m["mean"]) for m in models])
        # The entire committed input prefix must be supported; returning to an
        # observed flow cannot erase an earlier unsupported excitation.
        settings = [sequence.initial_flow, *[event["flow"] for event in sequence.inputs if event["at_s"] <= now]]
        supported = np.asarray([all(c.supports(q) for q in settings) for c in coverage])
        if sequence.lengths_px[i] is not None:
            value = math.log(sequence.lengths_px[i]/sequence.baseline_px)
            if now-last_at <= policy.maximum_staleness_s:
                loss[supported] += (nominal[supported]+residuals[supported]-value)**2
                baseline_loss[supported] += (last-value)**2
                counts[supported] += 1
            residuals[supported] += policy.residual_rate * (value-nominal[supported]-residuals[supported])
            last, last_at, observed_count = value, now, observed_count+1
        eligible = [j for j in range(len(models)) if supported[j] and counts[j] >= policy.minimum_observations]
        selected, reason = None, "insufficient_prefix_or_expert_coverage"
        if now-last_at > policy.maximum_staleness_s:
            reason = "stale_observation"
        elif len(eligible) >= 2:
            ordered = sorted(eligible, key=lambda j: loss[j]/counts[j])
            first, second = ordered[:2]
            gap = (loss[second]/counts[second]-loss[first]/counts[first])/max(loss[second]/counts[second], 1e-12)
            if loss[first] >= policy.maximum_baseline_ratio**2 * baseline_loss[first]:
                reason = "prefix_has_no_baseline_advantage"
            elif gap < policy.minimum_relative_gap:
                reason = "expert_membership_ambiguous"
            else:
                selected, reason = first, "prefix_supported_expert"
        for horizon in (10.,30.,60.):
            target = next((j for j,t in enumerate(sequence.end_times_s) if abs(t-now-horizon)<1e-6),None)
            if target is None:
                continue
            future_x = history_features(sequence, now+horizon, known_through_s=now)
            candidates = [float(future_x @ np.asarray(m["mean"])+residuals[j]) for j,m in enumerate(models)]
            prediction = last if selected is None else candidates[selected]
            # Reveal future labels and commands only after freezing the forecast.
            actual = sequence.lengths_px[target]
            truth = math.log(actual/sequence.baseline_px) if actual is not None else None
            rows.append(dict(sequence_id=sequence.sequence_id,chip_group=sequence.chip_group,
                measurement_domain=sequence.measurement_domain,quality_scope=sequence.quality_scope,
                available_through_s=now,horizon_s=horizon,prediction_log_ratio=prediction,
                observed_log_ratio=truth,error=None if truth is None else prediction-truth,
                persistence_error=None if truth is None else last-truth,
                selected_expert=None if selected is None else models[selected]["expert_id"],
                reason=reason,expert_predictions=candidates,expert_ids=[m["expert_id"] for m in models],
                observed_prefix_windows=observed_count,training_groups=bank["training_chips"],
                future_recorded_input_changed=any(now<e["at_s"]<=now+horizon for e in sequence.inputs),
                policy=asdict(policy),membership_probability_calibrated=False,
                new_action_counterfactual_verified=False,control_authorized=False))
    return rows
