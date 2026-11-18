"""Exploratory shape matching with local calibration, independent of admission."""
from __future__ import annotations

import numpy as np

from ..historical_adapter import flow_features
from .models import ResponseModel


def rank_similar_trends(models: list[ResponseModel], flows, lengths,
                        adaptation_indices, validation_indices) -> dict:
    """Rank positive-gain affine log-length adaptations on held-out flow nodes.

    Different optical domains may supply hypotheses here. This result cannot
    admit response records, identify time constants, or authorize a controller.
    Whole chip/session validation remains the responsibility of match_models.
    """
    q, y = np.asarray(flows, float), np.asarray(lengths, float)
    if (q.ndim != 2 or q.shape[1] != 2 or y.shape != (len(q),)
            or not np.isfinite(q).all() or not np.isfinite(y).all()
            or np.any(q <= 0) or np.any(y <= 0)):
        raise ValueError("positive finite flow pairs and lengths required")
    groups = []
    for indices in (adaptation_indices, validation_indices):
        if (not isinstance(indices, (list, tuple)) or not indices
                or any(type(i) is not int or not 0 <= i < len(y) for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError("unique in-range integer indices required")
        groups.append(np.asarray(indices, int))
    train, test = groups
    if len(train) < 3 or len(test) < 2 or set(train) & set(test):
        raise ValueError("at least three adaptation and two disjoint validation nodes required")
    if set(map(tuple, q[train])) & set(map(tuple, q[test])):
        raise ValueError("flow nodes must be held out together")
    if len({m.version for m in models}) != len(models):
        raise ValueError("duplicate model versions")
    log_y = np.log(y)
    baseline = float(np.mean(log_y[train]))
    baseline_rmse = float(np.sqrt(np.mean((log_y[test] - baseline) ** 2)))
    ranking = []
    rejected = []
    for model in models:
        shape = np.asarray([flow_features(point, model.quadratic) for point in q]) @ model.coefficients
        center = float(np.mean(shape[train]))
        delta = shape[train] - center
        variance = float(delta @ delta)
        if variance < 1e-12:
            rejected.append(dict(version=model.version, reason="flat_prior_shape"))
            continue
        scale = max(0., float(delta @ (log_y[train] - baseline) / variance))
        prediction = baseline + scale * (shape - center)
        rmse = float(np.sqrt(np.mean((prediction[test] - log_y[test]) ** 2)))
        ranking.append(dict(version=model.version, family=model.family, scale=scale,
                            log_offset=baseline - scale * center,
                            adaptation_log_rmse=float(np.sqrt(np.mean((prediction[train] - log_y[train]) ** 2))),
                            validation_log_rmse=rmse, baseline_log_rmse=baseline_rmse,
                            improves_constant_baseline=rmse < baseline_rmse,
                            positive_trend_supported=scale > 0,
                            supported_nodes=[model.adapter().supports(point) for point in q],
                            source_measurement_domain=model.measurement_domain,
                            source_conditions=model.conditions,
                            predicted_lengths=np.exp(prediction).tolist(),
                            inherited_tau_s=model.tau_s, inherited_delay_s=model.delay_s))
    ranking.sort(key=lambda row: (row["validation_log_rmse"], row["version"]))
    useful = [r for r in ranking if r["positive_trend_supported"]]
    return dict(schema="exploratory-trend-similarity-v1", ranking=ranking, rejected=rejected,
                candidate=useful[0]["version"] if useful else None,
                status=("candidate_for_simulation" if useful[0]["improves_constant_baseline"]
                        else "candidate_weaker_than_constant_baseline") if useful else "constant_baseline_preferred",
                adaptation_indices=train.tolist(), validation_indices=test.tolist(),
                selection_scope="previously observed flow nodes, exploratory ranking",
                dynamics_identified=False, physical_transfer_validated=False,
                control_authorized=False)
