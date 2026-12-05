"""Shared source-image detection and endpoint scoring for research and audits."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def compare(intervals: list, references: list, width: int, excluded=(), *, association_intervals=None,
            prefer_cardinality=False) -> dict:
    """One-to-one matches; count extra proposals instead of hiding them."""
    if any(not 0 < a < b < width - 1 or any(min(b, d) > max(a, c) for c, d in excluded) for a, b in references):
        raise ValueError("reference bodies must be complete and inside the declared scoring scope")
    # Match complete references before masking unlabelled regions. A candidate
    # that overshoots an uncertain boundary still has a measurable endpoint
    # error and must not vanish from both recall and size scoring.
    usable = list(intervals)
    locations = usable if association_intervals is None else list(association_intervals)
    if len(locations) != len(usable):
        raise ValueError("Each measurement needs exactly one detection association")
    overlap = np.array(
        [[max(0.0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c)) for c, d in locations] for a, b in references]
    ).reshape(len(references), len(usable))
    pairs = []
    if overlap.size:
        benefit = overlap
        if prefer_cardinality:
            benefit = overlap + (overlap >= 0.5) * (min(overlap.shape) + 1)
        ii, jj = linear_sum_assignment(benefit, maximize=True)
        pairs = [(int(i), int(j)) for i, j in zip(ii, jj) if overlap[i, j] >= 0.5]
    matches = [
        dict(
            reference=references[i],
            prediction=usable[j],
            endpoint_mae_px=float(np.mean(abs(np.asarray(references[i]) - usable[j]))),
            signed_relative_length_error=float(
                (usable[j][1] - usable[j][0]) / (references[i][1] - references[i][0]) - 1
            ),
        )
        for i, j in pairs
    ]
    extras = [
        p
        for j, p in enumerate(usable)
        if j not in {b for _, b in pairs}
        and not any(min(locations[j][1], d) > max(locations[j][0], c) for c, d in excluded)
    ]
    return dict(
        reference_count=len(references),
        matched=len(pairs),
        missed=len(references) - len(pairs),
        extra=len(extras),
        matches=matches,
        missed_references=[p for i, p in enumerate(references) if i not in {a for a, _ in pairs}],
        extra_predictions=extras,
        predictions_excluded_from_scoring=len(intervals) - len(pairs) - len(extras),
        width_px=width,
    )


def aggregate(rows: list[dict]) -> dict:
    n = sum(r["reference_count"] for r in rows)
    tp = sum(r["matched"] for r in rows)
    fp = sum(r["extra"] for r in rows)
    matches = [m for r in rows for m in r["matches"]]
    errors = np.array([m["signed_relative_length_error"] for m in matches])
    accurate = int(np.count_nonzero(abs(errors) <= 0.1 + 1e-12))
    return dict(
        frames=len(rows),
        reference_count=n,
        matched=tp,
        missed=n - tp,
        extra=fp,
        recall=tp / n if n else None,
        precision=tp / (tp + fp) if tp + fp else None,
        length_error_tolerance_fraction=0.1,
        accurate_measurements=accurate,
        measurement_precision=accurate / (tp + fp) if tp + fp else None,
        measurement_recall=accurate / n if n else None,
        endpoint_mae_px=float(np.mean([m["endpoint_mae_px"] for m in matches])) if matches else None,
        median_absolute_relative_length_error=float(np.median(abs(errors))) if len(errors) else None,
        p95_absolute_relative_length_error=float(np.percentile(abs(errors), 95)) if len(errors) else None,
        mean_signed_relative_length_error=float(np.mean(errors)) if len(errors) else None,
        undersized_more_than_10_percent=int(np.count_nonzero(errors < -0.1)),
        oversized_more_than_10_percent=int(np.count_nonzero(errors > 0.1)),
    )
