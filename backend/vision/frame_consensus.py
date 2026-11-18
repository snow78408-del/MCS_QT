"""Flag isolated same-frame size observations without labelling their cause."""

from __future__ import annotations

import math
import numpy as np


def frame_size_consensus(values, *, cluster_fraction: float = 0.05, separation_fraction: float = 0.15) -> dict:
    """Keep a strict tight majority; retain every raw observation in the trace.

    Two objects cannot establish a majority. Broad or equally sized modes
    remain unresolved. An exclusion is a statistical feedback decision, not
    proof of a detector error or of an abnormal physical droplet.
    """
    data = np.asarray(values, dtype=float)
    if (
        data.ndim != 1
        or not np.isfinite(data).all()
        or np.any(data <= 0)
        or not math.isfinite(cluster_fraction)
        or not math.isfinite(separation_fraction)
        or not 0 < cluster_fraction < separation_fraction < 1
    ):
        raise ValueError("Finite positive sizes and ordered relative consensus limits required")
    included = np.ones(len(data), dtype=bool)
    center = float(np.median(data)) if len(data) else None
    status = "insufficient_same_frame_objects" if len(data) < 3 else "no_isolated_size_outlier"
    if len(data) >= 3:
        order = np.argsort(data)
        clusters = []
        for left in range(len(data)):
            members = order[
                (data[order] >= data[order[left]]) & (data[order] - data[order[left]] <= cluster_fraction * center)
            ]
            if len(members) > len(data) / 2:
                clusters.append(members)
        if clusters:
            cluster = max(clusters, key=lambda v: (len(v), -float(np.ptp(data[v]))))
            center = float(np.median(data[cluster]))
            included = abs(data / center - 1.0) <= separation_fraction
            status = "isolated_same_frame_size_outlier" if not included.all() else status
        else:
            status = "no_tight_majority"
    return dict(
        raw_sizes=data.tolist(),
        included=included.tolist(),
        excluded_indices=np.flatnonzero(~included).tolist(),
        representative_size=float(np.mean(data[included])) if included.any() else None,
        majority_center=center,
        status=status,
        cluster_fraction=cluster_fraction,
        separation_fraction=separation_fraction,
        exclusion_scope="control_size_statistics_only",
        cause="unresolved_optical_or_physical_variation",
    )
