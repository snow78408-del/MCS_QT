"""Fit a source-chip-held-out Tier 1 prior from archived axial measurements."""
from __future__ import annotations

import math

import numpy as np
from scipy.interpolate import PchipInterpolator

from backend.campaign.models import FlowPair
from backend.campaign.tier1_control import HistoricalPrior


def optical_nodes(chip, metrology, grid):
    nodes = []
    for row in chip["attempts"]:
        registered = FlowPair(*row["flow"])
        if row["state"] != "usable" or registered not in grid:
            continue
        actual = FlowPair(*row.get("recorded_flow", row["flow"]))
        if not metrology.covers_flow(actual):
            continue
        diameter = metrology.diameter_um(metrology.width_um * float(row["node"]["mean_ratio"]), actual)
        nodes.append((registered, diameter))
    return sorted(nodes, key=lambda node: node[0].q1_ul_min)


def fit_historical_prior(cohort, held_out, metrology, grid, archive_grid):
    donors = [chip for chip in cohort["chips"] if chip["donor_eligible"] and chip["chip"] != held_out]
    slopes, interpolations, used = [], [], []
    targets = [flow.q1_ul_min for flow in grid]
    for donor in donors:
        nodes = optical_nodes(donor, metrology, archive_grid)
        if len(nodes) < 2:
            continue
        flows, diameters = zip(*nodes, strict=True)
        q = [flow.q1_ul_min for flow in flows]
        slopes.append(float(np.polyfit([math.log(flow.ratio) for flow in flows], diameters, 1)[0]))
        interpolations.append(PchipInterpolator(q, diameters, extrapolate=False)(targets))
        used.append(donor["chip"])
    if not slopes:
        raise ValueError("At least one independent corrected donor profile is required")
    scores = []
    for flow in archive_grid:
        choices = [row["state"] == "usable" for chip in donors for row in chip["attempts"]
                   if tuple(row["flow"]) == flow.as_tuple()
                   and row["state"] not in {"excluded_air", "condition_changed", "interrupted"}]
        scores.append((1 + sum(choices)) / (2 + len(choices)))
    quality = np.interp(targets, [flow.q1_ul_min for flow in archive_grid], scores)
    means = []
    for column in zip(*interpolations, strict=True):
        available = [float(value) for value in column if np.isfinite(value)]
        means.append(float(np.mean(available)) if available else None)
    return HistoricalPrior(float(np.median(slopes)), max(1e-6, float(np.std(slopes))), tuple(map(float, quality)),
                           tuple(means), tuple(used), "diameter_um_per_log_flow_ratio")
