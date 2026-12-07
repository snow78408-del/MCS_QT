"""Observation-zone washout and volume-conserving finite mixture analysis."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp

from tools.measure_observation_free_spheres import find_spheres, observation_roi, steady_samples
from tools.offline_sprint_io import evenly_spaced, grayscale, png

FACTORS = np.cbrt(np.arange(1., 4.))
RADIUS_PX = (10, 38)
BACKGROUND_UM = (24., 145.)
MIN_MONOMER_FRACTION = .15
STEADY_START_S = {60: 150., 70: 100.}


def _density(values, center, relative_sd, weights):
    z = values[:, None] / FACTORS
    sd = center * relative_sd
    signal = (np.log(weights[:3]) - np.log(FACTORS * sd * np.sqrt(2 * np.pi))
              - .5 * ((z - center) / sd) ** 2)
    uniform = np.full(len(values), -np.inf)
    inside = (values >= BACKGROUND_UM[0]) & (values <= BACKGROUND_UM[1])
    uniform[inside] = np.log(weights[3] / (BACKGROUND_UM[1] - BACKGROUND_UM[0]))
    return np.c_[signal, uniform]


def _em(values, initial, steps):
    center, relative_sd, weights = initial
    z = values[:, None] / FACTORS
    for _ in range(steps):
        density = _density(values, center, relative_sd, weights)
        members = np.exp(density - logsumexp(density, axis=1, keepdims=True))
        signal = members[:, :3]
        total = signal.sum()
        updated = float(np.clip(np.sum(signal * z) / max(total, 1e-10), 32., 85.))
        sd = np.sqrt(np.sum(signal * (z - updated) ** 2) / max(total, 1e-10))
        spread = float(np.clip(sd / updated, .012, .095))
        new_weights = np.maximum(members.mean(axis=0), 1e-7)
        new_weights /= new_weights.sum()
        change = max(abs(updated - center) / center, abs(spread - relative_sd),
                     np.max(abs(new_weights - weights)))
        center, relative_sd, weights = updated, spread, new_weights
        if change < 1e-6:
            break
    density = _density(values, center, relative_sd, weights)
    return float(logsumexp(density, axis=1).sum()), center, relative_sd, weights


def fit_mixture(values, *, initial=None):
    """EM in D/n^(1/3) coordinates, with shared relative Gaussian width."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 8 or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError("At least eight finite positive diameters are required")
    if initial is None:
        seeds = np.unique(np.r_[np.arange(35., 82., 4.), np.quantile(values, [.15, .35, .55])])
        fits = [_em(values, (seed, .05, np.array([.68, .22, .07, .03])), 120) for seed in seeds]
        best = max(fits, key=lambda row: row[0])
        supported = [row for row in fits if row[3][0] >= MIN_MONOMER_FRACTION]
        fit = max(supported, key=lambda row: row[0]) if supported else best
    else:
        fit = _em(values, (initial["d1_um"], initial["relative_sd"], np.array(initial["weights"])), 60)
        best = fit
    ll, d1, sd, weights = fit
    classes = classify(values, d1, sd, weights)
    dimer = values[classes == 1]
    return dict(d1_um=d1, d2_theory_um=float(d1 * FACTORS[1]),
                d3_theory_um=float(d1 * FACTORS[2]), relative_sd=sd, weights=weights.tolist(),
                d1_volume_pl=float(math.pi * d1 ** 3 / 6000.),
                coalesced_fraction=float((weights[1] + weights[2]) / max(1e-12, sum(weights[:3]))),
                dimer_only_fraction=float(weights[1] / max(1e-12, sum(weights[:3]))),
                dimer_observed_median_um=float(np.median(dimer)) if len(dimer) else None,
                dimer_observed_count=int(len(dimer)), log_likelihood=ll,
                monomer_supported=bool(weights[0] >= MIN_MONOMER_FRACTION),
                unconstrained_optimum=dict(d1_um=best[1], weights=best[3].tolist(), log_likelihood=best[0]))


def classify(values, center, sd, weights):
    return np.argmax(_density(np.asarray(values), center, sd, np.asarray(weights)), axis=1)


def kde_mode(values, step=.1):
    """Gaussian KDE evaluated on a fine binned grid using Scott bandwidth."""
    values = np.asarray(values, dtype=float)
    lo, hi = np.floor(values.min() - 4), np.ceil(values.max() + 4)
    grid = np.arange(lo, hi + step, step)
    counts = np.bincount(np.rint((values - lo) / step).astype(int), minlength=len(grid))
    bandwidth = max(step, float(np.std(values, ddof=1) * len(values) ** (-.2)))
    return float(grid[np.argmax(gaussian_filter1d(counts.astype(float), bandwidth / step))])


def summarize(frame_values, *, bootstrap=0, seed=20261207):
    if not frame_values:
        return dict(frames=0, frames_with_spheres=0, spheres=0)
    values = np.concatenate(frame_values)
    counts = dict(frames=len(frame_values), frames_with_spheres=sum(bool(len(v)) for v in frame_values),
                  spheres=len(values))
    if len(values) < 8:
        return counts
    fit = fit_mixture(values)
    fit.update(counts, kde_mode_um=kde_mode(values), unseparated_median_um=float(np.median(values)),
               all_cv_percent=float(100 * values.std(ddof=1) / values.mean()),
               d1_cv_percent=100 * fit["relative_sd"])
    fit["dimer_peak_delta_um"] = (fit["dimer_observed_median_um"] - fit["d2_theory_um"]
                                  if fit["dimer_observed_median_um"] is not None else None)
    fit["unseparated_bias_um"] = fit["unseparated_median_um"] - fit["d1_um"]
    fit["unseparated_volume_bias_percent"] = 100 * ((fit["unseparated_median_um"] / fit["d1_um"]) ** 3 - 1)
    if bootstrap:
        rng = np.random.default_rng(seed)
        points = []
        for indices in rng.integers(0, len(frame_values), size=(bootstrap, len(frame_values))):
            sample = np.concatenate([frame_values[i] for i in indices])
            if len(sample) >= 8:
                boot = fit_mixture(sample, initial=fit)
                if not boot["monomer_supported"]:
                    boot = fit_mixture(sample)
                points.append([boot["d1_um"], kde_mode(sample), np.median(sample),
                               boot["coalesced_fraction"], boot["d1_volume_pl"]])
        if points:
            ci = np.quantile(points, [.025, .975], axis=0).T
            fit["frame_bootstrap_95"] = dict(zip(
                ("d1_um", "kde_mode_um", "unseparated_median_um", "coalesced_fraction", "d1_volume_pl"),
                ci.tolist(), strict=True))
            fit["frame_bootstrap_replicates"] = len(points)
    return fit


def _values(row, scale, side=None):
    return np.asarray([2 * c["radius"] * scale for c in row["circles"]
                       if c["status"] == "accepted" and (side is None or (c["x"] >= row["side_split_x"]) == side)])


def analyze_observation(capture: Path, output: Path, q1: int, scale: float, *,
                        partial=False, cached=None, steady_start_s: float | None = None):
    end = 98. if partial else 180.
    start = steady_start_s if steady_start_s is not None else (60. if partial else STEADY_START_S.get(q1, 60.))
    if (isinstance(start, bool) or not math.isfinite(start) or not 0. <= start < end):
        raise ValueError("Observation steady window must start within the capture")
    steady = (start, end)
    samples = steady_samples(capture, 0., end, 2.)
    if cached is None:
        roi_samples = evenly_spaced(samples, 29)
        roi, geometry = observation_roi([grayscale(capture / r["image"]) for r in roi_samples], 430. / scale)
        split = float(roi[:, 0].mean())
        rows = []
        for row in samples:
            gray = grayscale(capture / row["image"])
            circles = [asdict(c) for c in find_spheres(gray, roi, RADIUS_PX)]
            rows.append(dict(image=row["image"], elapsed_s=row["elapsed_s"], side_split_x=split, circles=circles))
    else:
        roi, geometry = np.asarray(cached["roi_polygon"], np.float32), cached["geometry"]
        rows = cached["frame_candidates"]
    rejects = Counter(c["status"] for row in rows for c in row["circles"])

    def select(a, b):
        return [row for row in rows if a <= row["elapsed_s"] < b]

    def stats(a, b, bootstrap=0, side=None):
        return summarize([_values(row, scale, side) for row in select(a, b)], bootstrap=bootstrap, seed=20261207 + q1)

    slices = []
    for start in range(0, int(end), 30):
        finish = min(end, start + 30.)
        slices.append(dict(bounds=[start, finish], all=stats(start, finish),
                           left_outlet=stats(start, finish, side=False),
                           right_inlet=stats(start, finish, side=True)))
    fit = stats(*steady, bootstrap=300)
    chosen = select(*steady)
    if not chosen:
        raise ValueError("No sampled frames in the configured observation steady window")
    values = np.concatenate([_values(r, scale) for r in chosen])
    if "d1_um" in fit and chosen:
        examples = evenly_spaced(chosen, 3)
        tiles = []
        for row in examples:
            canvas = cv2.cvtColor(grayscale(capture / row["image"]), cv2.COLOR_GRAY2BGR)
            cv2.polylines(canvas, [np.rint(roi).astype(np.int32)], True, (205, 205, 205), 1)
            for c in row["circles"]:
                if c["status"] == "duplicate_relief_peak":
                    continue  # Recorded in the denominator without obscuring the accepted fit.
                color = (40, 40, 240)
                center = (round(c["x"]), round(c["y"]))
                if c["status"] == "accepted":
                    component = classify([2 * c["radius"] * scale], fit["d1_um"], fit["relative_sd"], fit["weights"])[0]
                    color = ((65, 220, 75), (28, 166, 255), (255, 145, 25), (185, 185, 185))[component]
                cv2.circle(canvas, center, round(c["radius"]), color, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"Q1={q1}  t={row['elapsed_s']:.1f} s", (16, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, .64, (240, 240, 240), 1, cv2.LINE_AA)
            tiles.append(canvas)
        name = f"obs_{q1}_classified{'_partial' if partial else ''}.png"
        render_path = output / "overlays" / name
        if cached is not None:
            render_path.unlink(missing_ok=True)
        png(render_path, np.hstack(tiles))
    span = geometry["straight_wall_span_px"]
    return dict(capture=str(capture), geometry=geometry, roi_polygon=roi.tolist(), span_um=span * scale,
                radius_range_px=list(RADIUS_PX), period_s=2., steady_interval_s=list(steady),
                steady=fit, washout_30s=slices, comparison=(stats(60., min(end, 150.)) if q1 == 60
                                                           else stats(120., end)),
                rejected_and_accepted=dict(rejects), frame_candidates=rows, steady_diameters_um=values.tolist())
