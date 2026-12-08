"""Circle fits, washout and confined-drop conservation on all three chips."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from backend.vision.plug_geometry import (
    confined_oblate_equivalent_sphere_diameter_um as oblate_equivalent,
    confined_oblate_projected_diameter_um as oblate_projected,
    confined_oblate_volume_um3 as oblate_volume,
    confined_pancake_equivalent_sphere_diameter_um as equivalent,
    confined_pancake_projected_diameter_um as projected,
    confined_pancake_volume_um3 as volume,
)
from tools.analyze_chip2_pancake_metrology import CAPTURES, DEPTHS, capture
from tools.batch1_metrology_calibration import PAIR
from tools.batch1_metrology_observation import kde_mode
from tools.measure_observation_free_spheres import find_spheres, observation_roi, steady_samples
from tools.offline_sprint_io import ANALYSIS, evenly_spaced, grayscale, png, read, write


GEOMETRIES = {"G1": (volume, equivalent, projected), "G2": (oblate_volume, oblate_equivalent, oblate_projected)}


def annotate_geometry(record):
    d = record.get("projected_um")
    if d is None:
        return
    record["geometry"] = {name: {str(h): dict(equivalent_um=eq(d, h), volume_pl=vol(d, h) / 1000.) for h in DEPTHS}
                          for name, (vol, eq, _) in GEOMETRIES.items()}
    a, b = (record["geometry"][name]["50.0"] for name in GEOMETRIES)
    record["g1_minus_g2_equivalent_um"] = a["equivalent_um"] - b["equivalent_um"]
    record["g1_minus_g2_volume_pl"] = a["volume_pl"] - b["volume_pl"]
    if "projected_ci95_um" in record:
        record["g2_equivalent_ci95_um"] = [oblate_equivalent(v) for v in record["projected_ci95_um"]]


def _stats(frames, rng, draws=0):
    values = np.concatenate(frames) if frames else np.array([])
    if not len(values):
        return dict(frames=len(frames), nonempty_frames=0, objects=0)
    center = float(np.median(values))
    cv = float(100 * np.std(values) / np.mean(values))
    bins, edges = np.histogram(values, bins=np.arange(30., max(126., values.max() + 2), 1.5))
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks
    density = gaussian_filter1d(bins.astype(float), 1.)
    peaks = find_peaks(density, prominence=.10 * density.max(), distance=5)[0]
    record = dict(frames=len(frames), nonempty_frames=sum(bool(len(x)) for x in frames), objects=len(values),
                  projected_um=center, mean_um=float(values.mean()), sd_um=float(values.std(ddof=1)) if len(values)>1 else 0.,
                  cv_percent=cv, kde_um=kde_mode(values) if len(values)>1 else center,
                  modes_um=((edges[peaks] + edges[peaks + 1]) / 2).tolist(),
                  volume_pl=volume(center)/1000., equivalent_um=equivalent(center),
                  sphere_volume_bias_percent=100 * (math.pi * center**3 / (6 * volume(center)) - 1),
                  depths={str(h): dict(equivalent_um=equivalent(center,h), volume_pl=volume(center,h)/1000.) for h in DEPTHS})
    if draws:
        samples = []
        for indices in rng.integers(0, len(frames), size=(draws, len(frames))):
            data = np.concatenate([frames[i] for i in indices])
            if data.size:
                samples.append(float(np.median(data)))
        record["frame_bootstrap_projected_samples_um"] = samples
        record["projected_ci95_um"] = np.quantile(samples,[.025,.975]).tolist()
        record["equivalent_ci95_um"] = [equivalent(x) for x in record["projected_ci95_um"]]
    annotate_geometry(record)
    return record


def analyze_observation(key, path, output, factor):
    rows = steady_samples(path,0.,180.,2.)
    scene = [grayscale(path / row["image"]) for row in evenly_spaced(rows, 25)]
    roi, walls = observation_roi(scene,430./factor)
    rng = np.random.default_rng(1208)
    records = []
    for row in rows:
        raw = grayscale(path / row["image"])
        # The linear gain is used for normalized relief strength and gradient
        # qualification. Geometry coordinates stay in the raw sensor frame.
        multiplier = min(5., 110. / max(1., float(np.median(raw))))
        analysis = np.uint8(np.minimum(raw.astype(float)*multiplier,255.))
        circles = [asdict(c) for c in find_spheres(analysis,roi,(9,42))]
        records.append(dict(image=row["image"], t=row["elapsed_s"], circles=circles, gain_for_fit=multiplier))
    def selected(a,b):
        return [row for row in records if a <= row["t"] < b]
    def measurements(rows, side=None):
        midpoint = float(roi[:,0].mean())
        return [np.array([2*c["radius"]*factor for c in row["circles"] if c["status"]=="accepted"
                          and (side is None or (c["x"] >= midpoint) == side)]) for row in rows]

    windows = [dict(bounds_s=[t,t+20], whole=_stats(measurements(selected(t,t+20)),rng),
                    inlet=_stats(measurements(selected(t,t+20),True),rng),
                    outlet=_stats(measurements(selected(t,t+20),False),rng)) for t in range(0,180,20)]
    steady_rows = selected(100,180)
    steady_values = measurements(steady_rows)
    steady = _stats(steady_values,rng,600)
    overlays = []
    for row in evenly_spaced(steady_rows,3):
        raw = grayscale(path / row["image"])
        canvas = cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR)
        cv2.polylines(canvas,[np.rint(roi).astype(np.int32)],True,(255,210,90),1)
        for c in row["circles"]:
            if c["status"] in ("duplicate_relief_peak", "roi_boundary_truncated"):
                continue
            color = (65,225,90) if c["status"]=="accepted" else (70,70,220)
            cv2.circle(canvas,(round(c["x"]),round(c["y"])),round(c["radius"]),color,1,cv2.LINE_AA)
        cv2.putText(canvas,f"{key} | {row['t']:.1f} s",(16,35),cv2.FONT_HERSHEY_SIMPLEX,.65,(230,230,230),1)
        overlays.append(canvas)
    png(output/"overlays"/f"obs_chip2_{key}.png",np.hstack(overlays))
    return dict(path=str(path), walls=walls, span_um=walls["straight_wall_span_px"]*factor, roi=roi.tolist(),
                steady_bounds_s=[100,180], steady=steady, compare_60_180=_stats(measurements(selected(60,180)),rng),
                washout=windows, frame_candidates=records, steady_values_um=np.concatenate(steady_values).tolist(),
                candidates=dict(Counter(c["status"] for row in records for c in row["circles"])))


def fit_confined_mixture(diameters, height=50., geometry="G1"):
    volume, equivalent, projected = GEOMETRIES[geometry]
    """Likelihood with exact n-volume centers in the observed diameter coordinate."""
    x = np.asarray(diameters)
    def unpack(params):
        d, relative = params[:2]
        logits = np.r_[params[2:],0.]
        weights = np.exp(logits-logsumexp(logits))
        means = np.array([projected(n*volume(d,height),height) for n in (1,2,3)])
        return means,relative,weights
    def loss(params):
        means, relative, weights = unpack(params)
        sd = means*relative
        gauss = np.log(weights[:3]/(np.sqrt(2*np.pi)*sd))-.5*((x[:,None]-means)/sd)**2
        uniform = np.full(len(x), math.log(weights[3]/160.))
        return -float(logsumexp(np.c_[gauss,uniform],axis=1).sum())
    starts = [float(np.clip(k,32,84)) for k in (kde_mode(x),np.quantile(x,.25),48.,56.,64.,72.)]
    fits = [minimize(loss,[d,.04,4.,3.,0.],bounds=((32.,85.),(.012,.10),(-12.,12.),(-12.,12.),(-12.,12.)),
                     method="L-BFGS-B") for d in starts]
    supported = [f for f in fits if unpack(f.x)[2][0] >= .15]
    top = min(supported or fits, key=lambda f:f.fun)
    means, sd, weights = unpack(top.x)
    unconstrained = min(fits,key=lambda f:f.fun)
    return dict(projected_um=float(means[0]), equivalent_um=equivalent(means[0],height),
                volume_pl=volume(means[0],height)/1000, projected_centers_um=means.tolist(),
                weights=weights.tolist(), relative_sd=float(sd), monomer_supported=bool(weights[0]>=.15),
                optimizer_success=bool(top.success), nll=float(top.fun),
                alternate_projected_um=float(unconstrained.x[0]), alternate_nll=float(unconstrained.fun))


def historical_observations(factor):
    past = read(ANALYSIS/"batch1_paired_metrology_20261207"/"observation_audit.json")
    old = read(PAIR/"relief_verified"/"summary.json")["observation"]
    old_width = old["geometry"]
    results = {"1204": dict(projected_um=old["diameter_median_um"],
                            equivalent_um=equivalent(old["diameter_median_um"]), archive_geometry=old_width,
                            span_um=old_width["straight_wall_span_px"] * factor,
                            depths={str(h): equivalent(old["diameter_median_um"], h) for h in DEPTHS},
                            frame_medians_um=old["frame_medians_um"])}
    annotate_geometry(results["1204"])
    for q in ("30","40","50","60","70"):
        row = past[q]
        values = row["steady_diameters_um"]
        window = row["steady_interval_s"]
        if q == "70":
            window = [100,180]
        if q == "70":
            factor = row["span_um"] / row["geometry"]["straight_wall_span_px"]
            values = [2*c["radius"]*factor for frame in row["frame_candidates"]
                      if window[0] <= frame["elapsed_s"] < window[1]
                      for c in frame["circles"] if c["status"]=="accepted"]
        fits = {str(h):fit_confined_mixture(values,h) for h in DEPTHS}
        oblate_fits = {str(h):fit_confined_mixture(values,h,"G2") for h in DEPTHS}
        results["1207_"+q] = dict(**fits["50.0"], heights=fits, g2_heights=oblate_fits,
                                  span_um=row["span_um"], objects=len(values),
                                  bounds_s=window, pooled_projected_median_um=float(np.median(values)),
                                  kde_projected_um=kde_mode(values))
    return results


def run_observation(output: Path, factor: float):
    cv2.setNumThreads(1)
    results = {}
    for key in CAPTURES:
        if key != "70_80":
            results[key] = analyze_observation(key,capture(key,"observation"),output,factor)
            print(key, results[key]["steady"].get("projected_um"),results[key]["steady"].get("cv_percent"),flush=True)
    write(output/"observation_audit.json",dict(chip2=results,historical=historical_observations(factor)))
