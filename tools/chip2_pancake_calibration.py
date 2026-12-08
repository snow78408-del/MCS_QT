"""Freeze the Chip 2 split before fitting and score the historical chips unchanged."""
from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares, minimize_scalar
from scipy.signal import find_peaks

from backend.vision.plug_geometry import effective_area_px2
from tools.analyze_chip2_pancake_metrology import DEPTHS
from tools.batch1_metrology_calibration import _blind_case
from tools.chip2_pancake_observation import GEOMETRIES
from tools.offline_sprint_io import ANALYSIS, read, write

TRAIN = ("30_80", "50_80", "60_80")
CHIP2 = ("30_80", "40_80", "50_80", "50_40", "50_20", "60_80")
MODELS = ("M0_no_blur", "M1_mean_velocity", "M2_joint_blur_film", "M4_80_40", "M4_80_40_20")
ARMS = ("default", "route1", "cap_10", "cap_50")
ARCHIVE = "calibrated_metrology_pancake_v2.json"
RECOMMENDED_MODEL = "M2_joint_blur_film"


def _short_arm(generation, arm):
    frames = [row[arm]["lengths_um"] for row in generation["frames"]]
    values = [v for frame in frames for v in frame]
    lo, hi = np.quantile(values, [.02, .98])
    edges = np.arange(math.floor(lo) - 2, math.ceil(hi) + 3, 1.)
    counts, _ = np.histogram(values, bins=edges)
    smooth = gaussian_filter1d(counts.astype(float), 2.)
    peaks, _ = find_peaks(smooth, prominence=.16 * smooth.max(), distance=12)
    cut = None
    if len(peaks) > 1:
        valley = peaks[0] + np.argmin(smooth[peaks[0]:peaks[1]+1])
        cut = float(edges[valley + 1])
    short = [float(np.median(eligible)) for frame in frames
             if (eligible := [v for v in frame if cut is None or v < cut])]
    all_values = generation["arms"][arm]
    return dict(median=float(np.median(short)), frame_medians=short, objects=sum(cut is None or v < cut for v in values),
                mode_positions_um=(edges[peaks] + .5).tolist(), split_at_um=cut,
                method="Lower resolved mode below intermode density valley" if cut is not None else
                       "One supported peak, full accepted frame medians")


def cases_from_audits(generation, observation, factor):
    cases = {}
    for key in CHIP2:
        generated, observed = generation["chip2"][key], observation["chip2"][key]["steady"]
        cases[key] = dict(flow=generated["readback"], width_um=generated["walls"]["span_um"],
                          exposure_us=float(key.split("_")[1]), opt=generated["arms"], truth=observed,
                          geometry_status=generated["walls"]["status"], group="chip2")
    old = _blind_case(factor)
    cases["1204"] = dict(flow=old["flow"], width_um=old["width"], exposure_us=80., opt=old["arms"],
                        truth=observation["historical"]["1204"], group="clean_blind_1204",
                        geometry_status=old["geometry_status"], note=old["note"])
    legacy = read(ANALYSIS / "batch1_paired_metrology_20261207" / "generation_audit.json")["results"]
    for key in ("30", "40", "50", "60", "70"):
        previous = legacy[key]
        for short in (False, True):
            suffix = "_short" if short else ""
            case_id = "1207_" + key
            truth = observation["historical"][case_id]
            cases[case_id + suffix] = dict(flow=previous["readback"], width_um=previous["wall"]["span_um"],
                                          exposure_us=80., truth=truth, group="stress_1207" + suffix,
                                          geometry_status=previous["wall"]["status"],
                                          opt={arm: _short_arm(previous, arm) if short else previous["arms"][arm]
                                               for arm in ("default", "route1")})
    return cases


def apparent(case, arm):
    return case["opt"].get(arm, {}).get("median")


def geometric_inputs(case, h, scale_multiplier, width_mode):
    w = case["width_um"] * scale_multiplier if width_mode == "measured" else 50.
    t = case["exposure_us"]
    v = sum(case["flow"]) * (1e3 / 60) / (w * h)
    cross = effective_area_px2(h, w)
    return w, t, v, cross


def truth_projected(case, h, scale_multiplier=1.):
    if case["group"].startswith("stress"):
        family = "heights" if case.get("geometry", "G1") == "G1" else "g2_heights"
        value = case["truth"][family][str(h)]["projected_um"]
    else:
        value = case["truth"]["projected_um"]
    return value * scale_multiplier


def reference_volume(case, h, multiplier=1.):
    return GEOMETRIES[case.get("geometry", "G1")][0](truth_projected(case, h, multiplier), h)


def reference_diameter(case, h, multiplier=1.):
    return math.cbrt(6. * reference_volume(case, h, multiplier) / math.pi)


def _fit(case_map, keys, arm, model, *, height=50., multiplier=1., width_mode="nominal",
         reference_height=None, film_upper=1.05):
    observed_height = height if reference_height is None else reference_height
    areas, reduced, travel, target = [], [], [], []
    for key in keys:
        case = case_map[key]
        w, t, v, area = geometric_inputs(case, height, multiplier, width_mode)
        areas.append(area)
        reduced.append(apparent(case, arm) * multiplier - w / 3.)
        travel.append(v * t)
        target.append(reference_diameter(case, observed_height, multiplier))
    a, l, d, target = map(np.asarray, (areas, reduced, travel, target))

    def predict(k, film, offset):
        return np.cbrt(np.maximum(1e-6, (6. / math.pi) * a * (l - k * d - offset) * film))

    if model in MODELS[:3]:
        def fixed(k):
            z = predict(k, 1., 0.)
            factor = float(np.clip(np.dot(z, target) / np.dot(z, z), np.cbrt(.50), np.cbrt(film_upper)))
            return float(np.sum((factor * z - target)**2)), factor**3
        if model == MODELS[2]:
            fit = minimize_scalar(lambda k: fixed(k)[0], bounds=(.80, 1.50), method="bounded")
            k = min((.80, float(fit.x), 1.50), key=lambda value: fixed(value)[0])
        else:
            k = float(model == MODELS[1])
        loss, film = fixed(k)
        return dict(kappa=k, c_film=film, endpoint_offset_um=0., training_sse_um2=loss)

    anchor_keys = ("50_80", "50_40") if model == MODELS[3] else ("50_80", "50_40", "50_20")
    exposure_rows = [case_map[k] for k in anchor_keys]
    anchor_inputs = [geometric_inputs(c, height, multiplier, width_mode) for c in exposure_rows]
    xs = np.asarray([t * v for _, t, v, _ in anchor_inputs])
    times = np.asarray([c["exposure_us"] for c in exposure_rows])
    ys = np.asarray([apparent(c, arm) * multiplier for c in exposure_rows])
    volumes = np.asarray([reference_volume(c, observed_height, multiplier) for c in exposure_rows])
    anchor_area = np.asarray([area for _, _, _, area in anchor_inputs])

    def slope(x, y):
        z = x - x.mean()
        return float(z @ y / (z @ z))

    def anchor(film):
        adjusted = ys - (volumes - volumes[0]) / (film * anchor_area)
        return slope(xs, adjusted), adjusted

    def fit_residual(parameters):
        film, offset = parameters
        k, _ = anchor(film)
        return predict(np.clip(k, .25, 1.50), film, offset) - target

    result = least_squares(fit_residual, (.78, 12.), bounds=((.50, -10.), (film_upper, 40.)),
                           xtol=1e-10, ftol=1e-10, gtol=1e-10)
    film, offset = map(float, result.x)
    unbounded, adjusted = anchor(film)
    k = float(np.clip(unbounded, .25, 1.50))
    raw_slope, drift_slope = slope(times, ys), slope(times, adjusted)
    return dict(kappa=k, c_film=film, endpoint_offset_um=offset,
                training_sse_um2=float(np.sum(result.fun**2)), anchor_keys=anchor_keys,
                anchor_readback_um_per_us=[float(x / t) for x, t in zip(xs, times)],
                raw_kappa=slope(xs, ys), unbounded_drift_corrected_kappa=unbounded, raw_slope_um_per_us=raw_slope,
                drift_corrected_slope_um_per_us=drift_slope, raw_0us_um=float(ys.mean() - times.mean() * raw_slope),
                drift_corrected_0us_um=float(adjusted.mean() - times.mean() * drift_slope),
                anchor_volume_pl=(volumes / 1000.).tolist(),
                observed_anchor_lengths_um=ys.tolist(), drift_corrected_anchor_lengths_um=adjusted.tolist(),
                at_parameter_bound=min(k - .25, 1.50 - k, film - .50, film_upper - film, offset + 10., 40. - offset) < 1e-5)


def _error(case, arm, model_params, *, height=50., multiplier=1., width_mode="nominal", reference_height=None):
    observed_height = height if reference_height is None else reference_height
    project = truth_projected(case, observed_height, multiplier)
    reference = reference_diameter(case, observed_height, multiplier)
    length = apparent(case, arm)
    if length is None:
        return dict(reference_um=reference, predicted_um=None, signed_um=None, absolute_um=None,
                    relative_percent=None, volume_relative_percent=None, reason="No accepted arm measurement")
    w, t, v, cross = geometric_inputs(case, height, multiplier, width_mode)
    blur = model_params["kappa"] * v * t
    corrected = length * multiplier - blur - model_params["endpoint_offset_um"]
    effective = corrected - w / 3.
    if effective <= 0:
        return dict(reference_um=reference, predicted_um=None, signed_um=None, absolute_um=None,
                    relative_percent=None, volume_relative_percent=None, reason="Below two-endcap volume domain")
    estimate = math.cbrt(6. / math.pi * cross * effective * model_params["c_film"])
    return dict(predicted_um=estimate, projected_reference_um=project, reference_um=reference,
                signed_um=estimate - reference, absolute_um=abs(estimate-reference),
                relative_percent=100. * (estimate / reference - 1.),
                volume_relative_percent=100. * ((estimate / reference)**3 - 1.),
                axial_apparent_um=length * multiplier, axial_blur_um=blur, axial_corrected_um=corrected,
                width_um=w, height_um=height)


def _resampled(cases, arm, rng):
    sample = {}
    for key, case in cases.items():
        optical = case["opt"].get(arm)
        if optical is None or not optical.get("frame_medians"):
            sample[key] = case
            continue
        collection = case["truth"].get("frame_bootstrap_projected_samples_um")
        legacy = case["truth"].get("frame_medians_um")
        truth = case["truth"]
        if collection:
            truth = dict(truth, projected_um=float(rng.choice(collection)))
        elif legacy:
            truth = dict(truth, projected_um=float(np.median(rng.choice(legacy, len(legacy)))))
        lengths = optical["frame_medians"]
        optical = dict(optical, median=float(np.median(rng.choice(lengths, len(lengths)))))
        sample[key] = dict(case, opt=dict(case["opt"], **{arm: optical}), truth=truth)
    return sample


def _evaluate(cases, arm, *, width_mode="nominal", uncertainty=0.):
    if any(apparent(cases[k], arm) is None for k in TRAIN):
        return {"status": "not_estimable", "missing_training": [k for k in TRAIN if apparent(cases[k], arm) is None]}
    records = {}
    for model in MODELS:
        required = ("50_80", "50_40", "50_20") if model == MODELS[4] else ("50_80", "50_40")
        if model.startswith("M4") and any(apparent(cases[k], arm) is None for k in required):
            records[model] = dict(status="not_estimable", missing_anchors=[k for k in required if apparent(cases[k], arm) is None])
            continue
        params = _fit(cases, TRAIN, arm, model, width_mode=width_mode)
        by_case = {key: _error(case, arm, params, width_mode=width_mode) for key, case in cases.items()}
        for key, row in by_case.items():
            row["role"] = "train" if key in TRAIN else (
                "exposure_anchor" if key in params.get("anchor_keys", ()) else "blind")
            row["depth_fixed_calibration"] = {str(h): _error(cases[key], arm, params, height=h, width_mode=width_mode)
                                              for h in DEPTHS}
            row["scale_only_signed_um"] = [
                _error(cases[key], arm, params, multiplier=f, width_mode=width_mode)["signed_um"]
                for f in (1. - uncertainty, 1. + uncertainty)]
        if uncertainty:
            rng = np.random.default_rng(20261208)
            draws = {key: [] for key in cases}
            for _ in range(300):
                sampled = _resampled(cases, arm, rng)
                multiplier = float(rng.normal(1., uncertainty))
                refit = _fit(sampled, TRAIN, arm, model, multiplier=multiplier, width_mode=width_mode)
                for key, case in sampled.items():
                    signed = _error(case, arm, refit, multiplier=multiplier, width_mode=width_mode)["signed_um"]
                    if signed is not None:
                        draws[key].append(signed)
            for key, values in draws.items():
                by_case[key]["frame_and_scale_bootstrap_signed_um_ci95"] = (
                    np.quantile(values, [.025, .975]).tolist() if values else None)
        records[model] = dict(parameters=params, by_case=by_case,
                              training_mae_um=float(np.mean([by_case[key]["absolute_um"] for key in TRAIN])))
    return records


def _loocv(cases):
    keys = ("30_80", "40_80", "50_80", "60_80")
    results = {}
    for held in keys:
        train = [k for k in keys if k != held]
        results[held] = {}
        for model in MODELS:
            if held == "50_80" and model.startswith("M4"):
                results[held][model] = dict(status="not_estimable_with_frozen_anchor",
                                             reason="Whole-flow exclusion removes every 50/20 exposure anchor")
            else:
                params = _fit(cases, train, "default", model)
                results[held][model] = dict(train=train, **_error(cases[held], "default", params))
    return results


def _pitch(generation, observation, geometry="G1"):
    records = {}
    for key in CHIP2:
        gen = generation["chip2"][key]
        measured = gen["pitch"]["endpoint_midpoint_pitch_px"]
        spacing = measured["median"]
        if spacing is None:
            records[key] = dict(pairs=0)
            continue
        q1, q2 = gen["readback"]
        observed = observation["chip2"][key]["steady"]
        volume_pl = observed["geometry"][geometry]["50.0"]["volume_pl"]
        drop_hz = q2 * 1e6 / 60. / volume_pl
        velocity = spacing * drop_hz / 1000.
        mean = (q1 + q2) * 1e6 / (60. * 2500.)
        records[key] = dict(pitch_um=spacing, pairs=measured["objects"], frames=measured["nonempty_frames"],
                            pitch_iqr_um=measured["iqr"], drop_frequency_hz=drop_hz,
                            velocity_mm_s=velocity, mean_mm_s=mean, kappa_pitch=velocity / mean, volume_pl=volume_pl,
                            assumption="All dispersed flow enters complete droplets at measured observation volume")
    return records


def run_calibration(output, factor, uncertainty):
    generation, observation = (read(output / f"{kind}_audit.json") for kind in ("generation", "observation"))
    cases = cases_from_audits(generation, observation, factor)
    comparisons = {}
    for geometry in GEOMETRIES:
        view = {k: dict(c, geometry=geometry) for k, c in cases.items()}
        model_sets = {arm: _evaluate(view, arm, uncertainty=uncertainty / factor if arm == "default" else 0.)
                      for arm in ARMS}
        comparisons[geometry] = dict(models=model_sets["default"], optical_comparison=model_sets,
                                     width_sensitivity=_evaluate(view, "default", width_mode="measured"),
                                     loocv=_loocv(view), pitch=_pitch(generation, observation, geometry),
                                     refit_heights={str(h): {m: _fit(view, TRAIN, "default", m, height=h) for m in MODELS}
                                                    for h in DEPTHS})
    record = dict(train=TRAIN, geometries=comparisons,
                  scale_um_per_px=factor, scale_uncertainty_um_per_px=uncertainty,
                  geometry={key: dict(width_um=case["width_um"], status=case["geometry_status"])
                            for key, case in cases.items()},
                  uncertainty_scope="Frame resampling and scale include refit. Historical stress mixture and depth "
                                    "are distinct model sensitivities. Cross-chip systematic is reported as blind residual.")
    write(output / "metrology_models.json", record)
    write_recommended_archive(output, record)


def write_recommended_archive(output, models):
    fit = models["geometries"]["G1"]["models"][RECOMMENDED_MODEL]
    archive = dict(schema_version=2, acceptance_status="pending_architect_review",
                   physical_diameter_validated=False, observation_geometry="confined_pancake_50um",
                   scale_um_per_px=models["scale_um_per_px"], manifest_sha256=None,
                   recommended_model=dict(name=RECOMMENDED_MODEL,
                                          **{k: fit["parameters"][k] for k in ("kappa", "c_film", "endpoint_offset_um")}),
                   applicability=dict(exposure_us=80, channel_um=[50,50], q2_ul_min=20, q1_range=[30,60]),
                   training=TRAIN, calibration_family="Chip 2, December 8, 2026",
                   error_summary={k: {f: fit["by_case"][k][f] for f in ("signed_um", "relative_percent", "volume_relative_percent")}
                                  for k in ("40_80", "1204")},
                   release_scope="Review only. Nominal 50 um duct and fixed 80 us exposure.")
    write(output / ARCHIVE, archive)


def run_geometry_consistency(output, factor):
    generation, observation = (read(output / f"{kind}_audit.json") for kind in ("generation", "observation"))
    cases = cases_from_audits(generation, observation, factor)
    result = {}
    for geometry in GEOMETRIES:
        view = {k: dict(c, geometry=geometry) for k, c in cases.items()}
        pitch = _pitch(generation, observation, geometry)
        rows = {}
        for model in MODELS[3:]:
            sensitivity = {}
            for h in (47., 48., 50.):
                for upper in (.999, 1.05):
                    params = _fit(view, TRAIN, "default", model, reference_height=h, film_upper=upper)
                    scores = {key: _error(case, "default", params, reference_height=h)
                              for key, case in view.items()}
                    implied = {key: float(view[key]["flow"][1] * params["kappa"] / row["kappa_pitch"])
                               for key, row in pitch.items() if row.get("kappa_pitch")}
                    sensitivity[f"obs_h{h:g}_film_max{upper:g}"] = dict(parameters=params, errors=scores,
                                                                        apparent_q2_proxy_ul_min=implied)
            rows[model] = sensitivity
        result[geometry] = rows
    write(output/"geometry_consistency.json",dict(
        results=result, scope="Vary observation effective height only. Generation duct height remains 50 um. "
                              "Effective optical blur is not an independent tracer velocity. Implied flow is a "
                              "diagnostic for treating the two coefficients as interchangeable."))
