"""Frozen split metrology, uncertainty propagation and batch provenance."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from backend.vision.plug_geometry import effective_area_px2, motion_blur_length_um
from tools.offline_sprint_io import (
    ANALYSIS, DEFAULT_REGISTRY, EXPERIMENTS, GENERATION, OBSERVATION, ROOT, ROUTE_PROTOCOL, SCALE_FILE,
    digest, hashes, json_sha256, read, seal, write,
)

PAIR = ANALYSIS / "observation_pair_50p51_20261205"
TRAIN = ("30", "50", "70")
HOLDOUT = ("40", "60", "1204")
DEPTHS = (45., 50., 55.)
EXPOSURE_S = 80e-6
MODELS = ("M0_no_blur", "M1_mean_velocity", "M2_joint_blur_film", "M3_measured_width")
FROZEN_SPEC = ROOT / "docs/codex_task_batch1_metrology_and_live_readiness_20261207.md"


def _blind_case(scale):
    """Historical hand-wall result used only as the before-remeasurement comparison."""
    obs_path = PAIR / "relief_verified" / "summary.json"
    gen_path = PAIR / "generation_route1_comparison" / "summary.json"
    obs, gen = read(obs_path), read(gen_path)
    frames = read(gen_path.with_name("generation_frames.json"))
    axial = obs["generation"]["axial_rectified_to_source_scale"]
    readback = read(GENERATION / "session_summary.json")["pump_setpoints_ul_min"]
    arm_results = {}
    for arm, previous in (("default", "old"), ("route1", "route1")):
        lengths = [[(b - a) * axial * scale for a, b in row["arms"][previous]["intervals"]] for row in frames]
        medians = [float(np.median(x)) for x in lengths if x]
        arm_results[arm] = dict(median=gen["arms"][previous]["median_length_px"] * scale, frame_medians=medians)
    validation = obs["observation"]
    return dict(flow=[readback["q1"], readback["q2"]], width=gen["geometry"]["span_px"] * scale,
                d1=validation["diameter_median_um"], observation_frame_medians=validation["frame_medians_um"],
                arms=arm_results, group="independent_1204",
                geometry_status=gen["geometry"]["status"],
                note="Sealed independent single-flow optical source. Its archived generation P0 status is retained.")


def _arrays(rows, arm, model, *, depth=50., scale_multiplier=1., resampled=None):
    width = np.asarray([r["width"] * scale_multiplier if model == MODELS[3] else 50. for r in rows])
    length = np.asarray([r["arms"][arm]["median"] for r in rows] if resampled is None else resampled)
    flow_total = np.asarray([sum(r["flow"]) for r in rows])
    area = np.asarray([effective_area_px2(depth, w) for w in width])
    travel = flow_total * (1e9 / 60.) * EXPOSURE_S / (width * depth)
    return length * scale_multiplier, width, area, travel


def _base(inputs, slip):
    length, width, area, travel = inputs
    return area * (length - slip * travel - width / 3.) * (6. / np.pi)


def _predictions(inputs, slip, film):
    values = _base(inputs, slip) * film
    return np.cbrt(np.where(values > 0, values, np.nan))


def _fit(inputs, target, model):
    def fitted(slip):
        base = _base(inputs, slip)
        if np.any(base <= 0):
            return math.inf, math.nan
        nominal = np.cbrt(base)
        m = float(nominal @ target / (nominal @ nominal))
        if model in MODELS[2:]:
            m = float(np.clip(m, np.cbrt(.50), np.cbrt(1.05)))
        return float(np.sum((m * nominal - target) ** 2)), m ** 3

    if model in MODELS[:2]:
        slip = float(model == MODELS[1])
    else:
        length, width, _, travel = inputs
        upper = min(1.50, float(np.min((length - width / 3.) / travel)) - 1e-7)
        if upper < .80:
            raise ValueError(f"{model} has no physically feasible training solution")
        result = minimize_scalar(lambda k: fitted(k)[0], bounds=(.80, upper), method="bounded",
                                 options={"xatol": 1e-11})
        slip = min((.80, float(result.x), upper), key=lambda k: fitted(k)[0])
    loss, film = fitted(slip)
    if not math.isfinite(loss):
        raise ValueError(f"{model} has invalid corrected training lengths")
    return dict(kappa=slip, c_film=film, training_sse_um2=loss,
                parameter_at_boundary=model in MODELS[2:] and (
                    abs(slip - .80) < 1e-5 or abs(slip - 1.50) < 1e-5
                    or min(abs(film - .50), abs(film - 1.05)) < 1e-5))


def _prediction_rows(rows, ids, arm, model, params):
    base = _arrays(rows, arm, model)
    values = _predictions(base, params["kappa"], params["c_film"])
    result = {}
    for index, (key, point, prediction) in enumerate(zip(ids, rows, values, strict=True)):
        target = point["d1"]
        entry = dict(reference_um=target, apparent_um=float(base[0][index]),
                     blur_um=float(base[3][index] * params["kappa"]), group=point["group"])
        if np.isfinite(prediction):
            entry.update(predicted_um=float(prediction), signed_um=float(prediction - target),
                         absolute_um=float(abs(prediction - target)),
                         relative_percent=float(100 * (prediction / target - 1.)),
                         volume_relative_percent=float(100 * ((prediction / target) ** 3 - 1.)))
        else:
            entry.update(predicted_um=None, signed_um=None, absolute_um=None, relative_percent=None,
                         volume_relative_percent=None, invalid_reason="deblurred_length_below_endcap")
        depth_predictions = []
        for depth in DEPTHS:
            d = _predictions(_arrays([point], arm, model, depth=depth), params["kappa"], params["c_film"])[0]
            depth_predictions.append(float(d) if np.isfinite(d) else None)
        result[key] = dict(entry, depth_45_50_55_um=depth_predictions)
    return result


def evaluate(cases, train, test, *, arm="default", uncertainty_draws=0, scale_u_rel=0., seed=1207):
    records = {}
    keys = list(dict.fromkeys([*train, *test]))
    all_rows = [cases[k] for k in keys]
    indices = [keys.index(k) for k in train]
    training = [cases[key] for key in train]
    observations = np.asarray([r["d1"] for r in training])
    rng = np.random.default_rng(seed)
    for model in MODELS:
        parameters = _fit(_arrays(training, arm, model), observations, model)
        predictions = _prediction_rows(all_rows, keys, arm, model, parameters)
        if uncertainty_draws:
            error_draws = {d: [] for d in DEPTHS}
            parameter_draws = []
            for _ in range(uncertainty_draws):
                shared = float(rng.normal(1., scale_u_rel))
                lengths = [float(np.median(rng.choice(row["arms"][arm]["frame_medians"],
                                                      len(row["arms"][arm]["frame_medians"]))))
                           for row in all_rows]
                targets = []
                for row in all_rows:
                    if "observation_frame_medians" in row:
                        sample = row["observation_frame_medians"]
                        centers = np.median(rng.choice(sample, len(sample))) - np.median(sample)
                        targets.append(float((row["d1"] + centers) * shared))
                    else:
                        lo, hi = row["d1_ci"]
                        targets.append(float((row["d1"] + rng.normal(0, (hi - lo) / 3.92)) * shared))
                try:
                    draw = _fit(_arrays(training, arm, model, scale_multiplier=shared,
                                        resampled=[lengths[i] for i in indices]),
                                np.asarray(targets)[indices], model)
                except ValueError:
                    continue
                parameter_draws.append([draw["kappa"], draw["c_film"]])
                for depth in DEPTHS:
                    inp = _arrays(all_rows, arm, model, depth=depth, scale_multiplier=shared, resampled=lengths)
                    error_draws[depth].append(_predictions(inp, draw["kappa"], draw["c_film"]) - targets)
            if parameter_draws:
                parameters["frame_scale_param_95"] = np.quantile(parameter_draws, [.025, .975], axis=0).T.tolist()
            for index, key in enumerate(keys):
                intervals = {}
                for depth, draws in error_draws.items():
                    column = np.asarray(draws)[:, index] if draws else np.array([])
                    valid = column[np.isfinite(column)]
                    intervals[str(int(depth))] = dict(valid_draws=len(valid), total_draws=uncertainty_draws,
                                                    signed_error_ci_um=np.quantile(valid, [.025, .975]).tolist()
                                                    if len(valid) else None)
                bounds = [v["signed_error_ci_um"] for v in intervals.values() if v["signed_error_ci_um"]]
                predictions[key].update(depth_error_intervals=intervals,
                                        total_depth_envelope_signed_um=[min(x[0] for x in bounds),
                                                                        max(x[1] for x in bounds)] if bounds else None)
        train_abs = [predictions[k]["absolute_um"] for k in train]
        records[model] = dict(train=list(train), test=list(test), parameters=parameters, arms=arm,
                              training_mae_um=float(np.mean(train_abs)), by_case=predictions)
    return records


def _evidence_pool(output):
    first = read(output / "generation_audit.json")
    obs = read(output / "observation_audit.json")
    generation = first["results"]
    cases = {}
    for q, g in generation.items():
        o = obs[q]["steady"]
        if not o["monomer_supported"]:
            raise ValueError(f"Monomer remains unidentified for {q}")
        pitch = g["pitch"]["median"]
        volumetric_hz = g["readback"][1] * 1e6 / 60. / o["d1_volume_pl"]
        mean_speed = sum(g["readback"]) * 1e9 / 60. / 2500.
        cases[q] = dict(flow=g["readback"], width=g["wall"]["span_um"], d1=o["d1_um"], arms=g["arms"],
                        d1_ci=o["frame_bootstrap_95"]["d1_um"], pitch_um=pitch,
                        kappa_pitch=None if pitch is None else volumetric_hz * pitch / mean_speed,
                        kappa_pitch_iqr=None if pitch is None else [
                            volumetric_hz * x / mean_speed for x in g["pitch"]["iqr"]],
                        group={"40": "clean_holdout", "60": "perturbed_holdout"}.get(q, "training"))
    return generation, obs, cases, first["model_hashes"]


def source_hashes(capture_names, model_hashes):
    paths = [FROZEN_SPEC, ROOT / "AGENTS.md", SCALE_FILE, DEFAULT_REGISTRY, ROUTE_PROTOCOL]
    for name in capture_names:
        paths.extend(p for p in (EXPERIMENTS / name).rglob("*") if p.is_file())
    for folder in ("relief_verified", "generation_route1_comparison"):
        source = PAIR / folder
        manifest = source / "manifest.json"
        receipt = read(manifest)
        paths.extend([manifest, source / "summary.json"])
        source_records = {**receipt["inputs"],
                          **{str(source / filename): sha for filename, sha in receipt["outputs"].items()
                             if filename in {"summary.json", "generation_frames.json", "observation_droplets.csv"}}}
        for name, sha in source_records.items():
            path = Path(name)
            if digest(path) != sha:
                raise ValueError(f"Sealed inference source hash mismatch: {path}")
            paths.append(path)
    result = {**hashes(paths), **model_hashes}
    return result


def calibrate(output, scale, scale_u):
    from tools.analyze_batch1_paired_metrology import CAPTURES
    from tools.batch1_metrology_figures import render_figures
    from tools.batch1_metrology_report import write_calibration_archive
    from tools.tier1_blind_1204_unbiased import load_unbiased_case

    generation, obs, cases, model_hashes = _evidence_pool(output)
    # Fit on the predeclared split and locked production chain. The blind cases
    # are read at prediction time and never enter parameter estimation.
    blind_path = ANALYSIS / "tier1_cleanup_and_live_bridge_20261208" / "blind_1204_unbiased" / "remeasurement.json"
    independent = load_unbiased_case(blind_path)
    cases["1204"] = dict(flow=independent["flow"], width=independent["width_um"],
                         d1=independent["truth"]["projected_um"],
                         observation_frame_medians=independent["truth"]["frame_medians_um"],
                         arms=independent["opt"], group="independent_1204",
                         geometry_status=independent["geometry_status"])
    primary = evaluate(cases, TRAIN, HOLDOUT, uncertainty_draws=350, scale_u_rel=scale_u / scale)
    clean = ("30", "40", "50")
    s1 = evaluate(cases, clean, ("60", "70", "1204"))
    s2_train = (*clean, "70")
    s2 = {key: evaluate(cases, tuple(q for q in s2_train if q != key), (key, "1204")) for key in s2_train}
    route = evaluate(cases, TRAIN, HOLDOUT, arm="route1")
    obs_kde_sensitivity = evaluate({**cases, "60": {**cases["60"], "d1": obs["60"]["steady"]["kde_mode_um"]}},
                                   TRAIN, HOLDOUT)
    inputs = source_hashes(CAPTURES.values(), model_hashes)
    inputs.update(hashes([blind_path, blind_path.with_name("manifest.json")]))
    report_data = dict(scale_um_per_px=scale, scale_uncertainty_um_per_px=scale_u,
                       input_inventory_sha256=json_sha256(inputs),
                       groups={k: v["group"] for k, v in cases.items()}, cases=cases,
                       main=primary, s1_clean3=s1, s2_loocv=s2, route1_sensitivity=route,
                       perturbed_60_kde_sensitivity=obs_kde_sensitivity,
                       uncertainty_method="generation frame bootstrap; observation normal approximation to frame-cluster "
                                          "bootstrap interval (sealed frames resampled directly for 12-04); common scale "
                                          "draw; training refit; fixed-parameter depth sensitivity and envelope")
    write(output / "metrology_models.json", report_data)
    write_calibration_archive(output, report_data, MODELS[2])
    render_figures(output, generation, obs, report_data)
    print("Archive written, candidate status pending", flush=True)


def seal_batch(output: Path, capture_names, expected_registry_hash):
    if digest(DEFAULT_REGISTRY) != expected_registry_hash:
        raise ValueError("Production default registry was modified")
    report = read(output / "metrology_models.json")
    model_paths = read(output / "generation_audit.json")["model_hashes"]
    inputs = source_hashes(capture_names, hashes(Path(name) for name in model_paths))
    if json_sha256(inputs) != report["input_inventory_sha256"]:
        raise ValueError("Protected inputs changed between calibration and sealing")
    code_paths = [
        "tools/analyze_batch1_paired_metrology.py", "tools/batch1_metrology_generation.py",
        "tools/batch1_metrology_observation.py", "tools/batch1_metrology_calibration.py",
        "tools/batch1_metrology_figures.py", "tools/batch1_metrology_report.py",
        "tools/run_control_tier1_experiment.py", "tools/batch1_recorded_readiness.py",
        "tools/measure_observation_free_spheres.py", "tools/analyze_motion_blur_metrology.py",
        "tools/offline_sprint_io.py", "tools/offline_sprint_vision.py",
        "backend/vision/rectified_measurement.py", "backend/vision/rectified_roi.py", "backend/vision/plug_geometry.py",
        "backend/vision/default_recognition.py", "backend/vision/route1_recognition.py",
        "backend/vision/special_case_gate.py", "backend/vision/per_chip_anomaly_dino.py",
        "backend/campaign/live_gateway.py", "backend/campaign/tier1_supervision.py",
        "backend/campaign/tier1_runtime.py", "backend/campaign/tier1_control.py", "backend/campaign/models.py",
        "backend/campaign/README.md",
        "tests/test_batch1_metrology_and_live_gateway_20261207.py",
    ]
    print(seal(output, code=[ROOT / name for name in code_paths], inputs=inputs,
               linked_archive=output / "calibrated_metrology_v1.json"))
