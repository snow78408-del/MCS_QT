"""Causal historical predictor/observer audit in candidate pixels; no closed-loop claims."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.mpc import output_bias_update
from tools.evaluate_response_transfer import build_pairs
from tools.post_pump_unified_model import fit, plan
from tools.historical_adaptive_prediction import predict


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def observer_forecast(planned, history, noise_history, target, validation_error, *, noise_aware):
    """The same scalar kernel as runtime MPC; every value here is in px.

    Fixed 0.25 px floor / 0.1 px² process variance are research settings,
    not a conversion or authorization of production micrometre settings.
    """
    if len(history) != len(noise_history) or target < len(history) or target >= len(planned):
        raise ValueError("Invalid causal history/target contract")
    offset, variance = 0., 1.
    for i, observed in enumerate(history):
        if observed is None:
            continue
        sigma = noise_history[i] if noise_aware else 0.
        if sigma is None or not np.isfinite(sigma) or sigma < 0:
            # No retrospective imputation from later measurements.
            continue
        offset, variance, _, _ = output_bias_update(
            float(observed), float(planned[i]), offset, variance,
            measured_std=float(sigma), validation_error=validation_error,
            noise_floor=.25, process_variance=.1,
        )
    return float(planned[target] + offset)


def scores(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    return dict(groups=len(groups), prediction_targets=len(rows),
        group_weighted_rmse_px=float(np.sqrt(np.mean([
            np.mean([r["error_px"] ** 2 for r in group]) for group in groups.values()]))),
        group_weighted_mae_px=float(np.mean([
            np.mean([abs(r["error_px"]) for r in group]) for group in groups.values()])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing overwrite")
    source = args.root / "post_pump_unified_model_20261101_v1"
    dataset = source / "registered_profile/dataset.json"
    registry = args.root / "post_pump_scan_20261027_v2/stage_inventory.json"
    registry_audit = args.root / "post_pump_range_audit_20261101_v1/audit.json"
    audit = read(registry_audit)
    assert sha(registry) == audit["source_sha256"][str(registry)]
    provenance = read(source / "registered_profile/profile_provenance.json")
    assert sha(Path(provenance["source"])) == provenance["sha256"]
    stages = read(dataset)["stages"]
    inventory = {s["uid"]: s for s in read(registry)}
    sources = [dataset, registry, registry_audit, source / "frames.ndjson", source / "registered_profile/profile_provenance.json"]
    workspace = Path(__file__).resolve().parents[1]
    sources.extend([Path(__file__), workspace / "backend/pid_control/mpc.py",
                    workspace / "tools/post_pump_unified_model.py", workspace / "tools/historical_adaptive_prediction.py"])
    admitted, source_checks, excluded = [], [], []
    sessions = dict(C0="C0_restart02", X20_up="X20_up_retry01", X25_down="X25_down_01",
                    X25_up="X25_up_01", X20_down="X20_down_01", C1="C1_01",
                    V_up_04="V_up_04", V_down_01="V_down_01")
    for s in stages:
        if s["uid"] in inventory:
            old = inventory[s["uid"]]
            assert s["date"] == old["date"]
            assert np.allclose([s["q1"], s["q2"]], [old["q1"], old["q2"]], atol=1e-8)
            source_checks.append(dict(uid=s["uid"], source="post_replacement_registry"))
            admitted.append(s)
        elif s["date"] == "20261030" and s["block"] in sessions:
            p = args.root / "experiment_20261030_preparation" / sessions[s["block"]] / "session_summary.json"
            session = read(p)
            segment = session["segments"][int(s["uid"].split("_")[-1]) - 1]
            assert session["completed"] and np.allclose([s["q1"], s["q2"]], [segment["q1_ul_min"], segment["q2_ul_min"]])
            source_checks.append(dict(uid=s["uid"], source=str(p), sha256=sha(p)))
            sources.append(p)
            admitted.append(s)
        else:
            excluded.append(dict(uid=s["uid"], reason="unregistered pump provenance"))
    before = {str(p): sha(p) for p in sources}
    trace = [json.loads(line) for line in (source / "frames.ndjson").read_text(encoding="utf-8").splitlines()]
    measurements = defaultdict(lambda: defaultdict(list))
    stage_map = {s["uid"]: s for s in admitted}
    image_checks = []
    # Every selected stage gets source-image spot checks at fixed time strata.
    spots = defaultdict(dict)
    for f in trace:
        if f["uid"] not in stage_map or not f.get("geometry_ok"):
            continue
        s = stage_map[f["uid"]]
        value = f["values"][str(int(s["measurement_intensity_scale"]))]
        if value is not None:
            measurements[f["uid"]][int(f["t"]) // 10].append(float(value))
        for t in [60, 180, 240]:
            if t <= f["t"] < t + 1:
                spots[f["uid"]].setdefault(t, f)
    for uid, records in spots.items():
        for t, frame in records.items():
            assert sha(frame["image"]) == frame["sha256"]
            image_checks.append(dict(uid=uid, target_s=t, path=frame["image"], sha256=frame["sha256"]))
    sigmas = {}
    for uid in stage_map:
        sigmas[uid] = [float(np.std(measurements[uid][i], ddof=1)) if len(measurements[uid][i]) >= 8 else None for i in range(30)]
    pairs, pair_exclusions = build_pairs(admitted, "main")
    records, models = [], []
    for date in sorted({p["date"] for p in pairs}):
        training = [p for p in pairs if p["date"] < date]
        if not training:
            continue
        model = fit(training, quadratic=True, dynamic=True)
        assert all(p["date"] < date for p in training)
        validation_error = float(np.mean([np.mean(np.abs(plan(model, p)[np.isfinite(p["post"])] - p["post"][np.isfinite(p["post"])])) for p in training]))
        models.append(dict(evaluation_date=date, training_dates=sorted({p["date"] for p in training}),
                           training_mae_px=validation_error, model=model))
        for p in [p for p in pairs if p["date"] == date]:
            planned = plan(model, p)
            after_uid = p["uid"].split("->")[1]
            noise = sigmas[after_uid]
            for origin in range(6, 25):
                history = [float(v) if np.isfinite(v) else None for v in p["post"][:origin]]
                for horizon in [10, 30, 60]:
                    target = origin + horizon // 10 - 1
                    if target >= 30 or not np.isfinite(p["post"][target]):
                        continue
                    predictions = dict(
                        last=predict(planned, p["base"], history, horizon, "last"),
                        fixed_smoothing=predict(np.full(30, p["base"]), p["base"], history, horizon, "offset"),
                        historical_flow_offset=predict(planned, p["base"], history, horizon, "offset"),
                        prior_mpc_observer=observer_forecast(planned, history, noise[:origin], target, validation_error, noise_aware=False),
                        cv_aware_mpc_observer=observer_forecast(planned, history, noise[:origin], target, validation_error, noise_aware=True),
                    )
                    for method, value in predictions.items():
                        records.append(dict(uid=p["uid"], date=date, group=p["group"], method=method,
                            horizon_s=horizon, origin_s=origin * 10, predicted_px=value,
                            observed_px=float(p["post"][target]), error_px=value - float(p["post"][target]),
                            training_dates=sorted({v["date"] for v in training})))
        print(f"{date}: trained on earlier dates, held-date forecasts complete", flush=True)
    summary = []
    for h in [10, 30, 60]:
        for method in sorted({r["method"] for r in records}):
            summary.append(dict(horizon_s=h, method=method, **scores([r for r in records if r["horizon_s"] == h and r["method"] == method])))
    args.output.mkdir(parents=True)
    assert all(sha(p) == value for p, value in before.items())
    result = dict(domain="candidate_axial_length_px", hardware_requested=False, real_closed_loop_verified=False,
        micrometre_accuracy_established=False, candidates_not_manual_truth=True,
        production_cv_mode_default=False,
        historical_stages=len(admitted), dynamic_pairs=len(pairs), source_checks=source_checks,
        original_image_hash_spot_checks=image_checks, source_sha256=before,
        pair_exclusions=pair_exclusions, provenance_exclusions=excluded, summary=summary,
        date_models=models, forecasts=records,
        limits="Chronological earlier-date model fit; only completed past bins update offsets. Same measurement-domain historical candidate lengths, not current manual-endpoint truth. Observer kernel reused in pixel units with explicit research noise scales. Not a test of new pump command effects, solver warm starts or nonlinear trust-region closed-loop benefit. All historical data are already development data.")
    (args.output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
