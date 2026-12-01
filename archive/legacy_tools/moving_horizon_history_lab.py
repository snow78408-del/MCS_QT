"""Earlier-date-selected disturbance MHE and local-model-bank comparisons."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.moving_horizon import disturbance_forecast
from tools.evaluate_response_transfer import build_pairs
from tools.post_pump_unified_model import plan, fit
from tools.validate_mpc_history import read, sha, scores, observer_forecast


def run(a):
    if a.output.exists():
        raise ValueError("Refusing overwrite")
    audit = read(a.audit / "results.json")
    for p, digest in audit["source_sha256"].items():
        if sha(Path(p)) != digest:
            raise ValueError(f"Historical audit source changed: {p}")
    for record in audit["original_image_hash_spot_checks"]:
        if sha(Path(record["path"])) != record["sha256"]:
            raise ValueError("Historical original image changed")
    admitted = {r["uid"] for r in audit["source_checks"]}
    dataset = next(Path(p) for p in audit["source_sha256"] if p.endswith("dataset.json"))
    pairs, excluded = build_pairs([s for s in read(dataset)["stages"] if s["uid"] in admitted], "main")
    models = {r["evaluation_date"]: r for r in audit["date_models"]}
    grid = [dict(window=w, smoothness=s, drift_penalty=p, drift_damping_steps=d)
            for w in (4, 8, 12) for s in (1., 10.) for p in (1., 10.) for d in (0., 3.)]
    candidates, selected, policy, local_rows, local_models = [], [], [], [], []
    for date in sorted(models):
        previous = [r for r in candidates if r["date"] < date]
        chosen = {}
        for h in (10, 30, 60):
            if previous:
                losses = [(scores([r for r in previous if r["horizon_s"] == h and r["candidate"] == j])
                           ["group_weighted_rmse_px"], j) for j in range(len(grid))]
                chosen[h] = min(losses)[1]
            else:
                chosen[h] = grid.index(dict(window=8, smoothness=10., drift_penalty=1., drift_damping_steps=0.))
        policy.append(dict(date=date, chosen=chosen, selection_dates=sorted({r["date"] for r in previous})))
        training = [p for p in pairs if p["date"] < date]
        for p in [p for p in pairs if p["date"] == date]:
            nominal = plan(models[date]["model"], p)
            # Fixed predeclared nearest-neighbour flow region, never output-based clustering.
            point = np.log(p["q0"])
            nearest = sorted(training, key=lambda t: np.linalg.norm(np.log(t["q0"]) - point))[:max(4, len(training)//2)]
            local_model = fit(nearest, quadratic=False, dynamic=True)
            local_nominal = plan(local_model, p)
            local_models.append(dict(uid=p["uid"], training_ids=local_model["training_ids"],
                                     training_dates=sorted({t["date"] for t in nearest})))
            for origin in range(6, 25):
                completed = [float(v) if np.isfinite(v) else None for v in p["post"][:origin]]
                for horizon in (10, 30, 60):
                    target = origin + horizon // 10 - 1
                    if target >= 30 or not np.isfinite(p["post"][target]):
                        continue
                    common = dict(uid=p["uid"], date=date, group=p["group"], origin_s=origin*10,
                                  horizon_s=horizon, observed_px=float(p["post"][target]))
                    for j, settings in enumerate(grid):
                        value = disturbance_forecast(nominal, completed, horizon_steps=horizon//10, **settings)["prediction"]
                        row = dict(common, candidate=j, predicted_px=value, error_px=value-common["observed_px"])
                        candidates.append(row)
                        if j == chosen[horizon]:
                            selected.append(dict(row, method="past_selected_mhe"))
                    value = observer_forecast(local_nominal, completed, [0.]*origin, target,
                                              models[date]["training_mae_px"], noise_aware=False)
                    local_rows.append(dict(common, method="local_model_bank", predicted_px=value,
                                           error_px=value-common["observed_px"]))
        print(f"{date}: finite-window estimates and local models complete", flush=True)
    baseline = [r for r in audit["forecasts"] if r["method"] in ("prior_mpc_observer", "fixed_smoothing", "historical_flow_offset")]
    rows = baseline + selected + local_rows
    keys = lambda rr: {(r["uid"], r["origin_s"], r["horizon_s"]) for r in rr}
    if keys(selected) != keys(baseline) or keys(local_rows) != keys(baseline):
        raise ValueError("Different evaluation targets")
    summary = [dict(horizon_s=h, method=m, **scores([r for r in rows if r["horizon_s"] == h and r["method"] == m]))
               for h in (10, 30, 60) for m in sorted({r["method"] for r in rows})]
    a.output.mkdir(parents=True)
    result = dict(summary=summary, policy=policy, grid=grid, forecasts=rows, local_models=local_models,
                  historical_pairs=len(pairs), evaluated_pairs=len({r["uid"] for r in selected}), exclusions=excluded,
                  source_audit_sha256=sha(a.audit / "results.json"), implementation_sha256=sha(Path(__file__)),
                  estimator_sha256=sha(Path(__file__).resolve().parents[1] / "backend/pid_control/moving_horizon.py"),
                  control_authorized=False, physical_accuracy_certified=False,
                  note="Output-disturbance finite-window prototype, not full nonlinear fluid-state MHE. Known-input nominal step response uses recorded stage flows. Retrospective pixel domain; overlapping origins are not independent experiments.")
    (a.output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    # Retain all alternatives so a negative result cannot be hidden by selection.
    with (a.output / "candidate_forecasts.ndjson").open("w", encoding="utf-8") as out:
        for row in candidates:
            out.write(json.dumps(row, allow_nan=False) + "\n")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
