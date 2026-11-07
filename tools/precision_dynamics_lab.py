"""Nested chronological ARX/NARX research in candidate pixels; never drives hardware."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import html
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_response_transfer import build_pairs
from tools.post_pump_unified_model import flow_basis
from tools.validate_mpc_history import read, sha, scores


def feature(history: list[float], time: int, q0, q1, order: int, delay: int,
            nonlinear: bool) -> np.ndarray:
    """Relative log-output lags and known step inputs, without time/UID features."""
    if len(history) < order or not np.isfinite(history[-order:]).all():
        raise ValueError("Finite causal lags required")
    lags = np.asarray(history[-order:][::-1], float)
    delta = flow_basis(q1, nonlinear) - flow_basis(q0, nonlinear)
    if time < delay:
        delta = np.zeros_like(delta)
    # Bilinear gain dependence is small compared with unrestricted polynomial NARX.
    return np.r_[lags, delta, lags[0] * delta[:2]] if nonlinear else np.r_[lags, delta]


def filtered_logs(values, base: float, alpha: float, initial: float = 0.) -> tuple[list[float], float]:
    if not 0 < alpha <= 1:
        raise ValueError("Invalid causal filter strength")
    state, result = initial, []
    for v in values:
        if v is not None and np.isfinite(v) and v > 0:
            state += alpha * (float(np.log(v / base)) - state)
            result.append(state)
        else:
            result.append(float("nan"))
    return result, state


def fit_arx(pairs: list[dict], *, order: int = 1, delay: int = 0,
            ridge: float = .01, nonlinear: bool = False, measurement_alpha: float = 1.) -> dict:
    if not pairs or order not in (1, 2) or delay not in (0, 1, 3) or ridge <= 0:
        raise ValueError("Invalid ARX training contract")
    xs, ys, weights = [], [], []
    counts = Counter(p["group"] for p in pairs)
    for p in pairs:
        pre, state = filtered_logs(p["pre"], p["base"], measurement_alpha)
        post, _ = filtered_logs(p["post"], p["base"], measurement_alpha, state)
        sequence = np.r_[pre[-order:], post]
        rows = []
        for t, target in enumerate(post):
            lags = sequence[t:t + order]
            if np.isfinite(target) and np.isfinite(lags).all():
                rows.append((feature(list(lags), t, p["q0"], p["q1"], order, delay, nonlinear), target))
        for x, y in rows:
            xs.append(x); ys.append(y)
            weights.append(1 / (counts[p["group"]] * len(rows)))
    if not xs:
        raise ValueError("No finite lagged observations")
    x, y, w = np.asarray(xs), np.asarray(ys), np.asarray(weights)
    w /= w.sum()
    prior = np.zeros(x.shape[1]); prior[0] = 1.
    # Shrink toward persistence, rather than a zero-output model in weakly excited data.
    coef = np.linalg.solve(x.T @ (w[:, None] * x) + ridge * np.eye(x.shape[1]),
                           x.T @ (w * y) + ridge * prior)
    return dict(order=order, delay=delay, ridge=ridge, nonlinear=nonlinear, measurement_alpha=measurement_alpha,
                coefficients=coef.tolist(), training_ids=[p["uid"] for p in pairs],
                training_dates=sorted({p["date"] for p in pairs}),
                input_change_rank=int(np.linalg.matrix_rank(np.array([
                    np.log(p["q1"] / p["q0"]) for p in pairs]))),
                control_authorized=False, output_domain="candidate_axial_length_px")


def forecast_arx(model: dict, *, pre, base: float, q0, q1,
                 completed: list[float | None], horizon_s: int) -> float:
    """Only completed bins enter recursion; missing bins use causal predictions."""
    if (horizon_s not in (10, 30, 60) or not np.isfinite(base) or base <= 0
            or len(completed) + horizon_s // 10 > 30):
        raise ValueError("Invalid forecast contract")
    if any(v is not None and (not np.isfinite(v) or v <= 0) for v in completed):
        raise ValueError("History must be positive or None")
    order = model["order"]
    alpha = model.get("measurement_alpha", 1.)
    previous, state = filtered_logs(pre, base, alpha)
    # A missing pre lag is initialized from a baseline known before this switch.
    history = [float(v) if np.isfinite(v) else 0. for v in previous[-order:]]
    if len(history) != order:
        raise ValueError("Insufficient pre-stage history")
    coef = np.asarray(model["coefficients"])
    for t in range(len(completed) + horizon_s // 10):
        x = feature(history, t, q0, q1, order, model["delay"], model["nonlinear"])
        prediction = float(x @ coef)
        if not np.isfinite(prediction) or abs(prediction) > 2:
            raise ValueError("Unstable recursive forecast")
        observed = completed[t] if t < len(completed) else None
        state = state + alpha * (float(np.log(observed / base)) - state) if observed is not None else prediction
        history.append(state)
    return float(base * np.exp(history[-1]))


def evaluate_model(model: dict, pairs: list[dict]) -> list[dict]:
    rows = []
    for p in pairs:
        for origin in range(6, 25):
            completed = [float(v) if np.isfinite(v) else None for v in p["post"][:origin]]
            for horizon in (10, 30, 60):
                target = origin + horizon // 10 - 1
                if target >= 30 or not np.isfinite(p["post"][target]):
                    continue
                value = forecast_arx(model, pre=p["pre"], base=p["base"], q0=p["q0"], q1=p["q1"],
                                     completed=completed, horizon_s=horizon)
                rows.append(dict(uid=p["uid"], date=p["date"], group=p["group"], horizon_s=horizon,
                                 origin_s=origin * 10, predicted_px=value,
                                 observed_px=float(p["post"][target]), error_px=value-float(p["post"][target])))
    return rows


def select_model(pairs: list[dict], *, nonlinear: bool, filtered: bool = False) -> tuple[dict, list[dict]]:
    """Inner forward-date splits never touch the outer evaluation date."""
    dates = sorted({p["date"] for p in pairs})
    splits = [([p for p in pairs if p["date"] < date], [p for p in pairs if p["date"] == date])
              for date in dates[1:]]
    if not splits:
        model = fit_arx(pairs, nonlinear=nonlinear)
        model["selection"] = "Fixed order=1 delay=0 ridge=.01: insufficient earlier dates for inner selection"
        return model, []
    trials = []
    for order in (1, 2):
        for delay in (0, 1, 3):
            for ridge in (.0001, .001, .01, .1):
                for alpha in ((.2, .5) if filtered else (1.,)):
                    values = []
                    unstable = False
                    for train, test in splits:
                        try:
                            rr = evaluate_model(fit_arx(train, order=order, delay=delay, ridge=ridge,
                                nonlinear=nonlinear, measurement_alpha=alpha), test)
                            values.append(scores(rr)["group_weighted_rmse_px"])
                        except ValueError:
                            unstable = True
                            break
                    trials.append(dict(order=order, delay=delay, ridge=ridge, measurement_alpha=alpha,
                        unstable=unstable, inner_date_mean_rmse_px=float(np.mean(values)) if values and not unstable else None))
    viable = [t for t in trials if t["inner_date_mean_rmse_px"] is not None]
    if not viable:
        raise ValueError("Every recursive candidate failed inner validation")
    best = min(viable, key=lambda t: t["inner_date_mean_rmse_px"])
    model = fit_arx(pairs, order=best["order"], delay=best["delay"], ridge=best["ridge"], nonlinear=nonlinear,
                    measurement_alpha=best["measurement_alpha"])
    model.update(selection="Earlier-date inner multi-step validation; no outer-date selection",
                 selection_dates=dates[1:])
    return model, trials


def run(a: argparse.Namespace) -> None:
    if a.output.exists():
        raise ValueError("Refusing overwrite")
    audit = read(a.audit / "results.json")
    if audit["domain"] != "candidate_axial_length_px" or audit["real_closed_loop_verified"]:
        raise ValueError("Unexpected source audit domain")
    # Recheck provenance and original images before reusing the admitted source set.
    for path, digest in audit["source_sha256"].items():
        if sha(Path(path)) != digest:
            raise ValueError(f"Historical audit source changed: {path}")
    for r in audit["original_image_hash_spot_checks"]:
        if sha(Path(r["path"])) != r["sha256"]:
            raise ValueError("Historical original changed")
    dataset = next(Path(p) for p in audit["source_sha256"] if p.endswith("dataset.json"))
    admitted = {r["uid"] for r in audit["source_checks"]}
    pairs, exclusions = build_pairs([s for s in read(dataset)["stages"] if s["uid"] in admitted], "main")
    rows, models = [], []
    for date in sorted({p["date"] for p in pairs}):
        training = [p for p in pairs if p["date"] < date]
        testing = [p for p in pairs if p["date"] == date]
        if not training:
            continue
        for name, nonlinear, filtered in (("arx", False, False), ("narx_bilinear", True, False),
                                          ("filtered_arx", False, True), ("filtered_narx", True, True)):
            model, trials = select_model(training, nonlinear=nonlinear, filtered=filtered)
            assert max(model["training_dates"]) < date
            for row in evaluate_model(model, testing):
                rows.append(dict(row, method=name, training_dates=model["training_dates"]))
            models.append(dict(date=date, method=name, model=model, inner_trials=trials))
        print(f"{date}: ARX/NARX trained and selected using earlier dates only", flush=True)
    baseline = [r for r in audit["forecasts"] if r["method"] in
                ("last", "fixed_smoothing", "historical_flow_offset", "prior_mpc_observer")]
    key = lambda r: (r["uid"], r["origin_s"], r["horizon_s"])
    common = {key(r) for r in baseline}
    for method in ("arx", "narx_bilinear", "filtered_arx", "filtered_narx"):
        if {key(r) for r in rows if r["method"] == method} != common:
            raise ValueError("Unequal evaluation targets")
    all_rows = baseline + rows
    summary = [dict(horizon_s=h, method=m, **scores([r for r in all_rows if r["horizon_s"] == h and r["method"] == m]))
               for h in (10, 30, 60) for m in sorted({r["method"] for r in all_rows})]
    per_date = [dict(date=d, horizon_s=h, method=m,
                    **scores([r for r in all_rows if r["date"] == d and r["horizon_s"] == h and r["method"] == m]))
                for d in sorted({r["date"] for r in all_rows}) for h in (10, 30, 60)
                for m in sorted({r["method"] for r in all_rows})]
    result = dict(summary=summary, per_date=per_date, models=models, forecasts=all_rows,
                  dynamic_pairs=len(pairs), pair_exclusions=exclusions,
                  evaluated_pairs=len({r["uid"] for r in rows}),
                  source_audit=str(a.audit), source_sha256=sha(a.audit / "results.json"),
                  implementation_sha256=sha(Path(__file__)), hardware_requested=False,
                  control_authorized=False, micrometre_accuracy_established=False,
                  limitations="Already developed historical candidate lengths; not independent manual truth. Recursive forecasts assume the recorded post-switch flow remains fixed. Overlapping origins are not independent experiments. No deployment or physical calibration.")
    a.output.mkdir(parents=True)
    (a.output / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    body = "".join(f"<tr><td>{r['horizon_s']}</td><td>{r['method']}</td><td>{r['group_weighted_rmse_px']:.4f}</td><td>{r['group_weighted_mae_px']:.4f}</td></tr>" for r in summary)
    (a.output / "report.html").write_text('<meta charset="utf-8"><title>ARX/NARX离线比较</title><h1>按日期前推的递归预测比较</h1><p>'
        + html.escape(result["limitations"]) + '</p><table border="1"><tr><th>预测秒数</th><th>方法</th><th>块等权RMSE / px</th><th>MAE / px</th></tr>'
        + body + '</table><p>模型选择仅使用目标日期之前的内层日期。未更新正式MPC。</p>', encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
