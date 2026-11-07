"""Whole-date isolated Q2 forecast benchmark, including recursive NARX/Chronos.

All predictions are computed before scoring. No held post-stage measurements
enter recursive rollouts. This retrospective benchmark cannot create calibration.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.research_common import model_identity, new_output, provenance, read_json, sha256, write_json
from tools.convolution_dynamics import fit_fir, fit_first_order, step_basis
from tools.evaluate_response_transfer import TIMES, baseline, build_pairs, forecast, score, serial


def narx_features(y1: float, y2: float, u: float, nonlinear: bool) -> np.ndarray:
    # A small predeclared library; an intercept would confound stop/start with input gain.
    linear = [y1, y2, u]
    return np.array(linear + ([y1*u, u*abs(u)] if nonlinear else []), float)


def fit_narx(training: list[dict], nonlinear: bool, ridge: float = .01) -> dict:
    xx, yy, weights = [], [], []
    for pair in training:
        series = np.log(np.r_[pair["pre"], pair["post"]] / pair["base"])
        delta = float(np.log(pair["q1"][1] / pair["q0"][1]))
        rows, targets = [], []
        for k in range(2, len(series)):
            if not np.isfinite(series[k-2:k+1]).all():
                continue  # Preserve missing-time gaps, never compress/interpolate them.
            rows.append(narx_features(series[k-1], series[k-2], delta if k >= 30 else 0., nonlinear))
            targets.append(series[k])
        if not rows:
            raise ValueError("No contiguous training windows")
        xx.extend(rows); yy.extend(targets); weights.extend([1/len(rows)]*len(rows))
    if not xx:
        raise ValueError("Training blocks required")
    x, y, w = np.asarray(xx), np.asarray(yy), np.asarray(weights)
    coef = np.linalg.solve(x.T @ (w[:, None]*x) + ridge*np.eye(x.shape[1]), x.T @ (w*y))
    return dict(coefficients=coef.tolist(), nonlinear=nonlinear, ridge=ridge,
                training_groups=sorted({p["group"] for p in training}))


def roll_narx(pre: np.ndarray, q0: np.ndarray, q1: np.ndarray, model: dict) -> np.ndarray:
    if not np.isfinite(pre[-2:]).all() or np.any(pre[-2:] <= 0):
        raise ValueError("NARX requires two observed final bins; no hidden imputation")
    base = baseline(pre)
    history = list(np.log(pre[-2:] / base))
    delta = float(np.log(q1[1]/q0[1])); coef = np.array(model["coefficients"])
    result = []
    for _ in TIMES:
        value = float(narx_features(history[-1], history[-2], delta, model["nonlinear"]) @ coef)
        if not np.isfinite(value) or abs(value) > 20:
            raise ValueError("Divergent recursive NARX forecast")
        history.append(value); result.append(base*np.exp(value))
    return np.array(result)


class ChronosForecast:
    def __init__(self, model_dir: Path):
        import torch
        from chronos import Chronos2Pipeline
        torch.set_num_threads(4)
        self.identity = model_identity(model_dir)
        self.pipeline = Chronos2Pipeline.from_pretrained(str(model_dir), device_map="cpu",
                                                        local_files_only=True)

    def __call__(self, pre: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
        # Only the known scheduled flow is a future covariate, never measured post data.
        inputs = dict(target=np.asarray(pre, np.float32),
                      past_covariates={"q1": np.full(30, q0[0]), "q2": np.full(30, q0[1])},
                      future_covariates={"q1": np.full(30, q1[0]), "q2": np.full(30, q1[1])})
        predictions = self.pipeline.predict([inputs], prediction_length=30, cross_learning=False)[0]
        median_index = list(self.pipeline.quantiles).index(.5)
        return predictions[0, median_index].detach().cpu().numpy().astype(float)


def validate_dataset(data: dict) -> None:
    for stage in data["stages"]:
        bins = stage["bins"]["main"]
        if len(bins) != 30 or not np.allclose([b["t"] for b in bins], TIMES, rtol=0, atol=1e-8):
            raise ValueError("Expected qualified 10-second bins at 5..295 seconds")
        values = [b["value"] for b in bins if b["value"] is not None]
        if values and (not np.isfinite(values).all() or min(values) <= 0):
            raise ValueError("Lengths must be positive or null")
    ids = [s["uid"] for s in data["stages"]]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate stage IDs")


def predict_models(pre: np.ndarray, q0: np.ndarray, q1: np.ndarray,
                   training: list[dict], chronos=None) -> tuple[dict, dict, dict]:
    """Public prediction boundary deliberately has no held outcome argument."""
    pred = forecast(pre, q0, q1)
    pred.pop("damped_trend")
    failures, meta = {}, {}
    base = baseline(pre); delta = float(np.log(q1[1]/q0[1]))
    start = time.perf_counter()
    first = fit_first_order(training, {}, [], False)
    fir = fit_fir(training, {}, [], False, .01)
    pred["first_order"] = base*np.exp(first["gain"]*delta*(1-np.exp(-np.maximum(TIMES-first["delay"], 0)/first["tau"])))
    pred["fir"] = base*np.exp(step_basis(TIMES) @ fir * delta)
    meta.update(first_order=first, fir=fir.tolist(), fit_seconds=time.perf_counter()-start)
    for name, nonlinear in (("arx", False), ("narx", True)):
        model = fit_narx(training, nonlinear)
        meta[name] = model
        try:
            pred[name] = roll_narx(pre, q0, q1, model)
        except ValueError as error:
            failures[name] = str(error)
    if chronos is not None:
        start = time.perf_counter()
        try:
            value = chronos(pre.copy(), q0.copy(), q1.copy())
            if value.shape != (30,) or not np.isfinite(value).all() or np.any(value <= 0):
                raise ValueError("Invalid Chronos prediction shape or values")
            pred["chronos2"] = value
        except (ValueError, RuntimeError) as error:
            failures["chronos2"] = str(error)
        meta["chronos_seconds"] = time.perf_counter()-start
    return pred, meta, failures


def run(dataset: Path, output: Path, chronos_dir: Path | None = None,
        evaluation_dataset: Path | None = None) -> dict:
    data = read_json(dataset)
    validate_dataset(data)
    pairs, excluded = build_pairs(data["stages"], "main")
    local = [p for p in pairs if np.isclose(p["q0"][0], p["q1"][0])
             and not np.isclose(p["q0"][1], p["q1"][1])]
    evaluation = data if evaluation_dataset is None else read_json(evaluation_dataset)
    validate_dataset(evaluation)
    held_pairs, evaluation_exclusions = build_pairs(evaluation["stages"], "main")
    held_pairs = [p for p in held_pairs if np.isclose(p["q0"][0], p["q1"][0])
                  and not np.isclose(p["q0"][1], p["q1"][1])]
    new_output(output)
    chronos = ChronosForecast(chronos_dir) if chronos_dir is not None else None
    records = []
    for held in held_pairs:
        # Past dates only: no future-day training and no same-day normalization leakage.
        training = [p for p in local if p["date"] < held["date"]]
        if not training:
            excluded.append(dict(uid=held["uid"], reason="No eligible earlier-date training block"))
            continue
        pred, meta, failures = predict_models(held["pre"], held["q0"], held["q1"], training, chronos)
        record = dict(uid=held["uid"], date=held["date"], group=held["group"],
                      training_ids=[p["uid"] for p in training], models=meta, failures=failures,
                      predictions={k: serial(v) for k, v in pred.items()})
        # Freeze predictions to disk before reading held outcomes for scoring.
        index = len(records)
        prediction_file = output / f"prediction_{index:03d}.json"
        write_json(prediction_file, record)
        record.update(prediction_sha256=sha256(prediction_file), actual=serial(held["post"]),
                      score=score(held, pred), q0=held["q0"].tolist(), q1=held["q1"].tolist())
        records.append(record)
    result = dict(schema="forecast-research-v1", dataset_sha256=sha256(dataset),
                  evaluation_dataset_sha256=sha256(evaluation_dataset or dataset),
                  evaluation_exclusions=evaluation_exclusions,
                  chronos_model=chronos.identity if chronos else None, records=records, excluded=excluded,
                  control_authorized=False, prospective=False, sampling=data.get("method"),
                  evaluation_sampling=evaluation.get("method"),
                  mixed_source_sampling=evaluation_dataset is not None,
                  limitations=["Historical registered geometry; pixels are not calibrated physical length.",
                    "No stop/start causal correction. Input change is aligned to observation zero for ALL models.",
                    "Q1 constant; isolated Q2 changes only. No extrapolation claim for frequent commands.",
                    "Fixed ARX/NARX ridge .01; Chronos zero-shot, not fine-tuned on training blocks.",
                    "Failed models stay in failures; common-bin scores compare only available predictions."])
    result["provenance"] = provenance("tools/research_forecast.py", "tools/research_common.py",
                                      "tools/convolution_dynamics.py", "tools/evaluate_response_transfer.py")
    write_json(output / "results.json", result)
    lines = ["# 动态预测离线对比", "", "历史数据回顾性评价；按过去日期训练，不授予闭环资格。", "",
             "|验证块|模型|RMSE（条带px）|末120秒中心误差|", "|---|---|---:|---:|"]
    for row in records:
        for name, value in row["score"].get("metrics", {}).items():
            lines.append(f'|{row["group"]}|{name}|{value["rmse_px"]:.3f}|{value["tail_center_error_px"]:.3f}|')
        for name, reason in row["failures"].items():
            lines.append(f'|{row["group"]}|{name} 失败：{reason}|—|—|')
    (output / "report.md").write_text('\n'.join(lines), encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--chronos-model", type=Path)
    p.add_argument("--evaluation-dataset", type=Path, help="Explicit separate measurement sampling; reported separately")
    a = p.parse_args()
    print("Evaluated blocks:", len(run(a.dataset, a.output, a.chronos_model, a.evaluation_dataset)["records"]))
