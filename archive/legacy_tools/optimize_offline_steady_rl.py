"""Date-isolated small-neural ablations on an existing offline response dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.optimization.offline_policy import EpisodicSteadyPolicy, GOALS, features, reward
from backend.optimization.steady_response_policy import RegularizedSteadyPolicy


SEEDS = (101, 202, 303)
EPOCHS = (50, 150, 400)
STRUCTURES = (
    dict(mode="direct", width=4, residual_penalty=1.0),
    dict(mode="direct", width=8, residual_penalty=1.0),
    dict(mode="response", width=4, residual_penalty=0.1),
    dict(mode="response", width=4, residual_penalty=1.0),
    dict(mode="response", width=8, residual_penalty=1.0),
)


def write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def queries(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([features(r, g) for r in rows for g in GOALS]),
        np.array([reward(r, g) for r in rows for g in GOALS]),
    )


def mae(predictions: np.ndarray, truth: np.ndarray) -> float:
    return float(np.mean(abs(predictions - truth)))


def candidates() -> list[dict]:
    return [dict(**config, epochs=epoch) for config in STRUCTURES for epoch in EPOCHS] + [
        dict(mode=mode, width=0, residual_penalty=0.0, epochs=1) for mode in ("response", "direct")
    ]


def fitted(rows: list[dict], config: dict, seed: int) -> RegularizedSteadyPolicy:
    model = RegularizedSteadyPolicy(**{k: v for k, v in config.items() if k != "epochs"}, seed=seed)
    model.fit(rows, epochs=config["epochs"])
    return model


def run(dataset_path: Path, output: Path) -> None:
    if output.exists():
        raise ValueError("Refusing overwrite")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    rows = dataset["rows"]
    training = [r for r in rows if r["uid"] in dataset["training_ids"]]
    outer = [r for r in rows if r["uid"] in dataset["evaluation_ids"]]
    if not training or not outer or {r["group"] for r in training} & {r["group"] for r in outer}:
        raise ValueError("Whole-date/group split required")
    if len({r["uid"] for r in rows}) != len(rows) or len(training) + len(outer) != len(rows):
        raise ValueError("Disjoint complete response partition required")
    if max(r["date"] for r in training) >= min(r["date"] for r in outer):
        raise ValueError("Outer date must follow all training dates")
    dates = sorted({r["date"] for r in training})
    fold_dates = dates[-3:]
    folds = [(d, [r for r in training if r["date"] < d], [r for r in training if r["date"] == d]) for d in fold_dates]
    if any(len(tr) < 8 or not va for _, tr, va in folds):
        raise ValueError("Three forward-date validation folds with >=8 training responses required")
    output.mkdir(parents=True)
    protocol = dict(
        input_sha256=hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        input_dataset=str(dataset_path),
        candidates=candidates(),
        seeds=SEEDS,
        inner_folds=[
            dict(date=d, training_ids=[r["uid"] for r in tr], validation_ids=[r["uid"] for r in va])
            for d, tr, va in folds
        ],
        outer_ids=[r["uid"] for r in outer],
        selection="Equal-date mean reward MAE of three-seed ensemble, inner folds only",
        outer_was_previously_inspected=True,
        outer_is_new_blind_test=False,
        no_new_data_or_synthetic_outcomes=True,
        gamma=0.0,
        control_authorized=False,
    )
    write(output / "protocol.json", protocol)
    ranking = []
    for index, config in enumerate(candidates()):
        scores = []
        for date, train, validation in folds:
            x, truth = queries(validation)
            predictions = [fitted(train, config, seed).values(x) for seed in (SEEDS if config["width"] else SEEDS[:1])]
            scores.append(
                dict(
                    date=date,
                    mae=mae(np.mean(predictions, axis=0), truth),
                    individual_seed_mae=[mae(p, truth) for p in predictions],
                )
            )
        ranking.append(dict(config=config, folds=scores, mean_date_mae=float(np.mean([s["mae"] for s in scores]))))
        print("inner", index + 1, "/", len(candidates()), config, ranking[-1]["mean_date_mae"], flush=True)
    memory_folds = []
    for date, train, validation in folds:
        memory = EpisodicSteadyPolicy()
        memory.fit(train)
        x, truth = queries(validation)
        memory_folds.append(dict(date=date, mae=mae(memory.values(x), truth)))
    ranking.sort(key=lambda r: (r["mean_date_mae"], r["config"]["width"], r["config"]["epochs"]))
    selected = next(r for r in ranking if r["config"]["width"] > 0)
    memory_cv = float(np.mean([r["mae"] for r in memory_folds]))
    # Persist the selection before computing any outer-date outcome metric.
    write(
        output / "selection.json",
        dict(
            selected_neural=selected,
            ranking=ranking,
            memory_folds=memory_folds,
            memory_mean_date_mae=memory_cv,
            outer_used_for_selection=False,
        ),
    )
    x, truth = queries(outer)
    predictions = []
    models = []
    for seed in SEEDS:
        model = fitted(training, selected["config"], seed)
        path = output / f"holdout_seed_{seed}.pt"
        model.save(path)
        np.testing.assert_array_equal(model.values(x), RegularizedSteadyPolicy.load(path).values(x))
        predictions.append(model.values(x))
        models.append(model)
    memory = EpisodicSteadyPolicy()
    memory.fit(training)
    # Ridge baseline also selected strictly by inner folds.
    ridge_choice = next(r for r in ranking if r["config"]["width"] == 0)
    ridge = fitted(training, ridge_choice["config"], 101)
    mean_predictions = np.mean(predictions, axis=0)
    old = json.loads((dataset_path.parent / "results.json").read_text(encoding="utf-8"))
    results = dict(
        training_records=len(training),
        recheck_records=len(outer),
        final_records=len(rows),
        selected_neural=selected,
        selected_ridge=ridge_choice,
        memory_inner_mae=memory_cv,
        inner_best_method="neural"
        if selected["mean_date_mae"] < min(memory_cv, ridge_choice["mean_date_mae"])
        else "ridge"
        if ridge_choice["mean_date_mae"] < memory_cv
        else "episodic_memory",
        recheck_neural_ensemble_mae=mae(mean_predictions, truth),
        recheck_seed_mae=[mae(p, truth) for p in predictions],
        recheck_memory_mae=mae(memory.values(x), truth),
        recheck_ridge_mae=mae(ridge.values(x), truth),
        old_neural_seed_mae=[r["reward_prediction_mae"] for r in old["evaluation"]],
        predictions=mean_predictions.tolist(),
        truth=truth.tolist(),
        outer_previously_seen=True,
        control_authorized=False,
        physical_control_benefit_verified=False,
        final_models_include_outer_after_recheck=True,
        note="Reward MAE is dimensionless, not diameter error or off-policy control benefit. Reused outer date is a diagnostic recheck, not new blind validation.",
    )
    if selected["config"]["mode"] == "response":
        raw = np.mean([m.predictions(x[:: len(GOALS)]) for m in models], axis=0)
        results["recheck_log_length_change_mae"] = mae(
            raw[:, 0] * 0.05, np.array([np.log(r["after"] / r["before"]) for r in outer])
        )
        results["recheck_final_cv_fraction_mae"] = mae(
            np.maximum(raw[:, 1] * 0.05, 0.0), np.array([r["post_cv"] for r in outer])
        )
    # The final all-record models are distinct from the evaluated 19-record models.
    for seed in SEEDS:
        fitted(rows, selected["config"], seed).save(output / f"final_all_seed_{seed}.pt")
    write(output / "results.json", results)
    source = output / "source_snapshot"
    source.mkdir()
    for path in (
        Path(__file__),
        Path("backend/optimization/steady_response_policy.py"),
        Path("backend/optimization/offline_policy.py"),
    ):
        shutil.copyfile(path, source / path.name)
    report = f"""# 小样本神经网络优化结果

训练响应{len(training)}条；三个向前日期折选择结构、正则和停止轮次。三个种子取平均。
选中配置：`{selected["config"]}`。每次实际响应计一条，目标重标记不增加实验数。

| 方法 | 内部向前日期平均MAE | 10月30日复核MAE |
|---|---:|---:|
| 优化神经网络 | {selected["mean_date_mae"]:.4f} | {results["recheck_neural_ensemble_mae"]:.4f} |
| 经验记忆型 | {memory_cv:.4f} | {results["recheck_memory_mae"]:.4f} |
| 内部选择的岭回归 | {ridge_choice["mean_date_mae"]:.4f} | {results["recheck_ridge_mae"]:.4f} |

旧神经网络三个种子的同日MAE：{results["old_neural_seed_mae"]}。
以上是无量纲奖励预测误差，不是微米误差。旧保守Q分数受悲观惩罚影响，
校准误差降低不能单独证明控制策略更优。10月30日已在上一轮查看，故仅作复核，
不能称为新的盲测或独立控制收益验证。

响应网络只拟合实际观察的对数长度变化和终点CV，目标奖励按已知公式计算。
直接Q小网络作为消融比较。浅层网络、岭回归先验、残差幅度正则、权重衰减、
梯度裁剪及内部日期选择训练轮次共同限制拟合自由度。全部折的均值和标准差仅由各自训练记录计算。
内部验证共使用3个日期、11条响应，调参仍有不确定性；没有增加数据支持范围。

`holdout_seed_*.pt`只使用19条训练记录；`final_all_seed_*.pt`在复核后使用全部26条。
三种子均值是报告中的神经网络预测方式，单个文件不是集成。
所有建议仍需已接受稳态窗口、同测量域和附近真实动作支持，`execute=False`。
历史像素长度标签质量和当前芯片标定问题不会被网络训练自动消除；未接通真实泵。
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    manifest = {
        str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in output.rglob("*") if p.is_file()
    }
    write(output / "manifest.json", manifest)
    print(
        json.dumps({k: v for k, v in results.items() if k.startswith("recheck_") or k == "inner_best_method"}),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.output)
