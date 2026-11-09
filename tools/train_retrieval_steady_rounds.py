"""Repeated-seed empirical/neural offline training with forward-date selection."""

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
from backend.optimization.retrieval_steady_policy import RetrievalPolicyEnsemble, RetrievalSteadyPolicy


SEEDS = (101, 202, 303, 404, 505)
EPOCHS = (50, 150, 400, 800)


def write(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def trajectories() -> list[dict]:
    configs = []
    for neighbors in (1, 3, 5, 7):
        for balanced in (False, True):
            configs.append(
                dict(
                    name=f"uniform_k{neighbors}_g{int(balanced)}",
                    stage="memory",
                    epochs=(0,),
                    params=dict(neighbors=neighbors, balance_groups=balanced),
                )
            )
    for neighbors in (3, 5):
        for bandwidth in (1.0, 2.0):
            configs.append(
                dict(
                    name=f"kernel_k{neighbors}_b{int(bandwidth)}",
                    stage="memory",
                    epochs=(0,),
                    params=dict(neighbors=neighbors, bandwidth=bandwidth, balance_groups=True),
                )
            )
        configs.append(
            dict(
                name=f"metric_k{neighbors}",
                stage="metric",
                epochs=EPOCHS,
                params=dict(neighbors=neighbors, bandwidth=1.0, balance_groups=True, learn_metric=True),
            )
        )
    for width in (4, 8):
        configs.append(
            dict(
                name=f"residual_uniform_w{width}",
                stage="residual",
                epochs=EPOCHS,
                params=dict(neighbors=3, width=width, correction_limit=0.25),
            )
        )
    for limit in (0.25, 0.5):
        configs.append(
            dict(
                name=f"residual_kernel_c{limit}",
                stage="residual",
                epochs=EPOCHS,
                params=dict(neighbors=5, bandwidth=1.0, balance_groups=True, width=4, correction_limit=limit),
            )
        )
    configs.append(
        dict(
            name="joint_metric_residual",
            stage="joint",
            epochs=EPOCHS,
            params=dict(
                neighbors=3, bandwidth=1.0, balance_groups=True, width=4, correction_limit=0.25, learn_metric=True
            ),
        )
    )
    return configs


def queries(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([features(r, g) for r in rows for g in GOALS]),
        np.array([reward(r, g) for r in rows for g in GOALS]),
    )


def metrics(values: list[float]) -> dict[str, float]:
    return dict(
        mean_date_mae=float(np.mean(values)),
        worst_date_mae=float(np.max(values)),
        date_std=float(np.std(values)),
        score=float(np.mean(values) + 0.25 * np.std(values)),
    )


def complexity(candidate: dict) -> int:
    params = candidate["params"]
    width = params.get("width", 0)
    return (9 * width + 1 if width else 0) + (6 if params.get("learn_metric") else 0)


def ordering(candidate: dict) -> tuple:
    return candidate["summary"]["score"], complexity(candidate), candidate["epoch"], candidate["id"]


def split(dataset: dict) -> tuple[list[dict], list[dict], list[tuple]]:
    rows = dataset["rows"]
    train_ids, check_ids = set(dataset["training_ids"]), set(dataset["evaluation_ids"])
    ids = [r["uid"] for r in rows]
    if len(set(ids)) != len(ids) or train_ids & check_ids or set(ids) != train_ids | check_ids:
        raise ValueError("Unique, complete, disjoint record partition required")
    train = [r for r in rows if r["uid"] in train_ids]
    check = [r for r in rows if r["uid"] in check_ids]
    if not train or not check or {r["group"] for r in train} & {r["group"] for r in check}:
        raise ValueError("Nonempty whole-group partition required")
    if max(r["date"] for r in train) >= min(r["date"] for r in check):
        raise ValueError("Diagnostic date must follow training dates")
    dates = sorted({r["date"] for r in train})
    folds = [
        (date, [r for r in train if r["date"] < date], [r for r in train if r["date"] == date])
        for date in dates
        if sum(r["date"] < date for r in train) >= 6
    ]
    if len(folds) < 4:
        raise ValueError("Four forward dates including a warm-up date required")
    return train, check, folds


def fitted_ensemble(rows: list[dict], candidate: dict) -> RetrievalPolicyEnsemble:
    seeds = SEEDS if candidate["epoch"] else SEEDS[:1]
    models = []
    for seed in seeds:
        model = RetrievalSteadyPolicy(**candidate["params"], seed=seed)
        model.fit(rows, epochs=max(1, candidate["epoch"]))
        models.append(model)
    return RetrievalPolicyEnsemble(models)


def run(dataset_path: Path, output: Path) -> None:
    if output.exists():
        raise ValueError("Refusing overwrite")
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    train, check, folds = split(dataset)
    scored_dates = [d for d, _, _ in folds[-3:]]
    runs = trajectories()
    candidates = {
        f"{run['name']}@{epoch}": dict(
            id=f"{run['name']}@{epoch}", stage=run["stage"], params=run["params"], epoch=epoch, folds=[]
        )
        for run in runs
        for epoch in run["epochs"]
    }
    output.mkdir(parents=True)
    write(
        output / "protocol.json",
        dict(
            dataset=str(dataset_path),
            dataset_sha256=hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
            trajectories=runs,
            seeds=SEEDS,
            candidates=len(candidates),
            scored_dates=scored_dates,
            folds=[
                dict(date=d, training_ids=[r["uid"] for r in tr], validation_ids=[r["uid"] for r in va])
                for d, tr, va in folds
            ],
            selection="mean date reward MAE + 0.25 * date standard deviation; ties prefer fewer parameters/epochs",
            training_neighbor_exclusion="entire acquisition group",
            movement_cost="query action exact",
            nested_forward="On each scored date choose configuration using only earlier validation dates",
            reused_diagnostic_ids=[r["uid"] for r in check],
            diagnostic_used_for_selection=False,
            fresh_blind_test=False,
            goal_copies_are_not_independent_experiments=True,
            control_authorized=False,
        ),
    )
    training_runs = 0
    for index, config in enumerate(runs):
        for date, training, validation in folds:
            x, truth = queries(validation)
            by_epoch = {e: [] for e in config["epochs"]}
            loss_by_seed = []
            for seed in SEEDS if max(config["epochs"]) else SEEDS[:1]:
                model = RetrievalSteadyPolicy(**config["params"], seed=seed)
                model.fit(
                    training,
                    epochs=max(1, max(config["epochs"])),
                    checkpoint_epochs=tuple(e for e in config["epochs"] if e),
                )
                training_runs += 1
                for epoch in config["epochs"]:
                    if epoch:
                        model.select_checkpoint(epoch)
                    by_epoch[epoch].append(model.values(x))
                loss_by_seed.append(dict(seed=seed, loss=model.loss))
            for epoch, predictions in by_epoch.items():
                average = np.mean(predictions, axis=0)
                candidates[f"{config['name']}@{epoch}"]["folds"].append(
                    dict(
                        date=date,
                        records=len(validation),
                        mae=float(np.mean(abs(average - truth))),
                        predictions=average.tolist(),
                        seed_mae=[float(np.mean(abs(p - truth))) for p in predictions],
                        loss_by_seed=loss_by_seed,
                    )
                )
            print(f"trajectory {index + 1}/{len(runs)} {config['name']} date={date} fits={training_runs}", flush=True)
        # Recoverable progress without exposing the diagnostic date to selection.
        write(output / "progress.json", dict(completed_trajectories=index + 1, training_runs=training_runs))
    ranking = []
    for candidate in candidates.values():
        candidate["summary"] = metrics([f["mae"] for f in candidate["folds"] if f["date"] in scored_dates])
        ranking.append(candidate)
    ranking.sort(key=ordering)
    winners = {
        stage: min((c for c in ranking if c["stage"] == stage), key=ordering)["id"]
        for stage in ("memory", "metric", "residual", "joint")
    }
    chosen = ranking[0]
    # Prequential retrospective evaluation: tuning on a date's own outcomes is
    # disallowed, even though these historical dates were used in earlier work.
    forward = []
    for date in scored_dates:
        earlier_rank = []
        for candidate in ranking:
            past = [f["mae"] for f in candidate["folds"] if f["date"] < date]
            earlier_rank.append(dict(**{k: v for k, v in candidate.items() if k != "summary"}, summary=metrics(past)))
        pick = min(earlier_rank, key=ordering)
        current = next(f for f in pick["folds"] if f["date"] == date)
        forward.append(
            dict(
                date=date,
                selected_id=pick["id"],
                earlier_summary=pick["summary"],
                evaluation_mae=current["mae"],
                records=current["records"],
            )
        )
    write(
        output / "selection.json",
        dict(
            selected_id=chosen["id"],
            stage_winners=winners,
            ranking=ranking,
            diagnostic_used=False,
            selected_before_diagnostic=True,
        ),
    )
    write(
        output / "forward_evaluation.json",
        dict(
            dates=forward,
            mean_date_mae=float(np.mean([f["evaluation_mae"] for f in forward])),
            retrospective_only=True,
            fresh_blind_test=False,
        ),
    )
    # All four family winners are frozen before any reused-date score is read.
    x, truth = queries(check)
    evaluation = {}
    for candidate_id in sorted(set(winners.values())):
        candidate = candidates[candidate_id]
        directory = output / "models" / candidate_id.replace("@", "_e")
        ensemble = fitted_ensemble(train, candidate)
        training_runs += len(ensemble.models)
        predictions = ensemble.values(x)
        ensemble.save(directory / "recheck")
        restored = RetrievalPolicyEnsemble.load(directory / "recheck")
        np.testing.assert_array_equal(predictions, restored.values(x))
        evaluation[candidate_id] = dict(
            mae=float(np.mean(abs(predictions - truth))),
            seed_mae=[float(np.mean(abs(m.values(x) - truth))) for m in ensemble.models],
            predictions=predictions.tolist(),
            inner_summary=candidate["summary"],
            ensemble_path=str(directory / "recheck"),
        )
        final = fitted_ensemble(dataset["rows"], candidate)
        training_runs += len(final.models)
        final.save(directory / "all_records")
        np.testing.assert_array_equal(
            final.values(x), RetrievalPolicyEnsemble.load(directory / "all_records").values(x)
        )
        evaluation[candidate_id]["all_records_path"] = str(directory / "all_records")
        print("frozen recheck", candidate_id, evaluation[candidate_id]["mae"], flush=True)
    memory = EpisodicSteadyPolicy()
    memory.fit(train)
    reference_path = dataset_path.parent.parent / "offline_rl_optimized_20261108_v1/results.json"
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    results = dict(
        training_records=len(train),
        diagnostic_records=len(check),
        all_records=len(dataset["rows"]),
        candidate_count=len(ranking),
        seed_count=len(SEEDS),
        actual_fit_runs=training_runs,
        selected_id=chosen["id"],
        selected_stage=chosen["stage"],
        stage_winners=winners,
        diagnostic=evaluation,
        old_memory_recheck_mae=float(np.mean(abs(memory.values(x) - truth))),
        previous_neural_recheck_mae=reference["recheck_neural_ensemble_mae"],
        previous_neural_inner_mean=reference["selected_neural"]["mean_date_mae"],
        forward_selection_mean_date_mae=float(np.mean([f["evaluation_mae"] for f in forward])),
        truth=truth.tolist(),
        repeated_diagnostic_not_blind=True,
        control_authorized=False,
        physical_control_benefit_verified=False,
        final_models_refitted_after_evaluation=True,
        note="All errors are dimensionless reward errors. More seeds/epochs are computation, not additional experiments. Development reused these historical dates; independent physical control validation remains outstanding.",
    )
    write(output / "results.json", results)
    write(
        output / "recommended_ensemble.json",
        dict(
            candidate_id=chosen["id"],
            path=evaluation[chosen["id"]]["all_records_path"],
            aggregation="mean_Q",
            execute=False,
            control_authorized=False,
            measurement_domain=train[0]["measurement_domain"],
        ),
    )
    source = output / "source_snapshot"
    source.mkdir()
    for p in [
        Path(__file__),
        Path("backend/optimization/retrieval_steady_policy.py"),
        Path("backend/optimization/steady_response_policy.py"),
        Path("backend/optimization/offline_policy.py"),
    ]:
        shutil.copyfile(p, source / p.name)
    table = "\n".join(
        f"| {stage} | {cid} | {candidates[cid]['summary']['mean_date_mae']:.4f} | "
        f"{candidates[cid]['summary']['worst_date_mae']:.4f} | {evaluation[cid]['mae']:.4f} |"
        for stage, cid in winners.items()
    )
    report = f"""# 多轮离线训练结果

训练{len(train)}条历史稳态响应；复核{len(check)}条；最终权重使用全部{len(dataset["rows"])}条。
固定比较{len(ranking)}个配置/检查点，{len(SEEDS)}个随机种子；实际拟合{training_runs}次（含无梯度经验对照）。
神经训练检查50、150、400、800轮，不将目标重标记、随机种子或图像帧视为新实验。

| 方法族 | 内部选出的配置 | 三日期平均MAE | 最差日期MAE | 旧日期复核MAE |
|---|---|---:|---:|---:|
{table}

最终离线候选：`{chosen["id"]}`，仅由内部平均MAE加0.25倍日期标准差选择。
上轮神经网络的旧日期复核MAE为{results["previous_neural_recheck_mae"]:.4f}，
原经验记忆型同日为{results["old_memory_recheck_mae"]:.4f}。
不得根据本表复核得分重新选择配置。

训练时排除同一采集组的全部邻居；经验预测保留实际响应的分布，
已知调流代价按查询动作计算。可训练距离权重限定在0.5至2倍，神经修正显式限幅。
拟合使用组均衡Huber损失、正则及梯度裁剪。集成分歧只是模型分歧，不是校准置信区间。

额外按“仅用更早验证日期选参数、在下一日期评分”复核，三个日期平均MAE为
{results["forward_selection_mean_date_mae"]:.4f}；各日期选择见`forward_evaluation.json`。
这些日期已在开发中多次使用，以上是回顾性评估，均不是外部盲测。
小样本下大量配置比较仍会产生选择偏差，不能据此宣称实际控制收益。

`recommended_ensemble.json`指向按内部准则选出的全数据模型；
使用`RetrievalPolicyEnsemble.load(目录)`加载并取成员Q分数均值。
`models/*/recheck/`只训练19条，`all_records/`为评估后26条重训；两者不可混用。
仅在稳态窗口已接受、测量域一致且有邻近真实动作支持时给出建议，始终`execute=False`。
当前历史像素标签不构成新芯片微米直径标定，真实设备及BO/MPC执行链未切换。
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    write(
        output / "manifest.json",
        {
            str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in output.rglob("*")
            if p.is_file() and p.name != "manifest.json"
        },
    )
    print(
        json.dumps(
            dict(
                selected=chosen["id"],
                fits=training_runs,
                score=chosen["summary"],
                diagnostic=evaluation[chosen["id"]]["mae"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.output)
