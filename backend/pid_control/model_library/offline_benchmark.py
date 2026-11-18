"""Fixed offline ablations and source manifests, separate from live qualification."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import json

import numpy as np

from ..historical_adapter import flow_features
from .offline_control import (
    DOMAIN, ORIGIN, SimulationCase, TwoLagPlant, calibrated_bank, collect_probes, declared_cases,
    diameters_from_log_length, simulate_controller, synthetic_anchor,
)
from .online_learning import LearningSettings
from .models import canonical


VARIANTS = {
    "nominal_single": ("none", "single", False),
    "scalar_single": ("scalar", "single", False),
    "bayesian_single": ("bayesian", "single", False),
    "bayesian_expected": ("bayesian", "expected", False),
    "bayesian_worst": ("bayesian", "worst", False),
    "bayesian_worst_regime": ("bayesian", "worst", True),
}


def simulation_protocol(*, seeds: tuple[int, ...] = (101, 202, 901),
                        cases: list[SimulationCase] | None = None, duration_s: int = 300) -> dict:
    if (not seeds or len(seeds) > 8 or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not 0 <= s < 2 ** 31 for s in seeds)
            or type(duration_s) is not int or not 180 <= duration_s <= 600 or duration_s % 10):
        raise ValueError("bounded unique seeds and ten-second run duration required")
    cases = declared_cases() if cases is None else cases
    if not cases or len({c.name for c in cases}) != len(cases):
        raise ValueError("unique declared synthetic cases required")
    result = dict(schema="offline-architecture-protocol-v1", seeds=list(seeds), cases=[asdict(c) for c in cases],
                duration_s=duration_s, period_s=10, domain=asdict(DOMAIN), geometry=asdict(synthetic_anchor()),
                learning_settings=asdict(LearningSettings()), variants={k: list(v) for k, v in VARIANTS.items()},
                probe_budgets=[0, 1, 2, 4, 8], control_probe_budget=4,
                acquisition_strategies=["space_filling", "information"],
                static_query_flows=[[53., 20.5], [58., 21.5], [62., 24.], [67., 23.],
                                    [69., 24.5], [56., 24.], [64., 21.]],
                identification_scope="synthetic-only, fixed world parameters, independent probe/control noise seeds",
                calibration_cost_assumption="120s point-sampled probe +60s fresh-baseline/reset allowance",
                prediction_support="declared synthetic box; not a certified private-chip support region",
                controller_baseline="common move-blocked offline MPC; not the existing production controller",
                verification_is_blind=False, uncertainty_calibrated=False,
                hardware_requested=False, control_authorized=False, real_closed_loop_verified=False)
    return json.loads(canonical(result))


def _learning_scores(case: SimulationCase, seed: int, curves: list[dict], protocol: dict, strategy: str) -> list[dict]:
    query = np.asarray(protocol["static_query_flows"], float)
    truth_world = TwoLagPlant(case, seed, noise_seed=seed + 99999)
    # Oracle values enter scoring AFTER all probe selections; never acquisition.
    truth = np.asarray([truth_world.scoring_equilibrium(q) for q in query])
    delta = np.asarray([flow_features(q, True) - flow_features(ORIGIN, True) for q in query])
    rows = []
    for budget in protocol["probe_budgets"]:
        for method in ("scalar", "bayesian"):
            bank, posteriors = calibrated_bank(curves[:budget], method)
            center = bank[len(bank) // 2]
            prediction = diameters_from_log_length(delta @ center.coefficients, synthetic_anchor())
            rows.append(dict(case=case.name, split=case.split, seed=seed, strategy=strategy, budget=budget,
                             method=method, mae_um=float(np.mean(abs(prediction - truth))),
                             predictions_um=prediction.tolist(), truth_um=truth.tolist(),
                             diagnostic_cost_ul=float(sum(c["declared_cost_ul"] for c in curves[:budget])),
                             posterior=posteriors[len(bank) // 2].evidence if method == "bayesian" else None,
                             validation_kind="synthetic latent equilibrium at standardized initial memory/time",
                             physical_accuracy_verified=False))
    return rows


def summarize_simulation(runs: list[dict]) -> dict:
    grouped: dict[str, list] = defaultdict(list)
    references = {(r["case"], r["seed"]): r for r in runs if r["variant"] == "nominal_single"}
    for run in runs:
        grouped[run["variant"]].append(run)
    result = {}
    for name, values in grouped.items():
        metrics = [r["metrics"] for r in values]
        differences = [r["metrics"]["mae_um"] - references[(r["case"], r["seed"])]["metrics"]["mae_um"] for r in values]
        result[name] = dict(runs=len(values), mean_mae_um=float(np.mean([m["mae_um"] for m in metrics])),
                            mean_band_fraction=float(np.mean([m["band_fraction"] for m in metrics])),
                            mean_late_mae_um=float(np.mean([m["late_mae_um"] for m in metrics])),
                            mean_transactions=float(np.mean([m["transactions"] for m in metrics])),
                            mean_control_volume_ul=float(np.mean([sum(m["control_requested_volume_ul"]) for m in metrics])),
                            mean_total_declared_volume_ul=float(np.mean([
                                sum(r["metrics"]["control_requested_volume_ul"])
                                + sum(r["metrics"]["baseline_requested_volume_ul"]) + r["diagnostic_cost_ul"] for r in values])),
                            mean_solve_p95_ms=float(np.mean([m["solve_p95_ms"] for m in metrics])),
                            improved=sum(d < -1e-8 for d in differences), unchanged=sum(abs(d) <= 1e-8 for d in differences),
                            worse=sum(d > 1e-8 for d in differences),
                            constraint_violations=int(sum(m["constraint_violations"] for m in metrics)))
    return result


def run_simulation_benchmark(protocol: dict) -> dict:
    expected = simulation_protocol(seeds=tuple(protocol["seeds"]),
                                   cases=[SimulationCase(**{**c, "tau_first_s": tuple(c["tau_first_s"]),
                                        "tau_second_s": tuple(c["tau_second_s"]),
                                        "missing_period_ends_s": tuple(c["missing_period_ends_s"])}) for c in protocol["cases"]],
                                   duration_s=protocol["duration_s"])
    # No silent reuse under a modified objective, geometry, seed or budget.
    if expected != protocol:
        raise ValueError("simulation protocol differs from the declared fixed benchmark")
    cases = [SimulationCase(**c) for c in protocol["cases"]]
    runs, learning, probes = [], [], []
    for case in cases:
        for seed in protocol["seeds"]:
            for strategy in protocol["acquisition_strategies"]:
                curves = collect_probes(case, seed, count=8, strategy=strategy)
                probes.append(dict(case=case.name, seed=seed, strategy=strategy, curves=curves))
                learning.extend(_learning_scores(case, seed, curves, protocol, strategy))
                if strategy != "information":
                    continue
                for name, (calibration, mode, regime) in VARIANTS.items():
                    chosen = [] if calibration == "none" else curves[:protocol["control_probe_budget"]]
                    bank, _ = calibrated_bank(chosen, calibration)
                    run = simulate_controller(case, seed, bank, mode=mode, regime_aware=regime,
                                              duration_s=protocol["duration_s"])
                    runs.append(dict(run, variant=name, split=case.split, calibration=calibration,
                                     probe_count=len(chosen), diagnostic_cost_ul=sum(c["declared_cost_ul"] for c in chosen)))
    return dict(schema="offline-architecture-simulation-v1", protocol=protocol,
                summary=summarize_simulation(runs), runs=runs, learning_curves=learning, probe_histories=probes,
                source_kind="synthetic_only", real_closed_loop_verified=False, control_authorized=False)


def markdown_report(replay: dict | None, simulation: dict | None) -> str:
    lines = ["# 共库／私库架构离线对照", "", "本报告分别记录真实历史预测和合成对象闭环；两者不合并为实机成绩。", ""]
    if replay is not None:
        lines.extend(["## 真实历史的因果回放", "",
                      f"有效候选响应{replay['available_curves']}条；两种形式共同支持{len(replay['common_supported_curves'])}条。",
                      "过去日期拟合先验，当前响应逐窗揭示；目标箱统计量保持历史定义，不输出假定微米精度。", "",
                      "| 二次形式／方法 | 10秒log RMSE | 30秒log RMSE | 60秒log RMSE |", "| --- | ---: | ---: | ---: |"])
        for method in ("persistence", "nominal", "residual_ema", "scalar", "bayesian", "bayesian_regime"):
            scores = [replay["summary_common_support"].get(f"quadratic/{h}/{method}", {}).get("log_rmse") for h in (10, 30, 60)]
            cells = ["未支持" if v is None else f"{v:.6f}" for v in scores]
            lines.append(f"| {method} | " + " | ".join(cells) + " |")
        lines.extend(["", "全部线性／二次结果、缺测、覆盖失败及变化提示保存在JSON。协方差与90%名义带尚未校准，",
                      "单次阶跃前缀更新不代表两路物理增益已辨识，当前数据不支持跨芯片效果结论。", ""])
    if simulation is not None:
        lines.extend(["## 独立合成对象闭环", "", "控制器和对象采用不同结构；对象有双级执行器动态、迟滞、漂移、重启及缺测。",
                      "基线为本次共同枚举器的单模型MPC，不是正式控制器。各方法的假设、随机种子和参数在运行前冻结。", "",
                      "| 方法 | MAE条件μm | ±1条件μm比例 | 事务数 | 含预实验的声明耗液μL | 改善／持平／退步 |", "| --- | ---: | ---: | ---: | ---: | --- |"])
        for name, score in simulation["summary"].items():
            lines.append(f"| {name} | {score['mean_mae_um']:.4f} | {score['mean_band_fraction']:.2%} | "
                         f"{score['mean_transactions']:.2f} | {score['mean_total_declared_volume_ul']:.1f} | "
                         f"{score['improved']}/{score['unchanged']}/{score['worse']} |")
        lines.extend(["", "nominal不使用预实验，其他方法使用相同4次信息选点观测；预实验开销显式计入。",
                      "预实验按120秒诊断加60秒新基线／复位预算计费，此预算不是实物已测复位时间。",
                      "少样本曲线另比较0/1/2/4/8次、空间覆盖与信息选点；oracle真值只用于事后评分。",
                      "所有预先声明的development/verification情景及退步结果保留；核对集不声称独立盲测。", ""])
    lines.extend(["## 采用范围", "", "此入口不加载设备服务，不写共库或私库，不更改正式控制资格。",
                  "离线预测与仿真收益仅用于选择后续研究候选；未连接泵、相机或串口。", ""])
    return "\n".join(lines)
