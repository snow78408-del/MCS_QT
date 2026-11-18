"""Offline learning permissions, demand-driven diagnostics and repeated-task costs."""
from __future__ import annotations

from collections import defaultdict
import copy
from dataclasses import asdict, dataclass, replace
import math

import numpy as np

from .learning_policy import PrivateReuseCache, ReuseIdentity, gated_calibration, learning_permission
from .models import canonical
from .offline_control import (
    ORIGIN, ScenarioMPC, SimulationCase, TwoLagPlant, calibrated_bank, declared_cases,
    initial_surrogates, select_probe, simulate_controller, simulate_probe, synthetic_anchor, update_posteriors,
)
from .online_learning import CoefficientPosterior


@dataclass(frozen=True)
class DemandSettings:
    maximum_probes: int = 8
    diagnostic_overhead_ul_per_task: float = 100.
    action_agreement_ul_min: float = 3.
    target_zone_um: float = .5

    def __post_init__(self) -> None:
        if (type(self.maximum_probes) is not int or not 1 <= self.maximum_probes <= 8
                or not all(math.isfinite(v) and v > 0 for v in
                           (self.diagnostic_overhead_ul_per_task, self.action_agreement_ul_min, self.target_zone_um))):
            raise ValueError("finite bounded demand policy required")


PROFILES = ("no_diagnostics", "fixed4_each_plain", "fixed4_each_gated", "fixed4_reuse_gated", "demand_reuse_gated")
TARGETS = ((75.2, 74.8), (76.5, 74.5), (74., 76.), (76., 75.5))


def assess_demand(bank, permission: dict, *, measured_baseline_um: float,
                  targets: tuple[float, float], settings: DemandSettings | None = None) -> dict:
    settings = settings or DemandSettings()
    if (not bank or not math.isfinite(measured_baseline_um) or measured_baseline_um <= 0 or not targets
            or not all(math.isfinite(v) and v > 0 for v in targets)):
        raise ValueError("finite measured baseline and task targets required")
    if max(abs(v - measured_baseline_um) for v in targets) <= settings.target_zone_um:
        return dict(need_probe=False, reason="measured_baseline_in_task_zone", action_spread_ul_min=0.,
                    calibration_sufficient=False)
    decisions = []
    for target in targets:
        actions = [ScenarioMPC([model], mode="single", baseline_um=measured_baseline_um).propose(60., target)["flow"]
                   for model in bank]
        decisions.append(float(np.max(np.ptp(np.asarray(actions), axis=0))))
    spread = max(decisions)
    qualified = permission.get("allow_independent_gains", False)
    need = not qualified or spread > settings.action_agreement_ul_min
    return dict(need_probe=need, reason="missing_independent_excitation" if not qualified else
                "candidate_actions_disagree" if need else "candidate_actions_agree",
                action_spread_ul_min=spread, calibration_sufficient=False,
                note="Agreement is a stopping heuristic, not model validation or control authorization.")


def _acquisition_posteriors(bank, permission):
    result = [CoefficientPosterior(m.coefficients) for m in bank]
    evidence = permission.get("posterior_evidence", [])
    for posterior, item in zip(result, evidence):
        size = len(item["mean"])
        posterior.covariance[:size, :size] = np.asarray(item["covariance"])
    return result


def collect_on_demand(case: SimulationCase, seed: int, task_index: int, existing: list[dict], *,
                      remaining_compatible_tasks: int, measured_baseline_um: float,
                      targets: tuple[float, float], settings: DemandSettings | None = None,
                      remaining_budget_ul: float | None = None) -> dict:
    settings = settings or DemandSettings()
    if (type(remaining_compatible_tasks) is not int or remaining_compatible_tasks < 1
            or type(task_index) is not int or task_index < 0 or len(existing) > settings.maximum_probes):
        raise ValueError("bounded current-context workload and diagnostic history required")
    curves = copy.deepcopy(existing)
    added, cost, checks = [], 0., []
    budget = settings.diagnostic_overhead_ul_per_task * remaining_compatible_tasks
    if remaining_budget_ul is not None:
        if not math.isfinite(remaining_budget_ul) or remaining_budget_ul < 0:
            raise ValueError("finite nonnegative remaining diagnostic budget required")
        budget = min(budget, remaining_budget_ul)
    while True:
        bank, permission = gated_calibration(curves)
        check = assess_demand(bank, permission, measured_baseline_um=measured_baseline_um,
                              targets=targets, settings=settings)
        checks.append(dict(check, curves=len(curves), newly_spent_ul=cost, budget_ul=budget))
        if not check["need_probe"]:
            stop = check["reason"]
            break
        if len(curves) >= settings.maximum_probes:
            stop = "diagnostic_count_cap_unresolved"
            break
        posteriors = _acquisition_posteriors(bank, permission)
        node = select_probe(bank, posteriors, [c["q_after"] for c in curves], "information")
        next_cost = (120 * sum(node) + 60 * sum(ORIGIN)) / 60.
        if cost + next_cost > budget + 1e-9:
            stop = "diagnostic_budget_cap_unresolved"
            break
        index = len(curves)
        curve = simulate_probe(case, seed, index, node, noise_seed=seed + 2000 + task_index * 20 + index)
        curves.append(curve)
        added.append(curve)
        cost += curve["declared_cost_ul"]
    return dict(bank=bank, curves=curves, new_curves=added, permission=permission, diagnostic_cost_ul=cost,
                checks=checks, stop_reason=stop, control_authorized=False)


def _fixed_probes(case: SimulationCase, seed: int, task_index: int) -> list[dict]:
    bank = initial_surrogates()
    posteriors = [CoefficientPosterior(m.coefficients) for m in bank]
    curves = []
    for index in range(4):
        node = select_probe(bank, posteriors, [c["q_after"] for c in curves], "information")
        curve = simulate_probe(case, seed, index, node, noise_seed=seed + 2000 + task_index * 20 + index)
        curves.append(curve)
        update_posteriors(bank, posteriors, [curve])
    return curves


def task_context(case: SimulationCase, seed: int, task_index: int) -> tuple[ReuseIdentity, SimulationCase]:
    batch = 1 if task_index < 10 else 2
    anchor = synthetic_anchor()
    identity = ReuseIdentity(f"synthetic/{case.name}/{seed}", "declared-delivery-v1", f"synthetic-fluid-batch-{batch}",
                             anchor.measurement_domain, (anchor.axial_um_per_px, anchor.width_um, anchor.depth_um))
    world = case if batch == 1 else replace(case, name=case.name + "-batch2", q2_gain=case.q2_gain * .7,
                                           q1_gain=case.q1_gain * .85,
                                           transport_delay_s=min(60., case.transport_delay_s + 5.))
    return identity, world


def run_workload(case: SimulationCase, seed: int, profile: str, task_count: int,
                 *, settings: DemandSettings | None = None, duration_s: int = 300) -> dict:
    if profile not in PROFILES or type(task_count) is not int or not 1 <= task_count <= 20:
        raise ValueError("declared profile and at most twenty tasks required")
    settings = settings or DemandSettings()
    cache = PrivateReuseCache()
    spent_by_context: dict[str, float] = defaultdict(float)
    tasks = []
    for index in range(task_count):
        identity, world = task_context(case, seed, index)
        targets = TARGETS[index % len(TARGETS)]
        noise_seed = seed + 70000 + index
        initial_world = TwoLagPlant(world, seed, noise_seed=noise_seed)
        baseline = float(np.mean([initial_world.advance().mean_um for _ in range(6)]))
        entry = cache.get(identity) if "reuse" in profile else None
        existing = cache.get_curves(identity) if "reuse" in profile else []
        stop_reason = "fixed_diagnostic_budget"
        demand_checks = []
        if profile == "no_diagnostics":
            curves, added = [], []
            bank, permission = gated_calibration([])
            stop_reason = "declared_no_diagnostics_baseline"
        elif profile == "demand_reuse_gated":
            # Planned metadata changes bound amortization; future observations
            # and latent plant parameters never enter this stopping decision.
            remaining = min(task_count - index, 10 - index % 10)
            planned_context_tasks = min(10, task_count - (index // 10) * 10)
            remaining_budget = max(0., planned_context_tasks * settings.diagnostic_overhead_ul_per_task
                                   - spent_by_context[identity.key])
            demand = collect_on_demand(world, seed, index, existing,
                remaining_compatible_tasks=remaining, measured_baseline_um=baseline, targets=targets, settings=settings,
                remaining_budget_ul=remaining_budget)
            bank, curves, added, permission = (demand[k] for k in ("bank", "curves", "new_curves", "permission"))
            stop_reason, demand_checks = demand["stop_reason"], demand["checks"]
        elif entry is not None:
            bank, curves, permission = entry["bank"], entry["curves"], entry["permission"]
            added = []
            stop_reason = "matching_private_parameter_cache"
        else:
            curves = _fixed_probes(world, seed, index)
            added = curves
            if profile == "fixed4_each_plain":
                bank, _ = calibrated_bank(curves, "bayesian")
                permission = dict(learning_permission(curves), applied_mode="unrestricted_bayesian_reference")
            else:
                bank, permission = gated_calibration(curves)
        if "reuse" in profile:
            cache.record_curves(identity, curves)
            cache.put(identity, bank, curves, permission)
        gated = profile != "fixed4_each_plain"
        detector = "bocpd" if "reuse" in profile or profile == "no_diagnostics" else "cusum"
        run = simulate_controller(world, seed, bank, mode="expected", learning_gates=gated,
                                  change_detector=detector, regime_aware=detector == "bocpd",
                                  duration_s=duration_s, noise_seed=noise_seed, target_pair=targets)
        invalidated = bool(run["change_events"]) and cache.invalidate(identity)
        control_volume = sum(run["metrics"]["control_requested_volume_ul"])
        baseline_volume = sum(run["metrics"]["baseline_requested_volume_ul"])
        diagnostic_volume = sum(c["declared_cost_ul"] for c in added)
        spent_by_context[identity.key] += diagnostic_volume
        compact_trace = [dict(end_s=row["observation"]["end_s"], measured_um=row["observation"]["mean_um"],
                              true_um=row["observation"]["true_mean_um"], target_um=row["target_um"], flow=row["flow"],
                              bias_um=row["observer_bias_um"], transient_um=row["observer_transient_um"],
                              allocation=row["state_learning_weights"], weights=row["weights"])
                         for row in run["trace"]]
        tasks.append(dict(task_index=index, identity=asdict(identity), identity_key=identity.key,
                          bank=[asdict(m) for m in bank], permission=permission, metrics=run["metrics"],
                          cache_hit=entry is not None, existing_curves=len(existing), new_probes=len(added),
                          diagnostic_volume_ul=diagnostic_volume, diagnostic_time_s=180 * len(added),
                          total_declared_volume_ul=diagnostic_volume + control_volume + baseline_volume,
                          total_declared_time_s=180 * len(added) + duration_s,
                          stop_reason=stop_reason, demand_checks=demand_checks, cache_invalidated=invalidated,
                          change_events=run["change_events"], calibration_curves=curves, trace=compact_trace))
    return dict(case=case.name, split=case.split, seed=seed, profile=profile, task_count=task_count,
                tasks=tasks, synthetic_only=True, control_authorized=False)


def workload_summary(workload: dict, *, count: int | None = None) -> dict:
    tasks = workload["tasks"] if count is None else workload["tasks"][:count]
    if not tasks:
        raise ValueError("nonempty scored workload required")
    return dict(case=workload["case"], split=workload["split"], seed=workload["seed"], profile=workload["profile"],
                task_count=len(tasks), mean_mae_um=float(np.mean([t["metrics"]["mae_um"] for t in tasks])),
                mean_band_fraction=float(np.mean([t["metrics"]["band_fraction"] for t in tasks])),
                total_declared_volume_ul=float(sum(t["total_declared_volume_ul"] for t in tasks)),
                volume_per_task_ul=float(np.mean([t["total_declared_volume_ul"] for t in tasks])),
                diagnostic_volume_ul=float(sum(t["diagnostic_volume_ul"] for t in tasks)),
                total_declared_time_s=float(sum(t["total_declared_time_s"] for t in tasks)),
                probes=sum(t["new_probes"] for t in tasks), cache_hits=sum(t["cache_hit"] for t in tasks),
                changes=sum(len(t["change_events"]) for t in tasks),
                constraint_violations=sum(t["metrics"]["constraint_violations"] for t in tasks))


def reuse_protocol(*, seeds: tuple[int, ...] = (314, 159), counts: tuple[int, ...] = (1, 5, 10, 20),
                   duration_s: int = 300) -> dict:
    import json
    if (not seeds or len(seeds) > 4 or len(set(seeds)) != len(seeds)
            or any(type(s) is not int or not 0 <= s < 2 ** 31 for s in seeds)
            or not counts or len(set(counts)) != len(counts)
            or any(type(n) is not int or not 1 <= n <= 20 for n in counts)
            or type(duration_s) is not int or not 180 <= duration_s <= 600 or duration_s % 10):
        raise ValueError("bounded unique workload sizes, seeds and virtual duration required")
    return json.loads(canonical(dict(schema="offline-private-reuse-v1", seeds=list(seeds), counts=sorted(counts),
        duration_s=duration_s, cases=[asdict(c) for c in declared_cases()], profiles=list(PROFILES),
        targets=TARGETS, demand_settings=asdict(DemandSettings()), context_change_task=11,
        observer_state_reused=False, historical_chip_ids_inferred=False, verification_is_blind=False,
        hardware_requested=False, control_authorized=False,
        note="Declared synthetic identities; independent noise per task, frozen world parameters per context. "
             "The same known case structures with new seeds do not constitute blind physical validation.")))


def run_reuse_benchmark(protocol: dict) -> dict:
    if protocol != reuse_protocol(seeds=tuple(protocol["seeds"]), counts=tuple(protocol["counts"]),
                                  duration_s=protocol["duration_s"]):
        raise ValueError("modified reuse-study protocol")
    workloads, scores = [], []
    for spec in protocol["cases"]:
        case = SimulationCase(**spec)
        for seed in protocol["seeds"]:
            for profile in protocol["profiles"]:
                sizes = protocol["counts"] if profile == "demand_reuse_gated" else [max(protocol["counts"])]
                for size in sizes:
                    workload = run_workload(case, seed, profile, size, duration_s=protocol["duration_s"])
                    workloads.append(workload)
                    if profile == "demand_reuse_gated":
                        scores.append(workload_summary(workload))
                    else:
                        scores.extend(workload_summary(workload, count=n) for n in protocol["counts"])
    grouped: dict[str, list] = defaultdict(list)
    for score in scores:
        grouped[f"{score['task_count']}/{score['profile']}"].append(score)
    summary = {key: {name: float(np.mean([r[name] for r in values])) for name in (
        "mean_mae_um", "mean_band_fraction", "volume_per_task_ul", "probes", "cache_hits", "changes")}
        for key, values in grouped.items()}
    return dict(schema="offline-private-reuse-results-v1", protocol=protocol, workloads=workloads,
                scores=scores, summary=summary, episode_runs=sum(len(w["tasks"]) for w in workloads),
                hardware_requested=False, control_authorized=False, physical_performance_validated=False)


def reuse_report(result: dict) -> str:
    lines = ["# 学习权限、按需诊断与多任务私库复用", "", "全部为独立合成对象；不代表真实芯片迁移或实机控制成绩。", "",
             "| 任务数／方案 | 平均MAE条件μm | 每任务总声明耗液μL | 总诊断次数 | 缓存命中 |", "| --- | ---: | ---: | ---: | ---: |"]
    for count in result["protocol"]["counts"]:
        for profile in PROFILES:
            score = result["summary"][f"{count}/{profile}"]
            lines.append(f"| {count}/{profile} | {score['mean_mae_um']:.4f} | {score['volume_per_task_ul']:.1f} | "
                         f"{score['probes']:.2f} | {score['cache_hits']:.2f} |")
    lines.extend(["", "固定方案可重用同一最长工作负荷的前缀；按需方案分别知道1/5/10/20任务计划，因此每个计划独立运行。",
                  "第11任务更换流体批次并改变对象参数，身份键随之变化；未知身份不可自动复用。",
                  "只复用模型参数和诊断数据，每个任务重新建立基线，观察器状态不复用。",
                  "按需停止可能是候选动作一致，也可能只是预算不足；两者不等于独立验证合格。",
                  "诊断采用120秒加60秒复位余量的声明开销，非已测硬件耗液或复位时间。",
                  "BOCPD为Student-t共轭预测的有界假设递推，另有工程报警条件；CUSUM基线仍保留。",
                  "ALPaCA跨任务神经先验、完整do-mpc多阶段树与DAFD流体数值特征不因本轮实现而被宣称完成。", ""])
    return "\n".join(lines)
