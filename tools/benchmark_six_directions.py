"""Run all six research directions offline with frozen code and causal paired scoring."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from backend.pid_control.model_library.change_benchmark import detection_protocol, evaluate_change_detection
from backend.pid_control.model_library.integrated_benchmark import (
    INTEGRATED_PROFILES, integrated_protocol, integrated_summary, run_integrated_workload,
)
from backend.pid_control.model_library.models import digest
from backend.pid_control.model_library.neural_prior import MetaSettings, train_neural_prior
from backend.pid_control.model_library.offline_control import SimulationCase
from backend.pid_control.model_library.research_tasks import evaluate_meta_adaptation, evaluate_fixed_adaptation, synthetic_meta_tasks
from backend.runtime_paths import user_data_dir
from tools.benchmark_library_architecture import read_shared_records, source_hashes, write_new


def research_sources() -> dict[str, str]:
    root = Path(__file__).resolve().parents[1]
    hashes = source_hashes()
    for name in ("tools/benchmark_six_directions.py", "tools/train_neural_library.py", "pyproject.toml"):
        hashes[name] = hashlib.sha256((root / name).read_bytes()).hexdigest()
    return hashes


def freeze_sources(output: Path, hashes: dict[str, str]) -> None:
    root = Path(__file__).resolve().parents[1]
    for name, expected in hashes.items():
        payload = (root / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("research source changed while freezing")
        target = output / "frozen_source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payload)


def report(result: dict) -> str:
    lines = ["# 六方向完整离线研究入口", "", "合成数据上的方法实现与对照，不授予真实控制资格。", ""]
    if "meta" in result:
        lines.extend(["## 独立任务少样本预测", "", "| 物理特征 | 适配样本 | log长度RMSE | 名义90%覆盖率 |", "| --- | ---: | ---: | ---: |"])
        for label, evaluation in result["meta"].items():
            for count, row in evaluation["summary"].items():
                lines.append(f"| {label} | {count} | {row['rmse_log_length']:.5f} | {row['coverage90']:.3f} |")
    if "control" in result:
        lines.extend(["", "## 因果闭环与私库复用", "", "| 方法 | MAE条件μm | 每任务总声明耗液μL | 求解P95毫秒 | 求解失败 | 输入违规 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for label, row in result["control"]["summary"].items():
            lines.append(f"| {label} | {row['mean_mae_um']:.4f} | {row['mean_total_volume_ul']:.1f} | {row['solve_p95_ms']:.1f} | "
                         f"{row['solver_failures']} | {row['constraint_violations']} |")
    if "detection" in result:
        lines.extend(["", "## 独立变化标签对照", "", "| 工况/方法 | 有效小时误报 | 检出比例 | 已检出延迟中位秒 |",
                      "| --- | ---: | ---: | ---: |"])
        for label, row in result["detection"]["summary"].items():
            rate = "—" if row["detection_rate"] is None else f"{row['detection_rate']:.3f}"
            delay = "—" if row["median_detected_delay_s"] is None else f"{row['median_detected_delay_s']:.1f}"
            lines.append(f"| {label} | {row['false_alarms_per_valid_hour']:.2f} | {rate} | {delay} |")
    lines.extend(["", "训练任务、测试任务及来源不交叉；固定阈值，未按核对结果选择参数。",
                  "神经先验使用可学习特征和完整高斯权重先验的条件预测NLL训练，并非原TensorFlow实验逐项复现。",
                  "多阶段控制实际调用do-mpc/IPOPT，分支动作受非预见性约束；三组离散参数不覆盖全部未知动力学。",
                  "主动实验使用有限候选、三点观测积分和未来动作重优化；不是无限时域最优双重控制或论文定理复现。",
                  "所列耗液包含诊断、基线和控制；合成复位时长不是实测硬件复位时间。",
                  "求解失败明确记录并保持上一已提交流量，不能从平均误差中删除。",
                  "真实多芯片证据与物性缺失无法由合成任务代替，训练产物一律不授予实机资格。", ""])
    return "\n".join(lines)


def workload_job(case_spec: dict, seed: int, profile: str, protocol: dict,
                  prior_payloads: dict) -> tuple[dict, object]:
    from backend.pid_control.model_library.neural_prior import NeuralPrior
    priors = {label: NeuralPrior(payload) for label, payload in prior_payloads.items()}
    return run_integrated_workload(SimulationCase(**case_spec), seed, profile, protocol, priors)


def control_workloads(protocol: dict, priors: dict, workers: int):
    """Only independent worlds run in parallel; every world's time stays causal."""
    jobs = [(case, seed, profile) for case in protocol["cases"] for seed in protocol["seeds"] for profile in INTEGRATED_PROFILES]
    payloads = {label: prior.payload for label, prior in priors.items()}
    if workers == 1:
        for case, seed, profile in jobs:
            yield workload_job(case, seed, profile, protocol, payloads)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(workload_job, case, seed, profile, protocol, payloads) for case, seed, profile in jobs]
            for future in as_completed(futures):
                yield future.result()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--section", choices=("all", "meta", "detection"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[607, 809])
    parser.add_argument("--tasks", type=int, default=3)
    parser.add_argument("--duration-s", type=int, default=240)
    parser.add_argument("--training-iterations", type=int, default=240)
    parser.add_argument("--database", type=Path, default=user_data_dir() / "models/response_library.sqlite3")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 4:
        parser.error("--workers must be between one and four")
    protocol = integrated_protocol(seeds=tuple(args.seeds), tasks=args.tasks, duration_s=args.duration_s,
                                   training_iterations=args.training_iterations)
    hashes = research_sources()
    args.output.mkdir(parents=True, exist_ok=False)
    freeze_sources(args.output, hashes)
    inventory = dict(database_available=args.database.exists(), real_cross_chip_meta_training_performed=False)
    records = read_shared_records(args.database) if args.database.exists() else []
    database_hash = hashlib.sha256(args.database.read_bytes()).hexdigest() if args.database.exists() else None
    admitted = [r for r in records if r.eligible and r.role == "adaptation"]
    chips = {r.chip_id for r in admitted if r.chip_id}
    inventory.update(admitted_adaptation_curves=len(admitted), explicitly_known_chips=len(chips),
                     unknown_chip_curves=sum(not r.chip_id for r in admitted),
                     real_cross_chip_training_ready=len(chips) >= 4,
                     data_hash=digest([asdict(r) for r in records]), database_sha256=database_hash)
    write_new(args.output / "protocol.json", dict(protocol, source_sha256=hashes, section=args.section, workers=args.workers,
        detection=detection_protocol(), real_inventory=inventory,
        runtime={name: version(name) for name in ("numpy", "scipy", "torch", "casadi", "do-mpc")}))
    result = dict(protocol=protocol, hardware_requested=False, control_authorized=False, physical_performance_validated=False)
    if args.section in {"all", "detection"}:
        result["detection"] = evaluate_change_detection()
        write_new(args.output / "detection.json", result["detection"])
        print("Completed paired BOCPD/CUSUM labelled trials.", flush=True)
    if args.section in {"all", "meta"}:
        import torch
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            training, train_records = synthetic_meta_tasks(protocol["meta_train_seed"], protocol["meta_train_tasks"], prefix="train")
            testing, test_records = synthetic_meta_tasks(protocol["meta_test_seed"], protocol["meta_test_tasks"], prefix="test")
            write_new(args.output / "meta_tasks.json", dict(training=train_records, testing=test_records))
            result["meta"], priors = {}, {}
            result["meta"]["fixed_features_reference"] = evaluate_fixed_adaptation(training, testing)
            for label, physical in (("without_physics", False), ("with_physics", True)):
                prior, training_log = train_neural_prior(training, MetaSettings(iterations=args.training_iterations), include_physics=physical)
                prior.save(args.output / f"prior_{label}.json")
                evaluation = evaluate_meta_adaptation(prior, training, testing)
                result["meta"][label], priors[label] = evaluation, prior
                write_new(args.output / f"meta_{label}.json", dict(training=training_log, evaluation=evaluation))
                print(f"Completed neural meta-training and held-out adaptation: {label}", flush=True)
            if args.section == "all":
                workloads, versions = [], []
                directory = args.output / "workloads"
                directory.mkdir()
                for workload, private in control_workloads(protocol, priors, args.workers):
                    name = f"{workload['case']}_{workload['seed']}_{workload['profile']}.json"
                    write_new(directory / name, workload)
                    versions.extend(private.export(args.output / "private_snapshots"))
                    workloads.append(workload)
                    print(json.dumps(dict(completed=len(workloads), case=workload["case"], seed=workload["seed"], profile=workload["profile"],
                          mae=float(np.mean([t['metrics']['mae_um'] for t in workload['tasks']])))), flush=True)
                workloads.sort(key=lambda w: (w["case"], w["seed"], w["profile"]))
                result["control"] = dict(workloads=workloads, summary=integrated_summary(workloads), private_versions=versions)
        finally:
            torch.set_num_threads(old_threads)
    write_new(args.output / "results.json", result)
    with (args.output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(report(result))
    if research_sources() != hashes or database_hash is not None and hashlib.sha256(args.database.read_bytes()).hexdigest() != database_hash:
        raise ValueError("sources or read-only input database changed; completion withheld")
    write_new(args.output / "completion.json", dict(source_unchanged=True, database_unchanged=True,
        workload_count=len(result.get("control", {}).get("workloads", [])), hardware_requested=False, control_authorized=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
