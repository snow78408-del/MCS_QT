"""Audit archived Tier 1 transactions and timing without opening hardware."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.campaign.tier1_control import Tier1Settings
from backend.campaign.tier1_theory import verify_transactions
from tools.closeout_tier1_live_20261210 import (
    OFFICIAL, REGISTRY_SHA256, digest, distribution, fmt, gate, inventory, read, stage_center, write,
)


RUN_IDS = OFFICIAL[1:]
SEALED_MANIFEST_SHA256 = "b999bd91a17f27421d44e80c9f90c200bbcbcaee09a133e7cf2e3181fcd458f1"
STAGES = ("dispatch_to_stop_started", "stop_and_verify", "write_and_verify_parameters",
          "verified_parameters_to_start", "start_and_verify_run")
TIMING = ("capture_to_recognition_ms", "window_aggregation_ms", "sample_window_s", "controller_solve_ms")
CODE = ("backend/campaign/tier1_theory.py", "backend/campaign/tier1_control.py", "backend/campaign/tier1_runtime.py",
        "tools/audit_tier1_live_theory_and_timing_20261211.py", "tools/closeout_tier1_live_20261210.py",
        "tools/run_control_tier1_experiment.py", "tests/test_tier1_pre_chip3_hardening_20261211.py",
        "docs/control_tier1_theory_and_stability_20261206.md")


def stage_samples(rows: list[dict]) -> dict[str, list[float]]:
    latencies = [row["window"].get("latency_ms") or {} for row in rows]
    return dict(capture_to_recognition_ms=[x for item in latencies for x in item.get("capture_to_recognition_ms", ())],
                window_aggregation_ms=[item.get("window_aggregate_ms") for item in latencies],
                sample_window_s=[row["window"]["source_end_s"] - row["window"]["source_start_s"] for row in rows],
                controller_solve_ms=[row.get("solve_ms") for row in rows])


def time_distributions(rows: list[dict]) -> dict:
    return {name: distribution(values) for name, values in stage_samples(rows).items()}


def audit_confirmed_restarts(data: dict) -> list[dict]:
    trace = data["trace"]
    confirmed = [tx for tx in data["transitions"] if tx["ok"]][:data["confirmed_restarts"]]
    dispatches = {row["transaction_id"]: row for row in trace if row.get("transaction_id")}
    end = trace[-1]["window"]["source_end_s"]
    observed = []
    for i, tx in enumerate(confirmed):
        dispatch = dispatches[tx["transaction_id"]]
        window = dispatch["window"]
        verified_s = tx["run_verified_s"]
        next_stop = confirmed[i + 1]["stop_started_s"] if i + 1 < len(confirmed) else None
        followup_end = min(end, next_stop) if next_stop is not None else end
        post = [row for row in trace if row["window"]["epoch"] == window["epoch"] + 1
                and row["window"]["source_start_s"] >= verified_s - 1e-8
                and row["window"]["source_end_s"] <= followup_end + 1e-8]
        first_centered = next((row["window"] for row in post
                               if (row["window"].get("metrology") or {}).get("wall_status") == "centered"), None)
        valid = sum(stage_center(row) is not None for row in post)
        feedback = sum(row["decision"].get("feedback_allowed") is True for row in post)
        blocked = [row["window"] for row in post if gate(row) == "wall_evidence_blocked"]
        captures = [(item["capture_monotonic"]) for item in window["metrology"].get("frame_sources", ())
                    if window["source_start_s"] <= item["capture_monotonic"] <= window["source_end_s"]]
        durations = tx["stages_s"]
        dispatch_to_verified = verified_s - window["source_end_s"]
        if not math.isclose(sum(durations[name] for name in STAGES), dispatch_to_verified, abs_tol=1e-8):
            raise ValueError(f"Five-stage timing does not reconcile for {tx['transaction_id']}")
        observed.append(dict(
            transaction_id=tx["transaction_id"], kind=tx["kind"], elapsed_s=dispatch["elapsed_s"],
            readback=tx["readback"], stop_started_s=tx["stop_started_s"], run_verified_s=verified_s,
            next_confirmed_action_stop_started_s=next_stop, followup_s=max(0., followup_end - verified_s),
            first_centered_wall_delay_s=first_centered["source_end_s"] - verified_s if first_centered else None,
            first_centered_wall_window_index=first_centered["window_index"] if first_centered else None,
            wall_reacquisition_right_censored=first_centered is None, post_restart_windows=len(post),
            valid_windows=valid, valid_window_ratio=valid / len(post) if post else None,
            feedback_eligible_windows=feedback, feedback_eligible_ratio=feedback / len(post) if post else None,
            wall_blocked_windows=len(blocked),
            wall_blocked_observation_s=sum(w["source_end_s"] - w["source_start_s"] for w in blocked),
            post_restart_window_indices=[row["window"]["window_index"] for row in post],
            dispatch_window_timing=time_distributions([dispatch]),
            pump_stages_ms={name: durations[name] * 1000. for name in STAGES},
            stop_to_verified_run_ms=(verified_s - tx["stop_started_s"]) * 1000.,
            dispatch_to_verified_run_ms=dispatch_to_verified * 1000.,
            observation_start_to_verified_run_ms=(verified_s - window["source_start_s"]) * 1000.,
            earliest_archived_source_capture_to_verified_run_ms=(verified_s - min(captures)) * 1000. if captures else None,
        ))
    return observed


def audit_run(name: str, data: dict, settings: Tier1Settings, source_hash: str) -> dict:
    if (data["mode"] != "live" or data["status"] != "completed" or not data["stop"]["verified"]
            or data["physical_diameter_validated"] is not False):
        raise ValueError(f"Unexpected source run provenance for {name}")
    result = verify_transactions(data, settings)
    transactions = audit_confirmed_restarts(data)
    if len(transactions) != data["confirmed_restarts"]:
        raise ValueError(f"Confirmed restart denominator is inconsistent for {name}")
    observer_updates = [row["window"]["source_end_s"] for row in data["trace"] if "observer_gain" in row["decision"]]
    return dict(id=name, source_sha256=source_hash, chip=data["chip"], arm=data["arm"], stop_verified=True,
                baseline_windows=len(data["baseline"]), control_windows=len(data["trace"]), theory=result,
                observer_gain_applicability="steady_windows" if result["steady_updates"] else "not_applicable",
                approved_update_gaps_s=distribution(b - a for a, b in zip(observer_updates, observer_updates[1:])),
                baseline_timing=time_distributions(data["baseline"]), control_timing=time_distributions(data["trace"]),
                transactions=transactions)


def build_report(runs: list[dict]) -> str:
    lines = ["# 2026-12-10 五份真机轨迹的 3 s 理论及时序复核", "",
             "以 `Tier1Settings.fast_live()` 复核，名义 3 s 窗、12 s 恢复门槛、20 窗预测时域。"
             "保持分母包含全部控制窗。观测器收缩只在具有稳态更新的窗口上检查。"
             "物理真值和逐窗扰动预算缺失，条件 ISS 包络未作物理验收。", "",
             "| 运行 | 合法保持窗 | 确认事务 | 最短复启至下次停泵 s | 次数严格上界 | 更新/稳态更新 | 最大稳态 ρ |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for run in runs:
        t = run["theory"]
        lines.append(f"| `{run['id']}` | {t['hold_pass']}/{t['hold_total']} | {t['confirmed']} | "
                     f"{fmt(t['minimum_confirmed_separation_s'], 3)} | {fmt(t['count_strict_upper'], 3)} | "
                     f"{t['accepted_updates']}/{t['steady_updates']} | {fmt(t['rho_observed'], 4)} |")
    lines.extend(["", "## 复启后壁线复核与有效窗", "",
                  "壁线重获从运行确认到首个壁线证据为 `centered` 的完整窗末。缺少重获窗时保留右删失状态。"
                  "分母为同一动作 epoch 内、至下一事务停泵起始前的完整观测窗。"
                  "最后一个 epoch 观察至该卷最后一个控制窗。有效窗要求完整滴、测量接受、覆盖至少 0.9。"
                  "恢复门控仍可阻止合格测量用于反馈，另列反馈允许窗。", "",
                  "| 运行 | 回执 | 重获 s | 有效窗/总窗 | 反馈允许窗/总窗 | 壁线阻断窗 | 窗起至运行确认 s |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for run in runs:
        for tx in run["transactions"]:
            den = tx["post_restart_windows"]
            lines.append(f"| `{run['id']}` | {tx['transaction_id']} | {fmt(tx['first_centered_wall_delay_s'], 3)} | "
                         f"{tx['valid_windows']}/{den} | {tx['feedback_eligible_windows']}/{den} | "
                         f"{tx['wall_blocked_windows']} | {tx['observation_start_to_verified_run_ms'] / 1000:.3f} |")
    lines.extend(["", "## 端到端耗时", "",
                  "表中为控制段 P50/P95。采→识按归档帧计，聚合为网关计时，求解按控制窗计。"
                  "三者可能与窗采集或派发区间重叠。逐笔五段时长直接由单调时标计算，"
                  "窗起至运行确认使用同一事务的两个时标。", "",
                  "| 运行 | 采→识 ms | 窗长 s | 聚合 ms | 求解 ms |",
                  "|---|---:|---:|---:|---:|"])
    for run in runs:
        t = run["control_timing"]
        terms = [f"{fmt(t[k]['p50'], 3)}/{fmt(t[k]['p95'], 3)}" for k in
                 ("capture_to_recognition_ms", "sample_window_s", "window_aggregation_ms", "controller_solve_ms")]
        lines.append(f"| `{run['id']}` | " + " | ".join(terms) + " |")
    lines.extend(["", "| 事务阶段 | 确认笔数 | P50 ms | P95 ms |", "|---|---:|---:|---:|"])
    transactions = [tx for run in runs for tx in run["transactions"]]
    for stage in STAGES:
        d = distribution(tx["pump_stages_ms"][stage] for tx in transactions)
        lines.append(f"| `{stage}` | {d['n']} | {fmt(d['p50'], 3)} | {fmt(d['p95'], 3)} |")
    lines.extend(["", "PI 的联合观测器检查不适用。其余运行的稳态收缩上界按实际记录的增益核对。"
                  "壁线、捕获和控制各分母及未观测区间完整保存在 `theory_and_timing_audit.json`。", ""])
    return "\n".join(lines)


def check_sealed_inputs(source: Path, closeout: Path) -> dict:
    old_manifest = closeout / "manifest.json"
    if digest(old_manifest) != SEALED_MANIFEST_SHA256:
        raise ValueError("Unexpected 2026-12-10 closeout manifest hash")
    prior = read(old_manifest)
    if Path(prior["source_directory"]).resolve() != source or inventory(source) != prior["source_files"]:
        raise ValueError("Original archive differs from the sealed input inventory")
    if inventory(closeout, exclude=("manifest.json",)) != prior["output_files"]:
        raise ValueError("Archived closeout outputs differ from the old manifest")
    return prior


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "closeout", "registry", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    source, closeout, registry, output = (getattr(args, key).resolve() for key in
                                          ("source", "closeout", "registry", "output"))
    if (any(output.is_relative_to(p) or p.is_relative_to(output) for p in (source, closeout))
            or registry.is_relative_to(output)):
        parser.error("Audit output must be separate from the read-only inputs")
    registry_before = digest(registry)
    if registry_before != REGISTRY_SHA256:
        raise ValueError("Unexpected default registry before the audit")
    preceding = check_sealed_inputs(source, closeout)
    settings = Tier1Settings.fast_live()
    inputs = {f"{run}.json": preceding["source_files"][f"{run}.json"] for run in RUN_IDS}
    runs = [audit_run(name, read(source / f"{name}.json"), settings, inputs[f"{name}.json"]) for name in RUN_IDS]
    transactions = [tx for run in runs for tx in run["transactions"]]
    aggregate = dict(hold_pass=sum(run["theory"]["hold_pass"] for run in runs),
                     hold_total=sum(run["theory"]["hold_total"] for run in runs),
                     maximum_observed_steady_rho=max(run["theory"]["rho_observed"] for run in runs
                                                    if run["theory"]["rho_observed"] is not None),
                     minimum_confirmed_separation_s=min(run["theory"]["minimum_confirmed_separation_s"] for run in runs),
                     steady_updates=sum(run["theory"]["steady_updates"] for run in runs),
                     wall_reacquisition_s=distribution(tx["first_centered_wall_delay_s"] for tx in transactions),
                     valid_windows=sum(tx["valid_windows"] for tx in transactions),
                     post_restart_windows=sum(tx["post_restart_windows"] for tx in transactions),
                     timing={key: distribution(tx[key] for tx in transactions) for key in (
                         "stop_to_verified_run_ms", "dispatch_to_verified_run_ms", "observation_start_to_verified_run_ms")})
    output.mkdir(parents=True, exist_ok=True)
    write(output / "theory_and_timing_audit.json",
          dict(hardware_operations=0, physical_diameter_validated=False, fast_live_settings=asdict(settings),
               runs=runs, aggregate=aggregate))
    (output / "theory_and_timing_audit.md").write_text(build_report(runs), encoding="utf-8")
    check_sealed_inputs(source, closeout)
    registry_after = digest(registry)
    if registry_after != registry_before:
        raise ValueError("Default registry changed during the audit")
    write(output / "manifest.json", dict(sha256_algorithm="SHA-256", source_directory=str(source), source_files=inputs,
          preceding_closeout_manifest_sha256=SEALED_MANIFEST_SHA256, default_json_before_sha256=registry_before,
          default_json_after_sha256=registry_after, output_files=inventory(output, exclude=("manifest.json",)),
          repo_sources={name: digest(ROOT / name) for name in CODE}))


if __name__ == "__main__":
    main()
