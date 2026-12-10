"""Summarize, audit and seal the 2026-12-10 Tier 1 archives using read-only inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_SHA256 = "64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc"
OFFICIAL = (
    "chip1_fixed_flow_baseline_fresh_frames", "chip1_proposed_main_validation", "chip1_retest_120s",
    "chip2_final_comparison_pi", "chip2_final_comparison_standard_mpc_live", "chip2_final_comparison_proposed_retry",
)
MAIN, RETEST = OFFICIAL[1:3]
MIN_COVERAGE = .9
TOLERANCE_UM = 1.
STEADY_COUNT = 5
RECOVERY_S = 18.
CODE = (
    "AGENTS.md", "backend/campaign/README.md", "backend/campaign/live_gateway.py", "backend/campaign/gates.py",
    "backend/campaign/models.py", "backend/campaign/chapter3_runtime.py", "backend/campaign/tier1_theory.py",
    "backend/campaign/tier1_runtime.py", "backend/campaign/tier1_control.py", "backend/campaign/tier1_supervision.py",
    "backend/vision/special_case_gate.py", "backend/orchestrator/vision_adapter.py", "backend/orchestrator/service.py",
    "tools/run_control_tier1_experiment.py", "tools/tier1_real_adapter_drill.py", "tools/control_tier1_sim_figures.py",
    "tools/benchmark_control_tier1_sim.py", "tools/tier1_blind_1204_unbiased.py",
    "tools/analyze_chip2_pancake_metrology.py", "tools/chip2_pancake_calibration.py", "tools/offline_sprint_io.py",
    "tools/closeout_tier1_live_20261210.py", "tools/tier1_live_figures_20261210.py",
    "tests/test_tier1_live_hardening_20261210.py", "docs/INDEX.md", "docs/control_tier1_theory_and_stability_20261206.md",
    "docs/control_tier1_paper_and_experiment_plan_20261206.md",
)
PRIOR_EVIDENCE = (
    "tier1_cleanup_and_live_bridge_20261208/report.md",
    "tier1_cleanup_and_live_bridge_20261208/manifest_v3_fixed.json",
    "tier1_cleanup_and_live_bridge_20261208/blind_1204_unbiased/manifest.json",
    "tier1_cleanup_and_live_bridge_20261208/blind_1204_unbiased/remeasurement.json",
    "tier1_cleanup_and_live_bridge_20261208/control_tier1_sim_benchmark_v3_fixed/report.md",
    "tier1_cleanup_and_live_bridge_20261208/control_tier1_sim_benchmark_v3_fixed/summary.json",
    "chip2_pancake_exposure_metrology_20261208/manifest.json",
    "chip2_pancake_exposure_metrology_20261208/report.md",
    "chip2_pancake_exposure_metrology_20261208_m2_review/calibrated_metrology_pancake_v2.json",
    "chip2_pancake_exposure_metrology_20261208_m2_review/manifest.json",
)


def digest(path: Path) -> str:
    hashed = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def inventory(folder: Path, *, exclude=()) -> dict:
    return {path.relative_to(folder).as_posix(): digest(path) for path in sorted(folder.rglob("*"))
            if path.is_file() and path.relative_to(folder).as_posix() not in exclude}


def distribution(values) -> dict:
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return dict(n=len(values), min=min(values, default=None), max=max(values, default=None),
                p50=float(np.percentile(values, 50)) if values else None,
                p95=float(np.percentile(values, 95)) if values else None)


def stage_center(row: dict) -> float | None:
    window = row["window"]
    center = window.get("median_um")
    # The fixed-flow field runner archived its fresh-frame admission outside the raw window.
    if (row.get("gate") == "accepted" and row.get("fresh_frame_coverage") is not None
            and row["fresh_frame_coverage"] >= MIN_COVERAGE and center is not None):
        return float(center)
    if (window.get("measurement_quality") == "accepted" and window.get("regime_label") == "complete_droplet"
            and window.get("coverage", 0.) >= MIN_COVERAGE and center is not None):
        return float(center)
    return None


def same_flow(a: dict | None, b: dict | None, tolerance=1e-4) -> bool | None:
    if a is None or b is None:
        return None
    return all(abs(a[k] - b[k]) <= tolerance for k in ("q1_ul_min", "q2_ul_min"))


def origin_of(trace: list[dict]) -> float:
    return trace[0]["window"]["source_start_s"] - trace[0]["elapsed_s"]


def seconds(window: dict) -> float:
    return window["source_end_s"] - window["source_start_s"]


def gate(row: dict) -> str | None:
    return row.get("gate") or (row.get("decision") or {}).get("gate") or row.get("action_reason")


def steady_slice(rows: list[dict], final_flow: dict | None, cutoff: float) -> list[dict]:
    for end in range(len(rows), STEADY_COUNT - 1, -1):
        candidate = rows[end - STEADY_COUNT:end]
        values = [stage_center(row) for row in candidate]
        windows = [row["window"] for row in candidate]
        if (any(value is None for value in values) or windows[0]["source_start_s"] < cutoff
                or not all(same_flow(w["flow_readback"], final_flow) for w in windows)
                or not all(a["epoch"] == b["epoch"] and b["window_index"] == a["window_index"] + 1
                           and -1e-6 <= b["source_start_s"] - a["source_end_s"] <= 1.
                           for a, b in zip(windows, windows[1:]))):
            continue
        if max(values) - min(values) <= 1.5 and abs(median(values[-2:]) - median(values[:2])) <= 1.:
            return candidate
    return []


def summarize_stages(data: dict) -> list[dict]:
    trace = data.get("trace", [])
    confirmed = [tx for tx in data.get("transitions", []) if tx.get("ok") and tx.get("run_verified_s") is not None]
    stages = []
    schedule = data.get("schedule") or ([[0., None]] if "fixed_flow" in data else [])
    for index, (scheduled_s, target) in enumerate(schedule):
        rows = [row for row in trace if row.get("ref_step", 0) == index]
        values = [value for row in rows if (value := stage_center(row)) is not None]
        target_state = rows[-1].get("target_status") if rows else None
        start = rows[0]["window"]["source_start_s"] if rows else None
        end = rows[-1]["window"]["source_end_s"] if rows else None
        changes = [tx for tx in confirmed if end is not None and tx["stop_started_s"] <= end]
        last = changes[-1] if changes else None
        final_flow = last["readback"] if last else (rows[-1]["window"]["flow_readback"] if rows else None)
        cutoff = last["run_verified_s"] + RECOVERY_S if last else -np.inf
        selected = steady_slice(rows, final_flow, cutoff)
        tail = [stage_center(row) for row in selected]
        center = median(tail) if tail else None
        tracking = target is not None and target_state == "accepted"
        errors = [abs(x - target) for x in tail] if tracking else []
        in_band = sum(abs(x - target) <= TOLERANCE_UM for x in values) if tracking else None
        state = ("not_entered" if not rows else "steady_observational_hold" if target is None and tail else
                 "steady_unconfirmed" if target is None else target_state
                 if not tracking else "steady_unconfirmed" if not tail else
                 "within_tolerance" if abs(center - target) <= TOLERANCE_UM else "outside_tolerance")
        stages.append(dict(index=index + 1, scheduled_s=scheduled_s, target_um=target, target_status=target_state,
                           status=state, recorded_windows=len(rows), valid_windows=len(values),
                           in_band_windows=in_band, duration_s=end - start if rows else None,
                           final_flow=final_flow, steady_windows=len(tail), steady_median_um=center,
                           steady_mae_um=sum(errors) / len(errors) if errors else None,
                           steady_in_band_windows=sum(x <= TOLERANCE_UM for x in errors) if errors else None,
                           steady_window_indices=[row["window"]["window_index"] for row in selected],
                           steady_interval_s=([selected[0]["window"]["source_start_s"],
                                               selected[-1]["window"]["source_end_s"]] if selected else None),
                           tail_age_at_stage_end_s=end - selected[-1]["window"]["source_end_s"] if selected else None))
    return stages


def transaction_rows(data: dict) -> list[dict]:
    trace = data.get("trace", [])
    transitions = data.get("transitions", [])
    tx_rows = []
    for tx in transitions:
        tx_id = tx["transaction_id"]
        dispatch_row = next((row for row in trace if row.get("transaction_id") == tx_id), None)
        epoch = dispatch_row["window"]["epoch"] + 1 if dispatch_row else None
        post = [row for row in trace if row["window"]["epoch"] == epoch]
        blocked = [row["window"] for row in post if gate(row) == "wall_evidence_blocked"]
        run_verified = tx.get("run_verified_s")
        tx_rows.append(dict(**tx, encoded_readback_match=same_flow(tx.get("encoded"), tx.get("readback")),
                            dispatch_elapsed_s=dispatch_row.get("elapsed_s") if dispatch_row else None,
                            post_restart_epoch=epoch, post_restart_windows=len(post),
                            wall_evidence_blocked_windows=len(blocked),
                            wall_evidence_blocked_observation_s=sum(seconds(w) for w in blocked),
                            wall_evidence_blocked_intervals_after_run_s=[
                                [w["source_start_s"] - run_verified, w["source_end_s"] - run_verified]
                                for w in blocked if run_verified is not None]))
    return tx_rows


def run_summary(file: Path, data: dict, source_hash: str) -> dict:
    trace = data.get("trace", [])
    baseline = data.get("baseline", [])
    status = data["status"]
    transactions = transaction_rows(data)
    terminal = next((row["window"]["flow_readback"] for row in reversed(baseline + trace)
                     if row["window"].get("flow_readback")), data.get("fixed_flow"))
    if transactions and transactions[-1]["ok"] and (
        not trace or transactions[-1]["run_verified_s"] >= trace[-1]["window"]["source_end_s"]
    ):
        terminal = transactions[-1]["readback"]
    reason = (data.get("error") or (baseline[-1].get("gate") if baseline and not trace and status != "completed" else None)
              or (trace[-1].get("action_reason") if trace and status != "completed" else None) or status)
    if status == "baseline_rejected" and not data.get("error"):
        reason = "baseline_anchor_not_admitted_under_field_rule"
    if status == "completed" and data.get("planned_windows", len(trace)) > len(trace):
        reason = "completed_by_elapsed_time_in_field_runner"
    return dict(id=file.stem, source=file.name, sha256=source_hash, formal=file.stem in OFFICIAL,
                status=status, exit_reason=reason, chip=data.get("chip"), arm=data.get("arm"),
                planned_windows=data.get("planned_windows"), completed_windows=len(trace), baseline_windows=len(baseline),
                baseline_last_steady_audit=next((row["steady_anchor_audit"] for row in reversed(baseline)
                                                 if "steady_anchor_audit" in row), data.get("steady_audit")),
                baseline_gate_counts=dict(Counter(gate(row) for row in baseline)),
                trace_gate_counts=dict(Counter(gate(row) for row in trace)),
                trace_action_reason_counts=dict(Counter(row["action_reason"] for row in trace if "action_reason" in row)),
                confirmed_restarts=data.get("confirmed_restarts"), oil_used_ul=data.get("oil_used_ul"),
                terminal_flow=terminal, stop_verified=data.get("stop", {}).get("verified"),
                stop_detail=data.get("stop", {}).get("detail"), stages=summarize_stages(data),
                capture_to_recognition_ms=distribution(ms for row in baseline + trace for ms in
                    (row["window"].get("latency_ms") or {}).get("capture_to_recognition_ms", [])),
                controller_solve_ms=distribution(row.get("solve_ms") for row in trace), transactions=transactions)


def raw_rows(source: Path, run: str) -> list[dict]:
    relative = Path(run + ".raw_frames")
    rows = [json.loads(line) for line in (source / relative / "raw_frames.ndjson").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        row["path"] = (relative / row["file"]).as_posix()
    return rows


def grayscale_stats(path: Path) -> tuple[int, float]:
    with Image.open(path) as image:
        gray = np.asarray(image.convert("L"))
        return int(np.ptp(gray)), float(gray.mean())


def fault_evidence(source: Path, trace: list[dict], rows: list[dict]) -> tuple[dict, list[dict], dict]:
    origin = origin_of(trace)
    holds = [row for row in trace if row["action_reason"] == "occlusion_hold"]
    assert holds and all(row.get("transaction_id") is None for row in holds)
    lo = holds[0]["window"]["source_start_s"]
    hi = holds[-1]["window"]["source_end_s"]
    near = [row for row in rows if lo - 5 <= row["capture_monotonic"] <= hi + 5]
    black = [row for row in near if (stats := grayscale_stats(source / row["path"]))[0] < 3 and stats[1] < 3]
    assert any(row["seq"] == 138 for row in black)
    pre = next(row for row in reversed(near) if row["seq"] < black[0]["seq"])
    post = next(row for row in near if row["seq"] > black[-1]["seq"])
    first = next(row for row in trace if row["window"]["source_start_s"] >= hi and stage_center(row) is not None)
    recovered = first["window"]
    rejected = [row for row in trace if row["target_status"] == "out_of_domain_rejected"]
    assert rejected and all(row.get("transaction_id") is None for row in rejected)
    t = lambda row: row["capture_monotonic"] - origin
    rejection_start = rejected[0]["elapsed_s"]
    result = dict(nominal_occlusion_s=20, black_frame_count=len(black),
                  black_first_last_elapsed_s=[t(black[0]), t(black[-1])],
                  onset_bracket_elapsed_s=[t(pre), t(black[0])], removal_bracket_elapsed_s=[t(black[-1]), t(post)],
                  duration_bounds_s=[t(black[-1]) - t(black[0]), t(post) - t(pre)],
                  gate_window_interval_s=[lo - origin, hi - origin], occlusion_hold_windows=len(holds),
                  occlusion_transactions=0, first_recovered_window_index=recovered["window_index"],
                  first_recovered_window_interval_s=[recovered["source_start_s"] - origin, recovered["source_end_s"] - origin],
                  first_recovered_window_diameter_um=stage_center(first),
                  rejection_target_um=rejected[0]["target_um"], rejection_interval_s=[
                      rejection_start, rejected[-1]["window"]["source_end_s"] - origin],
                  rejection_windows=len(rejected), rejection_transactions=0)
    return result, black, recovered


def visual_audit(source: Path, output: Path, runs: dict, by_id: dict, file_hashes: dict) -> dict:
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    main_rows = raw_rows(source, MAIN)
    trace = runs[MAIN]["trace"]
    main_origin = origin_of(trace)
    faults, black, recovered = fault_evidence(source, trace, main_rows)
    groups = []

    def add(label, run, rows, count=5, include_seq=None, **meta):
        if not rows:
            raise ValueError(f"No archival frames for {label}")
        picked = {rows[i]["seq"]: rows[i] for i in np.linspace(0, len(rows) - 1, min(count, len(rows)), dtype=int)}
        if include_seq is not None:
            picked[include_seq] = next(row for row in rows if row["seq"] == include_seq)
        frames = []
        for row in sorted(picked.values(), key=lambda r: r["seq"]):
            pp, mean = grayscale_stats(source / row["path"])
            if row["sha256"] != file_hashes[row["path"]]:
                raise ValueError(f"Raw frame hash mismatch for {row['path']}")
            frames.append(dict(**row, elapsed_s=row["capture_monotonic"] - origin_of(runs[run]["trace"]),
                               grayscale_peak_to_peak=pp, grayscale_mean=mean))
        groups.append(dict(stage=label, run=run, eligible_frames=len(rows), frames=frames, **meta))

    def inside(rows, low, high):
        return [row for row in rows if low <= row["capture_monotonic"] < high]

    for run in (RETEST, *OFFICIAL[3:]):
        rows = raw_rows(source, run)
        for stage in by_id[run]["stages"]:
            index = stage["index"]
            observed = [row for row in runs[run]["trace"] if row["ref_step"] == index - 1]
            interval = stage["steady_interval_s"]
            if interval is None:
                interval = [observed[-5]["window"]["source_start_s"], observed[-1]["window"]["source_end_s"]]
            label = f"{'Chip 1 retest' if run == RETEST else 'Chip 2 ' + by_id[run]['arm']} / step {index}"
            add(label, run, inside(rows, *interval), qualified_steady=bool(stage["steady_interval_s"]),
                interval_monotonic_s=interval)
    add("Chip 1 / blackout", MAIN, black, count=4, include_seq=138, nominal_occlusion_s=20)
    add("Chip 1 / first recovery window", MAIN, inside(main_rows, recovered["source_start_s"], recovered["source_end_s"]),
        recognized_window=recovered["window_index"])
    lo, hi = faults["rejection_interval_s"]
    add("Chip 1 / 90 um rejected", MAIN, inside(main_rows, main_origin + lo, main_origin + hi),
        rejection_status="out_of_domain_rejected")
    count = sum(len(group["frames"]) for group in groups)
    if count < 30:
        raise ValueError("At least 30 sampled unmodified frames are required")
    cols = max(len(group["frames"]) for group in groups)
    fig = Figure(figsize=(13, len(groups) * 1.44), dpi=160)
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(groups), cols, squeeze=False)
    fig.subplots_adjust(left=.22, right=.986, top=.970, bottom=.015, wspace=.10, hspace=.41)
    for i, group in enumerate(groups):
        for ax in axes[i]:
            ax.axis("off")
        desc = group["stage"].replace(" / ", "\n").replace("_", " ")
        if group.get("qualified_steady") is False:
            desc += "\nsteady unconfirmed"
        axes[i, 0].text(-.10, .5, desc, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=8.5)
        for ax, row in zip(axes[i], group["frames"]):
            with Image.open(source / row["path"]) as image:
                ax.imshow(np.asarray(image.convert("L")), vmin=0, vmax=255, cmap="gray", interpolation="nearest")
            ax.set_title(f"raw {row['seq']:05d} · frame {row['frame_id']}\n"
                         f"{row['elapsed_s']:.1f} s · range {row['grayscale_peak_to_peak']}", fontsize=7, pad=3)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [label.get_window_extent(renderer) for ax in fig.axes for label in [ax.title, *ax.texts]
             if label.get_text()]
    frame = fig.bbox
    clipped = sum(bool(box.x0 < frame.x0 or box.y0 < frame.y0 or box.x1 > frame.x1 or box.y1 > frame.y1)
                  for box in boxes)
    overlap = sum(bool(a.overlaps(b)) for i, a in enumerate(boxes) for b in boxes[i + 1:])
    max_alignment_px = max(float(np.ptp([ax.get_window_extent(renderer).y0 for ax in row])) for row in axes)
    if clipped or overlap or max_alignment_px > 1.:
        raise ValueError("The raw audit strip has clipped or overlapping captions or misaligned rows")
    fig.savefig(output / "raw_audit_strip.png", dpi=160)
    result = dict(total_sampled_frames=count, strata=groups, chip1_fault_evidence=faults,
                  rendered_qa=dict(text_collisions=overlap, clipped_labels=clipped,
                                   max_shared_row_edge_error_px=max_alignment_px, min_font_pt=7),
                  method="Evenly spaced archival frames in a preselected interval; force includes raw 00138. "
                         "Images are full-frame 8-bit grayscale with fixed 0–255 display limits. "
                         "Phase strata are timed from trace; frame-level shape labels require visual review.")
    write(output / "raw_frame_visual_audit.json", result)
    return result


def archive_attempts(source: Path, files: dict, run_ids: set[str]) -> list[dict]:
    log_paths = {path.stem: path for path in source.glob("*.log")}
    raw_paths = {p.name.removesuffix(".raw_frames"): p / "raw_frames.ndjson" for p in source.glob("*.raw_frames")}
    attempts = []
    for name in sorted((log_paths.keys() | raw_paths.keys()) - run_ids):
        log = log_paths.get(name)
        raw = raw_paths.get(name)
        lines = log.read_text(encoding="utf-8-sig", errors="replace").splitlines() if log else []
        errors = list(dict.fromkeys(line.strip() for line in lines if line.startswith(("RuntimeError:", "ValueError:",
                                                                                      "OSError:", "KeyboardInterrupt"))))
        sources = [p.relative_to(source).as_posix() for p in (log, raw) if p and p.is_file()]
        attempts.append(dict(id=name, status="log_error" if errors else "unsealed_outcome_unknown",
                             exit_reasons=errors, stop_verified=(False if any(
                                 "stop could not be verified" in line.lower() for line in errors) else None),
                             archived_frames=len(raw.read_text(encoding="utf-8").splitlines()) if raw and raw.is_file() else None,
                             pump_started_label_present=any("[ORCH][RUNNING] external Tier 1 running" in line for line in lines),
                             confirmed_restarts=None, oil_used_ul=None, terminal_flow=None, stages=None,
                             capture_to_recognition_ms=None, controller_solve_ms=None,
                             sources={name: files[name] for name in sources}))
    return attempts


def fmt(value, digits=2) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}" if isinstance(value, float) else str(value)


def latency_text(row: dict) -> str:
    return f"{fmt(row['p50'])}/{fmt(row['p95'])} ({row['n']})"


def flow_text(flow: dict | None) -> str:
    return f"{fmt(flow['q1_ul_min'])}/{fmt(flow['q2_ul_min'])}" if flow else "—"


def render_summary(output: Path, summary: dict) -> None:
    amounts = summary["denominator"]
    text = ["# 2026-12-10 真机闭环数据封存", "",
            f"运行结果 JSON 共 {amounts['run_jsons']} 份。正式完成 {amounts['official_completed']} 份，"
            f"其余 {amounts['not_completed_run_jsons']} 份。另有 {amounts['unsealed_attempts']} 份日志或原图留档尝试，"
            f"其中 {amounts['log_errors']} 份有明确日志异常。全目录 {amounts['all_jsons']} 份 JSON 均登记，"
            "包括派生复核、壁线元数据和预检。", "",
            "闭环反馈采用标定模型输出的去拖影体积等效球径。"
            "`physical_diameter_validated=False`，`acceptance_status=accepted_in_chip_bias_observed`。"
            "12-04 无适应跨片绝对偏差见 12-08 桥接报告 T3。", "",
            "## 运行全分母", "",
            "| 运行 | 状态 / 原因 | 基线/控制窗 | 停启 | 耗油 µL | 末次运行回读 Q1/Q2 | 采→识 P50/P95 ms (n) | 求解 P50/P95 ms (n) | 验停 | 原始 SHA-256 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|---|" ]
    for run in summary["runs"]:
        text.append(f"| `{run['id']}` | {run['status']} / {run['exit_reason']} | "
                    f"{run['baseline_windows']}/{run['completed_windows']} | {fmt(run['confirmed_restarts'])} | "
                    f"{fmt(run['oil_used_ul'])} | {flow_text(run['terminal_flow'])} | "
                    f"{latency_text(run['capture_to_recognition_ms'])} | {latency_text(run['controller_solve_ms'])} | "
                    f"{fmt(run['stop_verified'])} | `{run['sha256']}` |")
    text.extend(["", "## 台阶计量与达标", "", summary["steady_rule"], "",
                 "| 运行 | 目标 µm | 状态 | 稳态中位数 µm | 稳态 MAE µm | 稳态带内窗/稳态窗 | 全段带内窗/有效窗/全部窗 |",
                 "|---|---:|---|---:|---:|---:|---:|"])
    for run in summary["runs"]:
        for stage in run["stages"]:
            text.append(f"| `{run['id']}` | {fmt(stage['target_um'])} | {stage['status']} | "
                        f"{fmt(stage['steady_median_um'])} | {fmt(stage['steady_mae_um'])} | "
                        f"{fmt(stage['steady_in_band_windows'])}/{stage['steady_windows']} | "
                        f"{fmt(stage['in_band_windows'])}/{stage['valid_windows']}/{stage['recorded_windows']} |")
    tx = summary["pump_transactions"]
    text.extend(["", "## 真实泵事务与动作后壁线门控", "",
                 f"结构化回执共 {tx['receipts']} 笔，其中确认 {tx['confirmed']} 笔。编码与回读在 "
                 f"`1e-4 µL/min` 内一致 {tx['encoded_readback_match']}/{tx['confirmed']}。"
                 f"停泵发起至运行确认 P50/P95 为 {latency_text(tx['duration_s'])} s。各阶段分布和逐笔时标见 JSON。"
                 "壁线时间为同一动作后 epoch 内被阻断的观测窗时长之和。完整区间见 JSON。",
                 "", "| 运行 | 回执 | 动作 | 事务 s | 编码/回读一致 | 动作后壁线阻断窗 | 观测秒 |",
                 "|---|---|---|---:|---|---:|---:|"])
    for run in summary["runs"]:
        for row in run["transactions"]:
            text.append(f"| `{run['id']}` | {row['transaction_id']} | {row['kind']} | {fmt(row['duration_s'], 3)} | "
                        f"{fmt(row['encoded_readback_match'])} | {row['wall_evidence_blocked_windows']} | "
                        f"{fmt(row['wall_evidence_blocked_observation_s'])} |")
    text.extend(["", "## 日志或原图留档尝试", "",
                 "`—` 表示缺少结构化回执。源文件哈希及异常原文见 JSON。", "",
                 "| 尝试 | 证据状态 | 日志报错 | 原图帧 | 验停 |",
                 "|---|---|---|---:|---|"])
    for row in summary["unsealed_attempts"]:
        reason = " / ".join(row["exit_reasons"]).replace("|", "\\|") or "—"
        text.append(f"| `{row['id']}` | {row['status']} | {reason} | {fmt(row['archived_frames'])} | {fmt(row['stop_verified'])} |")
    faults = summary["chip1_fault_evidence"]
    text.extend(["", "## Chip 1 遮挡与拒接", "",
                 f"名义遮挡 {faults['nominal_occlusion_s']} s。原图时标约束遮挡时长为 "
                 f"{faults['duration_bounds_s'][0]:.2f}–{faults['duration_bounds_s'][1]:.2f} s。记录 "
                 f"{faults['occlusion_hold_windows']} 个遮挡保持窗，零次调泵。首个完整恢复窗为 "
                 f"{faults['first_recovered_window_index']}，读数 {faults['first_recovered_window_diameter_um']:.2f} µm。"
                 f"90.0 µm 请求共记录 {faults['rejection_windows']} 个域外拒接窗，零次调泵。", "",
                 "## 其他 JSON 文件", "", "| 文件 | 类型 | 源状态 | 原始 SHA-256 |", "|---|---|---|---|"])
    for item in summary["other_jsons"]:
        text.append(f"| `{item['source']}` | {item['kind']} | {fmt(item['status'])} | `{item['sha256']}` |")
    output.write_text("\n".join(text) + "\n", encoding="utf-8")


def collect(source: Path, output: Path, registry_hash: str) -> None:
    files = inventory(source)
    snapshot = output / "input_snapshot.json"
    inputs = dict(source_directory=str(source), files=files, default_json_sha256=registry_hash)
    if snapshot.exists():
        if read(snapshot) != inputs:
            raise ValueError("Input hashes differ from the first closeout snapshot")
    else:
        write(snapshot, inputs)
    runs, other, by_id = {}, [], {}
    for relative in files:
        if not relative.endswith(".json"):
            continue
        file = source / relative
        data = read(file)
        if isinstance(data, dict) and data.get("mode") == "live" and "trace" in data:
            runs[file.stem] = data
            by_id[file.stem] = run_summary(file, data, files[relative])
        else:
            detail = data if isinstance(data, dict) else {}
            kind = ("preflight" if detail.get("preflight_only") else "derived" if "arms" in detail or "steady_audit" in detail
                    else "image_or_wall_evidence")
            other.append(dict(source=relative, sha256=files[relative], kind=kind, status=detail.get("status"),
                              ready_for_hardware=detail.get("ready_for_hardware"),
                              failed_checks=[k for k, v in detail.get("checks", {}).items() if v is False]))
    if not all(name in runs and runs[name]["status"] == "completed" for name in OFFICIAL):
        raise ValueError("Formal closed-loop results and fixed-flow baseline must be present and completed")
    audit = visual_audit(source, output, runs, by_id, files)
    attempts = archive_attempts(source, files, set(runs))
    ordered = [by_id[name] for name in OFFICIAL] + [by_id[name] for name in sorted(runs.keys() - set(OFFICIAL))]
    transactions = [tx for run in ordered for tx in run["transactions"]]
    confirmed = [tx for tx in transactions if tx["ok"] and tx["run_verified_s"] is not None]
    tx_stages = sorted({name for tx in confirmed for name in tx.get("stages_s", {})})
    summaries = dict(
        date="2026-12-10", hardware_operations=0, physical_diameter_validated=False,
        acceptance_status="accepted_in_chip_bias_observed",
        feedback_quantity="Deblurred, in-chip calibrated, volume-equivalent spherical diameter estimated at generation ROI.",
        denominator=dict(run_jsons=len(runs), all_jsons=len(runs)+len(other), official_completed=len(OFFICIAL),
                         not_completed_run_jsons=sum(run["status"] != "completed" for run in ordered),
                         run_json_status_counts=dict(Counter(run["status"] for run in ordered)),
                         unsealed_attempts=len(attempts), log_errors=sum(r["status"] == "log_error" for r in attempts)),
        steady_rule="稳态取最终核验流量下、末次运行确认后至少 18 s 的最近 5 个连续合格窗。"
                    "要求完整成滴、覆盖 ≥90%、同 epoch，窗间隔 ≤1 s，窗中位数极差 ≤1.5 µm，"
                    "首末各两窗中位数差 ≤1.0 µm。MAE 以这 5 个窗中位数求平均。"
                    "±1 µm 带内窗按各窗中位数计，全段分母保留所有窗。稳态片段距台阶结束的间隔在 JSON 中登记。",
        runs=ordered, unsealed_attempts=attempts, other_jsons=other,
        pump_transactions=dict(receipts=len(transactions), confirmed=len(confirmed),
                               encoded_readback_match=sum(tx["encoded_readback_match"] is True for tx in confirmed),
                               duration_s=distribution(tx.get("duration_s") for tx in confirmed),
                               stages_s={name: distribution(tx.get("stages_s", {}).get(name) for tx in confirmed)
                                         for name in tx_stages}), chip1_fault_evidence=audit["chip1_fault_evidence"],
        archived_sources_verified_against_input_snapshot=False)
    # Confirm originals again at final sealing, after figures, testing and review.
    write(output / "daily_summary.json", summaries)
    render_summary(output / "daily_summary.md", summaries)


def seal(source: Path, output: Path, registry_hash: str) -> None:
    snapshot = read(output / "input_snapshot.json")
    if snapshot["source_directory"] != str(source) or inventory(source) != snapshot["files"]:
        raise ValueError("The original source tree differs from the input snapshot")
    if registry_hash != snapshot["default_json_sha256"]:
        raise ValueError("The default registry differs from the input snapshot")
    required = ["daily_summary.json", "daily_summary.md", "raw_frame_visual_audit.json", "raw_audit_strip.png",
                "gap_and_reviewer_risk_audit.md", "pytest.log", "figures/figure_qa.json"]
    if any(not (output / item).is_file() for item in required):
        raise ValueError("Closeout outputs are incomplete")
    tests = (output / "pytest.log").read_text(encoding="utf-8-sig").splitlines()
    if not {"Targeted exit code: 0", "Full exit code: 0"}.issubset(tests):
        raise ValueError("The test log must contain successful targeted and full-suite exits")
    summary = read(output / "daily_summary.json")
    summary["archived_sources_verified_against_input_snapshot"] = True
    write(output / "daily_summary.json", summary)
    prior_analysis = source.parent.parent / "analysis"
    previous = {name: digest(prior_analysis / name) for name in PRIOR_EVIDENCE}
    base_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True,
                               encoding="ascii").stdout.strip()
    manifest = dict(algorithm="SHA-256", source_directory=str(source), source_files=snapshot["files"],
                    default_json_before_sha256=snapshot["default_json_sha256"], default_json_after_sha256=registry_hash,
                    output_files=inventory(output, exclude=("manifest.json",)),
                    base_git_head=base_head, repo_sources={name: digest(ROOT / name) for name in CODE},
                    related_sealed_inputs=previous,
                    self_reference="manifest.json is excluded from output_files; hash the completed manifest externally.")
    write(output / "manifest.json", manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--seal", action="store_true", help="Confirm unchanged inputs and hash all deliverables")
    args = parser.parse_args()
    source, output, registry = args.source.resolve(), args.output.resolve(), args.registry.resolve()
    if output.is_relative_to(source) or source.is_relative_to(output) or registry.is_relative_to(output):
        parser.error("The output must be separate from all read-only inputs")
    checked = digest(registry)
    if checked != REGISTRY_SHA256:
        raise ValueError("Unexpected default recognition registry SHA-256")
    output.mkdir(parents=True, exist_ok=True)
    (seal if args.seal else collect)(source, output, checked)


if __name__ == "__main__":
    main()
