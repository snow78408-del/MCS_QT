"""Replay frozen Tier 1 frames through production vision and both gateway versions."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
from dataclasses import fields, replace
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import monotonic
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.campaign.gates import check_steady_windows
from backend.campaign.live_gateway import LiveOrchestratorGateway
from backend.campaign.models import FlowPair, WindowObservation
from backend.campaign.tier1_supervision import FaultTolerantSupervisoryGate, Tier1Metrology
from backend.orchestrator.vision_adapter import PipelineVisionService
from backend.vision.default_recognition import bundle_sources
from backend.vision.fixed_view import FixedDropletView
from backend.vision.review_coordinates import bounded_channel_view
from backend.vision.special_case_gate import isolate_upstream_ribbon
from tools.closeout_tier1_live_20261210 import fault_evidence, raw_rows
from tools.offline_sprint_io import ANALYSIS, DEFAULT_REGISTRY, EXPERIMENTS, digest, grayscale, offline_models, png, read, write
from tools.tier1_real_adapter_drill import run_drill

BASELINE = "2a62a8837bc1c61b55ddc125250fa8cd580a7fcf"
REGISTRY_SHA = "64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc"
SOURCE = EXPERIMENTS / "tier1_live_20261211"
FAULT_SOURCE = EXPERIMENTS / "tier1_live_20261210"
OUTPUT = ANALYSIS / "tier1_continuity_fix_validation_20261211"
GATEWAY_CODE = "backend/campaign/live_gateway.py"
RUNS = (
    "chip5_session_01_standard_mpc", "chip5_session_01_proposed", "chip5_session_01_discrete_pi",
    "chip4_offset_proposed_fixed_view_02", "chip4_offset_discrete_pi_fixed_view_02",
)


def old_gateway():
    source = subprocess.check_output(["git", "show", f"{BASELINE}:{GATEWAY_CODE}"], cwd=ROOT)
    name = "backend.campaign._continuity_frozen_gateway"
    module = ModuleType(name)
    module.__package__ = "backend.campaign"
    sys.modules[name] = module
    exec(compile(source, f"{BASELINE}:{GATEWAY_CODE}", "exec"), module.__dict__)
    return module.LiveOrchestratorGateway


def record_input(path, touched, expected=None):
    value = digest(path)
    if expected is not None and expected != value:
        raise ValueError(f"SHA-256 mismatch: {path}")
    touched[str(path)] = value


def get_flow(value):
    return FlowPair(value["q1_ul_min"], value["q2_ul_min"]) if value is not None else None


def get_window(row):
    payload = row["window"]
    names = {field.name for field in fields(WindowObservation)}
    window = {name: value for name, value in payload.items() if name in names}
    window["flow_readback"] = get_flow(window["flow_readback"])
    return WindowObservation(**window)


def historical_gate(row):
    return row.get("gate") or (row.get("decision") or {}).get("gate")


def receipt_rows(receipt):
    return [("baseline", row) for row in receipt["baseline"]] + [
        (f"step_{row['ref_step']}", row) for row in receipt["trace"]]


def interval_summary(entries, ratio):
    """Use the production steadiness rules within each contiguous trial stage."""
    accepted = sum(ok for _, _, ok in entries)
    longest = 0
    streak = []
    for stage, window, ok in entries:
        if not ok:
            streak.clear()
            continue
        if streak:
            prev_stage, prev = streak[-1]
            flow = window.flow_readback
            if (stage != prev_stage or window.epoch != prev.epoch or window.window_index != prev.window_index + 1
                    or window.source_start_s - prev.source_end_s > 1. or flow is None
                    or prev.flow_readback is None or not flow.matches(prev.flow_readback, tol_ul_min=.05)):
                streak.clear()
        streak.append((stage, window))
        longest = max(longest, len(streak))
    steady_ends = [row[1].window_index for i, row in enumerate(entries[4:], 4)
                   if all(ok and stage == row[0] for stage, _, ok in entries[i-4:i+1])
                   and check_steady_windows([w for _, w, _ in entries[i-4:i+1]],
                                            min_coverage=ratio)["steady"]]
    return dict(accepted=accepted, total=len(entries), longest_accepted_streak=longest,
                steady_five_count=len(steady_ends), first_steady_five_end=next(iter(steady_ends), None))


def full_log_coverage(rows):
    """Re-evaluate F3 using old diameters and the full-rate timestamps actually saved."""
    original, projected = [], []
    for stage, row in rows:
        w = get_window(row)
        meta = w.metrology or {}
        gate = historical_gate(row)
        accepted = gate == "accepted" and w.is_valid(.90)
        original.append((stage, w, accepted))
        stamps = list(dict.fromkeys(frame["capture_monotonic"] for frame in meta.get("frame_sources", ())))
        count = meta.get("fresh_frames")
        applicable = (count == len(stamps) and len(stamps) >= 6 and stamps[-1] - stamps[0] >= 1.5 - 1e-8
                      and all(0 < b - a <= .8 + 1e-8 for a, b in zip(stamps, stamps[1:])))
        safe = (gate in {"accepted", "measurement_hold"} and meta.get("wall_status") == "centered"
                and meta.get("coherent_readback") is True and meta.get("readback_in_calibration_domain") is True
                and meta.get("static_artifact") is False and meta.get("optical_fault") is False
                and meta.get("gate_evidence_missing") is False and w.filament_frame_fraction == 0
                and w.flow_readback is not None and w.regime_label in {"undetermined", "complete_droplet"})
        keep = bool(safe and applicable and w.center_um is not None and w.valid_frames >= 5
                    and w.valid_frames / count >= .75)
        if keep:
            w = replace(w, expected_frames=count, regime_label="complete_droplet", measurement_quality="accepted")
        projected.append((stage, w, keep))
    return {"old": interval_summary(original, .90), "f3_projection": interval_summary(projected, .75)}


class SnapshotTape:
    """Mock readback at a single archived flow with actual capture times."""

    def __init__(self, window, snapshots):
        self.now = window.source_start_s
        self.stamps = [snap.capture_monotonic for snap in snapshots]
        self.snapshots = snapshots
        q1, q2 = window.flow_readback.as_tuple()
        self.pump = SimpleNamespace(connected=True, comm_established=True, running=True, q1_actual=q1, q2_actual=q2)

    def get_snapshot(self):
        index = bisect_right(self.stamps, self.now) - 1
        return SimpleNamespace(pump_state=self.pump, recognition=self.snapshots[index] if index >= 0 else None)

    def sleep(self, duration):
        next_capture = bisect_right(self.stamps, self.now)
        deadline = self.now + duration
        self.now = min(deadline, self.stamps[next_capture]) if next_capture < len(self.stamps) else deadline


def make_gateway(cls, metrology, *, old=False, window=None, records=()):
    if window is None:
        bench = SimpleNamespace(get_snapshot=lambda: None)
        timing = {}
    else:
        bench = SnapshotTape(window, records)
        timing = dict(window_duration_s=window.source_end_s - window.source_start_s, poll_interval_s=.05,
                      clock_fn=lambda: bench.now, sleep_fn=bench.sleep)
    return cls(bench, initial_oil_ul=1000., initial_water_ul=1000., flow_executor=lambda *_a, **_k: None,
               tier1_metrology=metrology, fresh_frame_coverage=True, min_fresh_frames=5 if old else 6,
               min_fresh_valid_ratio=.9 if old else .75, min_upstream_ribbon_reach=.5, **timing)


def replay_one_window(cls, metrology, original, samples, *, old=False):
    gateway = make_gateway(cls, metrology, old=old, window=original, records=samples)
    w = gateway.observe_window()
    if w.metrology["fresh_frames"] != len(samples):
        raise ValueError(f"Replay window {original.window_index}: expected {len(samples)} archived frames, "
                         f"consumed {w.metrology['fresh_frames']}")
    return replace(w, epoch=original.epoch, window_index=original.window_index)


def geometry(sources, receipt, touched):
    for path, sha in sources.items():
        record_input(Path(path), touched, sha)
    paths = [Path(path) for path in sources]
    wall_path = next(path for path in paths if path.name.endswith("_walls.json"))
    effective = read(wall_path)
    walls = effective if isinstance(effective, list) else effective["effective_walls"]
    calibration = next(path for path in paths if path.name.startswith("calibrated_metrology"))
    metrology = Tier1Metrology.from_calibration_file(calibration, allow_in_chip_bias_observed=True)
    optical = read(next(path for path in paths if path.name == "optical_calibration.json"))
    frame_path = next(path for path in paths if path.name.endswith("_wall_frame.png"))
    meta = read(next(path for path in paths if path.name.endswith("_wall_meta.json")))
    camera = meta.get("camera", meta)
    flow = [None]
    vision = PipelineVisionService()
    vision.configure_detection_scale(0., optical["pixel_to_micron"])
    vision.set_calibration_metadata(optical)
    vision.set_recognition_roi(dict(enabled=True, wall_lines=walls, generation_measurement_enabled=True,
                                    chip_depth_um=50., scale_validated=True, flow_direction="negative"))
    vision.set_run_context(str(frame_path.stem), 1)
    vision.set_tier1_metrology(metrology, flow_reader=lambda: flow[0])
    patches = receipt.get("fixed_view_patches_px")
    if patches:
        vision.set_tier1_fixed_view(FixedDropletView(grayscale(frame_path), walls, patches))
    return vision, flow, walls, metrology, camera["exposure_us"]


def audit_panel(path, gray, walls, measurement, guard, old, new):
    strip, _, _ = bounded_channel_view(gray, walls)
    if strip.shape != (measurement["rectified_height_px"], measurement["rectified_width_px"]):
        raise ValueError("Audit strip does not match recorded measurement coordinates")
    _, keep = isolate_upstream_ribbon(guard, measurement, .5)
    if not keep:
        raise ValueError("Audit example must contain isolated droplets")
    scale = min(3., 1000. / strip.shape[1])
    zoom = cv2.resize(strip, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    height, width = zoom.shape
    panel = np.full((2 * (height + 58) + 51, max(width + 24, 920), 3), 24, np.uint8)

    def label(message, x, y, color=(225, 225, 225), size=.58):
        cv2.putText(panel, message, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    label(path.name + "  |  Inlet at right, flow to left", 12, 24)
    for offset, sizes, title in [(46, old, "Before"), (height + 104, new, "After")]:
        label(f"{title}  |  {len(sizes)} accepted droplets  |  " +
              (f"frame median {median(sizes):.2f} um" if sizes else "no diameter submitted"), 12, offset)
        top = offset + 12
        panel[top:top+height, 12:12+width] = cv2.cvtColor(zoom, cv2.COLOR_GRAY2BGR)
        for start, stop in guard["upstream_ribbons"]:
            cv2.rectangle(panel, (12 + round(scale*start), top),
                          (12 + min(width-1, round(scale*stop)), top + height - 1), (220, 70, 230), 2)
            boundary = start - .5 * measurement["rectified_height_px"]
            x = 12 + round(scale * boundary)
            for y in range(top, top + height, 8):
                cv2.line(panel, (x, y), (x, min(y + 4, top + height - 1)), (0, 210, 255), 1)
        for index, (left, right) in enumerate(measurement["plug_intervals_view_px"]):
            color = (100, 235, 100) if title == "After" and index in keep else (70, 125, 255)
            cv2.rectangle(panel, (12 + round(scale*left), top+4),
                          (12 + round(scale*right), top + height - 5), color, 2)
    legend = panel.shape[0] - 17
    label("Inlet ribbon", 12, legend, (220, 70, 230))
    label("Half-width exclusion", 174, legend, (0, 210, 255))
    label("Rejected candidate", 438, legend, (70, 125, 255))
    label("Isolated complete droplet", 667, legend, (100, 235, 100))
    return panel


def window_context(path, run):
    rows = raw_rows(path, run)
    archive = path / f"{run}.raw_frames"
    observed = {row["file"] for row in rows}
    present = {file.name for file in archive.glob("*.png")}
    if observed != present or len(observed) != len(rows):
        raise ValueError(f"Raw file inventory mismatch: {archive}")
    return rows, archive / "raw_frames.ndjson"


def process_frame(vision, gray, item, exposure, clock_offset):
    """Rebase the capture clock during inference and restore archived source times."""
    stamp = item["capture_monotonic"]
    snapshot = vision.process_recorded_frame(
        gray, frame_id=item["frame_id"], hardware_frame_id=item["frame_id"],
        capture_monotonic=stamp + clock_offset, exposure_us=exposure,
    )
    measurement = snapshot.generation_measurement
    # The Tier 1 sizes are produced solely from this image. The legacy tracking
    # sample start would be inferred across gaps in the archive, so use this
    # image's recorded capture as the start of its frame-local measurement.
    return replace(snapshot, capture_monotonic=stamp,
                   measurement_sample_start=stamp,
                   processing_completed_monotonic=0.,
                   generation_measurement=dict(measurement, frame=dict(measurement["frame"], capture_monotonic=stamp)))


def analyze_run(run, prior, touched, output):
    path = SOURCE / f"{run}.json"
    record_input(path, touched)
    receipt = read(path)
    rows = receipt_rows(receipt)
    windows = [get_window(row) for _, row in rows]
    starts = [w.source_start_s for w in windows]
    vision, context_flow, walls, metrology, exposure = geometry(receipt["sources"], receipt, touched)
    old = make_gateway(prior, metrology, old=True)
    new = make_gateway(LiveOrchestratorGateway, metrology)
    stored, tape = window_context(SOURCE, run)
    record_input(tape, touched)
    offset = monotonic() - stored[-1]["capture_monotonic"] - 1.
    snapshots = defaultdict(list)
    frames = []
    audit = None
    for i, item in enumerate(stored):
        path = SOURCE / item["path"]
        record_input(path, touched, item["sha256"])
        gray = grayscale(path)
        stamp = item["capture_monotonic"]
        index = bisect_right(starts, stamp) - 1
        window = windows[max(0, index)]
        in_window = index >= 0 and stamp < window.source_end_s
        context_flow[0] = window.flow_readback
        if context_flow[0] is None:
            raise ValueError("Archived window lacks pump readback")
        rec = process_frame(vision, gray, item, exposure, offset)
        if in_window:
            snapshots[index].append(rec)
        old_wall, prior_guard, base_diameters, _ = old._tier1_frame(rec, context_flow[0])
        _, new_guard, fixed_diameters, _ = new._tier1_frame(rec, context_flow[0])
        rescued = not base_diameters and bool(fixed_diameters) and new_guard.get("coexisting_subthreshold_ribbon") is True
        clean = bool(base_diameters) and not prior_guard.get("upstream_ribbons")
        frames.append(dict(**item, stage=rows[index][0] if in_window else None,
                           window_index=window.window_index if in_window else None,
                           flow=context_flow[0].as_tuple(), flow_source="window" if in_window else "nearest_preceding_window",
                           old_diameters_um=base_diameters, new_diameters_um=fixed_diameters, rescued=rescued, clean=clean,
                           wall_status=old_wall, old_regime=prior_guard.get("regime_label"),
                           new_regime=new_guard.get("regime_label"), reach=new_guard.get("upstream_ribbon_reach"),
                           isolated_candidates=new_guard.get("isolated_downstream_plug_count"),
                           excluded_upstream_candidates=new_guard.get("excluded_upstream_plug_count")))
        if rescued and (audit is None or path.name == "raw_00083_f017498.png"):
            audit = (path, gray, rec.generation_measurement, base_diameters, fixed_diameters)
        if (i + 1) % 100 == 0:
            print(f"{run}: {i+1}/{len(stored)}", flush=True)

    old_entries, new_entries = [], []
    for i, ((stage, original), window) in enumerate(zip(rows, windows, strict=True)):
        meta = window.metrology
        safe_context = (meta.get("coherent_readback") is True and meta.get("wall_status") == "centered"
                        and meta.get("optical_fault") is False and meta.get("static_artifact") is False
                        and meta.get("gate_evidence_missing") is False and window.filament_frame_fraction == 0
                        and historical_gate(original) in {"accepted", "measurement_hold"})
        for cls, entries, use_old, ratio in ((prior, old_entries, True, .9),
                                             (LiveOrchestratorGateway, new_entries, False, .75)):
            replay = replay_one_window(cls, metrology, window, snapshots[i], old=use_old)
            entries.append((stage, replay, safe_context and replay.is_valid(ratio)))
    metrics = dict(run=run, frames=len(frames), old_valid_frames=sum(bool(f["old_diameters_um"]) for f in frames),
                   new_valid_frames=sum(bool(f["new_diameters_um"]) for f in frames),
                   rescued=sum(f["rescued"] for f in frames), in_window=sum(f["stage"] is not None for f in frames),
                   raw_windows={"old": interval_summary(old_entries, .9), "new": interval_summary(new_entries, .75),
                                "maximum_archived_fresh_frames": max(map(len, snapshots.values()), default=0)},
                   full_log_windows=full_log_coverage(rows),
                   size_comparisons=matched_sizes(frames), evidence_file=f"{run}_frames.json")
    write(output / metrics["evidence_file"], frames)
    if audit:
        path, gray, measurement, before, after = audit
        image = audit_panel(path, gray, walls, measurement, measurement["special_case_gate"], before, after)
        png(output / f"{run}_audit.png", image)
        metrics.update(audit_frame=path.name, audit_candidates_removed=next(
            row["excluded_upstream_candidates"] for row in frames if row["file"] == path.name))
    print(f"{run}: {metrics['old_valid_frames']} -> {metrics['new_valid_frames']} / {len(frames)}", flush=True)
    return metrics


def matched_sizes(frames):
    groups = defaultdict(lambda: {"rescued": [], "clean": []})
    for frame in frames:
        stage = frame["stage"]
        if stage is None or not (frame["clean"] or frame["rescued"]):
            continue
        category = "rescued" if frame["rescued"] else "clean"
        groups[stage, tuple(frame["flow"])][category].append(median(frame["new_diameters_um"]))
    result = []
    for (stage, flow), samples in sorted(groups.items()):
        delta = median(samples["rescued"]) - median(samples["clean"]) if all(samples.values()) else None
        result.append(dict(stage=stage, flow=flow, delta_um=delta,
                           **{f"{key}_count": len(values) for key, values in samples.items()},
                           **{f"{key}_median_um": median(values) if values else None for key, values in samples.items()}))
    return result


def blackout(prior, touched):
    run = "chip1_proposed_main_validation"
    trace_path = FAULT_SOURCE / f"{run}.json"
    preflight = FAULT_SOURCE / "chip1_try4_preflight.json"
    for path in (trace_path, preflight):
        record_input(path, touched)
    receipt = read(trace_path)
    raw, tape = window_context(FAULT_SOURCE, run)
    record_input(tape, touched)
    evidence, black, _ = fault_evidence(FAULT_SOURCE, receipt["trace"], raw)
    offset = monotonic() - black[-1]["capture_monotonic"] - 1.
    vision, context_flow, _, metrology, exposure = geometry(read(preflight)["sources"], receipt, touched)
    windows = [get_window(row) for row in receipt["trace"]]
    starts = [w.source_start_s for w in windows]
    snapshots = defaultdict(list)
    for row in black:
        path = FAULT_SOURCE / row["path"]
        record_input(path, touched, row["sha256"])
        stamp = row["capture_monotonic"]
        index = bisect_right(starts, stamp) - 1
        window = windows[index]
        context_flow[0] = window.flow_readback
        rec = process_frame(vision, grayscale(path), row, exposure, offset)
        if stamp < window.source_end_s:
            snapshots[index].append(rec)
        guard = rec.generation_measurement["special_case_gate"]
        if guard["optical_fault"] is not True:
            raise ValueError(f"Archived blackout image did not trigger optical fault: {path}")
    comparisons = []
    for index, records in snapshots.items():
        row = dict(window=windows[index].window_index, black_frames=len(records))
        for key, cls, use_old, ratio in (("old", prior, True, .9), ("new", LiveOrchestratorGateway, False, .75)):
            w = replay_one_window(cls, metrology, windows[index], records, old=use_old)
            gate = FaultTolerantSupervisoryGate(min_coverage=ratio)
            verdict = gate.evaluate(w, restarting=False, exploring=False, safe_anchor=None)
            if w.valid_frames or w.center_um is not None or verdict.state != "occlusion_hold":
                raise ValueError("Blackout safety regression")
            row[key] = dict(gate=verdict.state, valid=w.valid_frames, size_um=w.center_um)
        comparisons.append(row)
    return dict(evidence=evidence, compared_windows=comparisons)


def report(output, result):
    def ratio(a, b):
        return f"{a}/{b} ({a/b:.1%})" if b else "—"

    def windows(item):
        return ratio(item["accepted"], item["total"])

    lines = [
        "# Tier 1 测量连续性离线复核（2026-12-11）", "",
        "以锁版视觉及各轮原始标定回放全部归档图像。旧网关直接执行基线提交 2a62a88 的源码，新网关执行工作树源码。",
        "控制窗口沿用原日志的起止时间。Chip 5 每约 2 s 存图，Chip 4 每约 0.5 s 存图。",
        "Tier 1 尺寸逐帧计算。原图回放以各帧采集时间标记该帧尺寸，归档间隔内的跟踪时序无法重建。",
        "原图窗覆盖率用实际存图作为分母。全频日志投影只复算 F3，使用原尺寸与原故障记录，因此无法估计 F1 对实时完整帧流的合计效果。",
        "Chip 5 每窗最多归档 2 帧，前后均无法通过新鲜帧数量门槛。Chip 4 原图每窗最多 6 帧，新口径会拒收只有 5 个归档帧的窗口。",
        "帧级汇总含窗外原图，窗外沿用最近已记录回读（首窗前沿用首窗回读），尺寸一致性仅比较窗内同台阶、同流量。",
        "连续五窗按原窗口顺序、同台阶、同流量和生产稳态检查判定。", "",
        "| 运行 | 帧有效率旧 → 新 | 原图窗接收旧 → 新 | 原图连续五窗稳态组合旧 → 新 | 全频窗旧 → F3 | 全频连续五窗稳态组合旧 → F3 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for run in result["runs"]:
        raw, logged = run["raw_windows"], run["full_log_windows"]
        lines.append(f"| {run['run']} | {ratio(run['old_valid_frames'], run['frames'])} → "
                     f"{ratio(run['new_valid_frames'], run['frames'])} | {windows(raw['old'])} → {windows(raw['new'])} | "
                     f"{raw['old']['steady_five_count']} → {raw['new']['steady_five_count']} | "
                     f"{windows(logged['old'])} → {windows(logged['f3_projection'])} | "
                     f"{logged['old']['steady_five_count']} → {logged['f3_projection']['steady_five_count']} |")
    lines += ["", "| 运行 | 台阶 | 油/水 µL/min | 挽回帧 n | 洁净帧 n | 两组帧中位数差 µm |",
              "| --- | --- | --- | --- | --- | --- |"]
    for run in result["runs"]:
        for row in run["size_comparisons"]:
            if row["rescued_count"]:
                delta = row["delta_um"]
                diff = "缺同阶段洁净帧" if delta is None else f"{delta:+.3f}"
                lines.append(f"| {run['run']} | {row['stage']} | {row['flow'][0]:g}/{row['flow'][1]:g} | "
                             f"{row['rescued_count']} | {row['clean_count']} | {diff} |")
    fault = result["safety"]["blackout"]
    jet = result["safety"]["jet"]
    lines += ["", "尺寸为片内条件等效球径。比较先取逐帧尺寸中位数，再取各组中位数。",
              "", "## 安全回放", "",
              f"- 12-08 70/20 射流执行 {', '.join(jet['states'])}。模拟泵在 50/20 验证回锚，"
              "录像仍是 70/20；持续射流触发停机，全部窗口尺寸为空。",
              f"- 12-10 遮挡实拍 {fault['evidence']['black_frame_count']} 张纯黑原图，"
              f"与窗口对齐后 {len(fault['compared_windows'])} 窗在修复前后均为 occlusion_hold，原运行遮挡事务数为零。",
              "", "## 复现", "", "```powershell",
              "$env:QT_QPA_PLATFORM = 'offscreen'",
              r"& E:\MCS_QT\.venv\Scripts\python.exe E:\MCS_QT\tools\validate_tier1_continuity_fix_20261211.py `",
              r"  --output 'E:\MCS_QT_Data\analysis\tier1_continuity_fix_validation_20261211_repeat'",
              "```", "", "脚本使用归档与模拟泵，无设备连接。", ""]
    with (output / "report.md").open("x", encoding="utf-8") as file:
        file.write("\n".join(lines))


def validate(output):
    before = digest(DEFAULT_REGISTRY)
    if before != REGISTRY_SHA:
        raise ValueError("Recognition registry differs from locked SHA-256")
    offline_models(output)
    touched = {}
    bundle = Path(read(DEFAULT_REGISTRY)["bundle"])
    record_input(bundle, touched, read(DEFAULT_REGISTRY)["sha256"])
    _, components = bundle_sources(bundle)
    for path, sha in components.items():
        record_input(Path(path), touched, sha)
    prior = old_gateway()
    runs = [analyze_run(run, prior, touched, output) for run in RUNS]
    choices = [run for run in runs if run.get("audit_frame")]
    if not choices:
        raise ValueError("No rescued real raw frame for visual audit")
    choice = max(choices, key=lambda run: (run["audit_frame"] == "raw_00083_f017498.png",
                                           run["audit_candidates_removed"]))
    (output / f"{choice['run']}_audit.png").replace(output / "continuity_before_after_audit.png")
    run_drill(output, min_upstream_ribbon_reach=.5, cases=("jet",))
    jet = read(output / "real_adapter_live_bridge_drill" / "jet.json")
    for frame in jet["frames"]:
        record_input(Path(frame["path"]), touched, frame["sha256"])
    record_input(Path(jet["calibration"]), touched)
    states = [row["gate"]["state"] for row in jet["windows"]]
    if (not jet["stop"]["verified"] or states != ["filament_confirmation_hold", "filament_safe_anchor_probe",
                                                "filament_confirmation_hold", "safe_stop_required"]
            or any(row["window"]["valid_frames"] or row["window"]["median_um"] is not None
                   for row in jet["windows"])):
        raise ValueError("Recorded jet safety regression")
    for run in choices:
        if run is not choice:
            (output / f"{run['run']}_audit.png").unlink()
    safety = dict(jet=dict(states=states, mock_anchor_readback=jet["windows"][1]["transaction"]["readback"],
                           mock_stop_verified=True, sizes_submitted=0), blackout=blackout(prior, touched))
    registry = dict(before=before, after=digest(DEFAULT_REGISTRY))
    if registry["after"] != before:
        raise ValueError("Recognition registry changed during replay")
    result = dict(baseline_commit=BASELINE, hardware_operations=0, runs=runs, safety=safety,
                  default_json_sha256=registry, audit_frame=dict(run=choice["run"], file=choice["audit_frame"]))
    write(output / "metrics.json", result)
    report(output, result)
    write(output / "input_inventory.json", touched)


def seal(output):
    required_outputs = ("metrics.json", "report.md", "continuity_before_after_audit.png", "pytest_targeted.log", "pytest_full.log")
    for name in required_outputs:
        if not (output / name).is_file():
            raise FileNotFoundError(output / name)
    metrics = read(output / "metrics.json")
    registry = dict(before=metrics["default_json_sha256"]["before"], after=digest(DEFAULT_REGISTRY))
    if registry != {"before": REGISTRY_SHA, "after": REGISTRY_SHA}:
        raise ValueError("Recognition registry differs from locked SHA-256")
    source_files = (
        GATEWAY_CODE, "backend/campaign/tier1_control.py", "backend/campaign/tier1_runtime.py",
        "backend/orchestrator/vision_adapter.py", "backend/vision/rectified_measurement.py",
        "backend/vision/special_case_gate.py", "tools/capture_tier1_live_walls.py", "tools/run_control_tier1_experiment.py",
        "tools/validate_tier1_continuity_fix_20261211.py", "tests/test_tier1_continuity_fix_20261211.py",
        "tests/test_control_tier1_architecture_20261206.py",
        "backend/campaign/README.md", "docs/INDEX.md", "docs/codex_task_measurement_continuity_fix_20261211.md",
    )
    touched = read(output / "input_inventory.json")
    for path, sha in touched.items():
        record_input(Path(path), touched, sha)
    files = {p.relative_to(output).as_posix(): digest(p) for p in sorted(output.rglob("*"))
             if p.is_file() and not any(part.startswith(("yolo_", "mpl_")) for part in p.relative_to(output).parts)}
    write(output / "manifest.json", dict(baseline_commit=BASELINE, hardware_operations=0,
                                         default_json_sha256=registry, inputs=touched, outputs=files,
                                         code={f: digest(ROOT / f) for f in source_files}))
    print(f"manifest.json SHA-256 {digest(output / 'manifest.json')}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seal", action="store_true", help="Seal existing replay outputs after the test runs")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != ANALYSIS.resolve() or (output / "manifest.json").exists():
        parser.error("Use an unsealed dedicated subdirectory of the analysis root")
    if args.seal:
        seal(output)
    else:
        output.mkdir(exist_ok=output == OUTPUT.resolve())
        if any((output / filename).exists() for filename in ("metrics.json", *(f"{run}_frames.json" for run in RUNS))):
            parser.error("Choose a new directory to reproduce the replay")
        validate(output)


if __name__ == "__main__":
    main()
