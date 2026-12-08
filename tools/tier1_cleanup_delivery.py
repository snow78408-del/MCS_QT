"""Write and seal the T1–T6 offline evidence package."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from tools.analyze_chip2_pancake_metrology import DEFAULT_HASH, OUTPUT as CHIP2
from tools.offline_sprint_io import ANALYSIS, DEFAULT_REGISTRY, GENERATION, OBSERVATION, ROOT, digest, hashes, read, seal, write

OUTPUT = ANALYSIS / "tier1_cleanup_and_live_bridge_20261208"


def number(value):
    return "—" if value is None else f"{value:.2f}"


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |",
            *["| " + " | ".join(map(str, row)) + " |" for row in rows]]


def _log(path):
    return path.read_text(encoding="utf-8-sig",errors="replace").strip()


def _simulation_comparison(versions):
    rows = []
    for title, summary in versions:
        arm = summary["A"]["proposed"]
        theory = summary["theory"]
        occlusion = summary["C"]["occlusion_gated"]
        rows.append([title, number(arm["steady_mae_um"]["mean"]),
                     f'{int(arm["hold"])}/{arm["simulated"]} ({100 * arm["hold"] / arm["simulated"]:.1f}%)',
                     number(arm["restarts"]["mean"]), number(arm["oil_used_ul"]["mean"]),
                     f'{"恢复" if occlusion["recovered"] else "未恢复"} / {occlusion["fault_commands"]}',
                     f'{theory["tracking_pass"]}/{theory["tracking_applicable"]}/{theory["accepted_updates"]}'])
    return table(("仿真版本", "稳态 MAE µm", "持续达标", "平均重启", "平均耗油 µL", "遮挡恢复 / 调泵",
                  "ISS 通过 / 适用 / 更新"), rows)


def refresh_simulation_report(output=OUTPUT):
    """Supersede the report while retaining the bytes sealed by the prior manifest."""
    from tools.benchmark_control_tier1_sim import OUTPUT as fixed_output

    benchmark = output / fixed_output.name
    legacy_manifest = output / "manifest.json"
    new_manifest = output / "manifest_v3_fixed.json"
    report = output / "report.md"
    previous_report = output / "report_v3_original.md"
    if new_manifest.exists() or previous_report.exists():
        raise FileExistsError("The v3_fixed report refresh is already staged or sealed")
    legacy = read(legacy_manifest)
    for name, sha in legacy["outputs"].items():
        if digest(output / name) != sha:
            raise ValueError(f"Original sealed output differs: {name}")
    final = digest(DEFAULT_REGISTRY)
    if final != DEFAULT_HASH or legacy["inputs"][str(DEFAULT_REGISTRY)] != final:
        raise ValueError("Frozen registry hash mismatch")

    benchmark_manifest = benchmark / "manifest.json"
    fixed = read(benchmark_manifest)
    for name, sha in fixed["outputs"].items():
        if digest(benchmark / name) != sha:
            raise ValueError(f"Fixed benchmark output differs: {name}")
    v2 = ANALYSIS / "control_tier1_sim_benchmark_v2_20261206"
    v2_summary = v2 / "summary.json"
    v2_manifest = v2 / "manifest.json"
    if digest(v2_summary) != read(v2_manifest)["outputs"]["summary.json"]:
        raise ValueError("Frozen v2 summary hash mismatch")
    variants = [("v2 冻结", read(v2_summary)), ("v3_fixed G1 M2", read(benchmark / "summary.json")),
                ("v3_fixed G1 M1", read(benchmark / "g1_m1_summary.json"))]
    receipts = [output / f"pytest_{scope}_v3_fixed.log" for scope in ("targeted", "full")]
    summaries = [_log(path).splitlines()[-1] for path in receipts]
    if any(" passed" not in row or " failed" in row for row in summaries):
        raise ValueError("A v3_fixed regression run did not pass")

    original = report.read_bytes()
    before, remainder = original.decode("utf-8").split("## T6 v3 仿真与入口静态核验", 1)
    preflight, after = remainder.split("静态预检读取", 1)[1].split("## 测试与封印", 1)
    inventory = after.split("## Git 工作区文件", 1)[1]
    in_domain = [summary["A_in_domain"]["proposed"] for _, summary in variants]
    in_domain_mae = " / ".join(number(arm["steady_mae_um"]["mean"]) for arm in in_domain)
    in_domain_counts = " / ".join(str(arm["simulated"]) for arm in in_domain)
    updated = [before.rstrip(), "", "## T6 v3_fixed 仿真与入口静态核验", "",
               "仿真传感器采用各标定模型的 κ，配对场景、流量网格、目标、随机种子与故障注入保持原设定。"
               "场景 A 使用共同的 58 µm 目标，持续达标率以有仿真结果的 39 案为分母。"
               "ISS 列为全场景符合界窗、适用窗和接受更新窗。", "", *_simulation_comparison(variants), "",
               f"按各版本自身的目标支持范围统计，域内案数依表序为 {in_domain_counts}，"
               f"域内稳态 MAE 为 {in_domain_mae} µm。表中 39 案结果保留了目标域外案。", "",
               "v3_fixed 沿用待审标定档。仿真流量网格可超出标定的线上适用域，实机仍按标定档规定的范围校验。", "",
               "静态预检读取" + preflight.strip(), "", "## 测试与封印", "",
               "- 专项 " + summaries[0], "- 全库 " + summaries[1],
               f"- default.json 执行前后 SHA-256 均为 {final}。", "",
               "原报告以 [report_v3_original.md](report_v3_original.md) 保留原始字节，由原清单中的 report.md 记录核对。"
               "本报告及修复版仿真由 [manifest_v3_fixed.json](manifest_v3_fixed.json) 封印。", "",
               "## Git 工作区文件" + inventory.rstrip(), ""]
    with TemporaryDirectory(prefix=".refresh-v3-fixed-", dir=output) as temp:
        stage = Path(temp)
        (stage / report.name).write_text("\n".join(updated), encoding="utf-8", newline="\n")
        (stage / previous_report.name).write_bytes(original)
        updated_outputs = {report.name: digest(stage / report.name), previous_report.name: digest(stage / previous_report.name),
                           **{p.name: digest(p) for p in receipts},
                           **{f"{benchmark.name}/{name}": sha for name, sha in fixed["outputs"].items()},
                           f"{benchmark.name}/manifest.json": digest(benchmark_manifest)}
        code = [ROOT / "tools" / name for name in ("benchmark_control_tier1_sim.py", "control_tier1_sim_plant.py",
                                                    "tier1_cleanup_delivery.py")]
        code.append(ROOT / "tests" / "test_control_tier1_architecture_20261206.py")
        write(stage / new_manifest.name, dict(hardware_operations=0, default_json_sha256_before=DEFAULT_HASH,
                                              default_json_sha256_after=final,
                                              inputs=hashes([legacy_manifest, DEFAULT_REGISTRY, v2_summary, v2_manifest]),
                                              preserved_legacy_outputs={report.name: previous_report.name},
                                              code=hashes(code), outputs=updated_outputs))
        (stage / previous_report.name).rename(previous_report)
        try:
            (stage / report.name).replace(report)
            (stage / new_manifest.name).rename(new_manifest)
        except OSError:
            previous_report.replace(report)
            raise
    print(digest(new_manifest), flush=True)


def deliver(output=OUTPUT):
    if (output/"manifest.json").exists():
        raise FileExistsError(output/"manifest.json")
    final = digest(DEFAULT_REGISTRY)
    if final != DEFAULT_HASH:
        raise ValueError("Frozen registry hash mismatch")
    changes = subprocess.check_output(["git","status","--short"],cwd=ROOT,text=True,encoding="utf-8")
    modified = [ROOT/line[3:] for line in changes.splitlines() if line and (ROOT/line[3:]).is_file()]
    previous_log = _log(output/"pytest_targeted_final.log")
    all_tests = _log(output/"pytest_final.log")
    for log in (previous_log,all_tests):
        if " passed" not in log.splitlines()[-1] or " failed" in log.splitlines()[-1]:
            raise ValueError("The last targeted and repository-wide test receipts must pass")
    blind = read(output/"blind_1204_unbiased"/"remeasurement.json")
    replay = output/"real_adapter_live_bridge_drill"
    drills = {key: read(replay/f"{key}.json") for key in ("normal","occlusion","jet")}
    walls = read(output/"chip2_wall_recheck.json")
    raw = read(output/"raw_mode_latency.json")
    gray = read(output/"classification_interval_audit.json")
    air = read(output/"air_bubble_auto_endcaps"/"summary.json")
    preflight = read(output/"static_preflight.json")
    sims = output/"control_tier1_sim_benchmark_v3"
    v2 = ANALYSIS/"control_tier1_sim_benchmark_v2_20261206"
    versions = [read(file) for file in (v2/"summary.json",sims/"summary.json",sims/"g1_m1_summary.json")]
    old,gen = blind["old"],blind["case"]
    text = ["# Tier 1 桥接与离线计量复核", "",
            "标定档处于待审状态。硬件操作为 0，Git 未推送。", "",
            "## T1 真实视觉适配器与网关", "",
            "录制帧通过生产视觉快照进入 LiveOrchestratorGateway。设备替身提供已核验泵状态、事务与模拟时钟。"
            "曝光来自采集记录。曝光缺失或超容差时网关丢弃尺寸。长度统一映射回源像素。", ""]
    rows = []
    for name,run in drills.items():
        for entry in run["windows"]:
            window=entry["window"]
            rows.append([name,window["window_index"],window["regime_label"],entry["gate"]["state"],
                         f'{window["valid_frames"]}/{window["expected_frames"]}',number(window["median_um"]),
                         window["metrology"]["gate_evidence_missing"]])
    text += table(("录制路径","窗","形态","监督状态","提交帧","等效球径 µm","证据缺失"),rows)
    text += ["","遮挡注入 20 s，期间无泵事务。恢复光学后先重建壁线证据，下一窗恢复尺寸。"
             "射流回锚回读已核验，模拟回锚后继续送入真实 70 档射流帧，持续故障触发停机。三条路径均核验停机。","",
             "## T2 微米尺与曝光", "",
             "标准微米尺 1.624667 ± 0.002859 µm/px 优先于显式配置和通道宽回推。"
             "实测内壁宽用于自检，默认偏差 ≤3 µm 为通过。Tier 1 配置为 80 µs、100 FPS、增益 0、720×540。","",
             "## T3 12-04 自动内壁盲测", "",
             f'奇偶分离内壁证据为 {blind["wall"]["status"]}，核验轴向范围 {blind["wall"]["checked_support_px"]} px。'
             f'生成内宽由历史 {old["width_px"]:.2f} px / {old["width_um"]:.2f} µm 到自动 '
             f'{blind["wall"]["span_px"]:.2f} px / {gen["width_um"]:.2f} µm。'
             f'主分析评分覆盖 [100,180) s 全 {blind["frames_scored"]} 帧。'
             f'静态伪影由两组时间中位差共同检出，掩膜区间 {blind["static_artifact_ranges_x"]} px。', "",
             *table(("量测","有结果帧","中位数 µm","IQR µm","95% 帧 bootstrap µm"),
                    [[name,row["nonempty_frames"],number(row["median"]),"–".join(map(number,row["iqr"])),
                      "–".join(map(number,row["frame_bootstrap_95"]))]
                     for name,row in gen["opt"].items()]), ""]
    rows=[]
    for geometry,models in blind["comparisons"].items():
        for model,item in models.items():
            before,after=(item[k] for k in ("before","after"))
            rows.append([geometry,model,number(after["reference_um"]),
                         *[f'{number(before[key])} → {number(after[key])}' for key in (
                             "axial_apparent_um","predicted_um","signed_um","relative_percent","volume_relative_percent")],
                         number(item["after_measured_width"]["signed_um"])])
    text += table(("几何","标定模型","观察真值 µm","表观长 µm","去拖影球径 µm","带符号误差 µm","相对误差 %","体积误差 %",
                   "实测宽度敏感性 µm"),rows)
    text += ["","主对照冻结片 2 模型及名义 50 µm 方形截面。自动内壁重算增大了 12-04 独立盲测偏差。"
             "实测宽度列仅改变生成区宽度，观察区真值与高度口径保持一致。"
             "12-04 的 80 µs 来自封存盲测协议；该历史采集摘要不含按帧曝光回读。","",
             "## T4 表观尺寸与控制球径", "",
             "快照分别标明表观长度、表观静态等效径和去拖影等效球径。"
             "有当前已确认的泵回读、匹配曝光和合格帧门控时才给出去拖影尺寸。快照与网关复用同一转换。","",
             "## T5 近似标注和在线计算", "",
             f'灰区形态参考 {gray["total"]} 个区间，原图梯度端点可解析 {gray["resolved"]} 个，'
             f'绝对偏移中位数 {number(gray["median_absolute_offset_px"])} px。近似标注默认不进入端点回归。', "",
             f'空气泡自动端帽评估的正例来自单片。rim_gradient_ratio 候选级 AUC '
             f'{air["scores"]["rim_gradient_ratio"]["auc"]:.3f}，'
             f'未解析的自动条目 {len(air["unresolved_automatic_cases"])} 个。', "",
             *table(("片 2 工况","壁线状态","跨度旧 / 新 px","默认表观长度旧 / 新 µm"),
                    [[key,item["wall"]["status"],f'{item["previous_span_px"]:.3f} / {item["wall"]["span_px"]:.3f}',
                      f'{number(item["previous_apparent_um"])} / {number(item["apparent"]["median"])}']
                     for key,item in walls.items()]), "",
             f'raw 模式对同一组 {len(raw["frames"])} 张录制帧复测，接受区间和置信度逐值一致。'
             f'推理 P50 为 {raw["summary"]["before"]["P50_ms"]:.2f} → {raw["summary"]["after"]["P50_ms"]:.2f} ms，'
             f'P95 为 {raw["summary"]["before"]["P95_ms"]:.2f} → {raw["summary"]["after"]["P95_ms"]:.2f} ms。', "",
             "## T6 v3 仿真与入口静态核验", "",
             "下表为同一场景 A 的 proposed 臂与同种子对照。ISS 同时报告符合界、适用窗和全部接受更新。", ""]
    compare = []
    for title,item in zip(("v2 冻结","v3 G1 M2","v3 G1 M1"),versions,strict=True):
        arm=item["A"]["proposed"]
        checks=item["theory"]
        occlusion=item["C"]["occlusion_gated"]
        compare.append([title,number(arm["steady_mae_um"]["mean"]),f'{int(arm["hold"])}/{arm["simulated"]}',
                        number(arm["restarts"]["mean"]),number(arm["oil_used_ul"]["mean"]),
                        f'{occlusion["recovered"]} / {occlusion["fault_commands"]}',
                        f'{checks["tracking_pass"]}/{checks["tracking_applicable"]}/{checks["accepted_updates"]}'])
    text += table(("仿真版本","稳态 MAE µm","持续达标","平均重启","平均耗油 µL","遮挡恢复 / 调泵","ISS 通过 / 适用 / 更新"),compare)
    text += ["","v3 保留独立模拟传感器的 κ=1.10 及配对压力流量网格。标定参数变化后，"
             "同一目标下的估计偏差和 ISS 适用性变差。线上流量适用域之外的仿真工况用于压力对照。"
             "历史先验按芯片留出，由有效归档 L/W 构建。","",
             "静态预检读取录制元数据、光学标尺和壁线原图。"
             f'核验结果为 {preflight["checks"]}，实机放行状态 {preflight["ready_for_hardware"]}。', "",
             "## 测试与封印", "", "- 专项 " + previous_log.splitlines()[-1],
             "- 全库 " + all_tests.splitlines()[-1], "", f"- default.json 执行前后 SHA-256 均为 {final}。", ""]
    safety_path = output / "simulation_safety_checks.json"
    if safety_path.is_file():
        checks = read(safety_path)
        text += ["## 仿真流量与停机余量", "", *table(
            ("模型", "案数", "事务数", "请求 / 编码 / 回读最小流量差 µL/min", "最小停机油量 µL", "全部停机核验"),
            [[name, item["cases"], item["transactions"], " / ".join(
                number(item["minimum_gap_ul_min"][key]) for key in ("requested", "encoded", "readback")),
              number(item["minimum_oil_remaining_ul"]), item["all_stop_verified"]]
             for name, item in checks.items()]), ""]
    text += ["## Git 工作区文件", "", *(f"- {path.relative_to(ROOT).as_posix()}" for path in modified), ""]
    with (output/"report.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(text))
    with (output/"pytest.log").open("x",encoding="utf-8") as stream:
        stream.write("专项回归\n"+previous_log+"\n\n全库回归\n"+all_tests+"\n")
    write(output/"registry_guard.json",dict(path=str(DEFAULT_REGISTRY),sha256_before=DEFAULT_HASH,sha256_after=final))
    source_paths = [DEFAULT_REGISTRY,CHIP2/"generation_audit.json",CHIP2/"manifest.json",v2/"summary.json",
                    GENERATION/"frame_manifest.ndjson",OBSERVATION/"frame_manifest.ndjson"]
    inputs = {**hashes(source_paths), **preflight["sources"],
              **{frame["path"]:frame["sha256"] for run in drills.values() for frame in run["frames"]}}
    print(seal(output,code=modified,inputs=inputs),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3-fixed", action="store_true")
    if parser.parse_args().v3_fixed:
        refresh_simulation_report()
    else:
        deliver()
