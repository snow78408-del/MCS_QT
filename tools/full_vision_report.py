"""Audit replay checkpoints, compare frozen labels, and export range challenges."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.rectified_roi import rectify_channel_frame
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from tools.endpoint_precision_review import endpoint_errors
from tools.full_vision_replay import read, sha, write
from tools.precision_vision_lab import aggregate, paired_length_errors
from tools.replay_bo_measurement import match_intervals
from tools.strip_endpoint_review import validate


METHODS = ("rules", "shadow", "conservative", "context", "verified")


def score_review(replay: Path, answers: Path, output: Path) -> None:
    package = replay/"review"; frozen = read(package/"freeze.json")
    for name, digest in frozen["assets"].items():
        if Path(name).name != name or sha(package/name) != digest:
            raise ValueError("Review package changed")
    if sha(replay/"freeze.json") != frozen["replay_freeze_sha256"]:
        raise ValueError("Review replay binding changed")
    answer = read(answers)
    if validate(answer, read(package/"blank_answers.json"))["status"] != "ready_to_score":
        raise ValueError("Human review is incomplete")
    labels = {r["id"]:r for r in answer["images"]}; rows = []; uncertain = []
    for item in read(package/"key_keep_closed.json"):
        source = item["source"]; label = labels[item["id"]]
        if sha(Path(source["image"])) != source["image_sha256"]:
            raise ValueError("Review original changed")
        if label["frame_status"] == "uncertain":
            uncertain.append(item["id"]); continue
        truth = [o["interval"] for o in label["objects"] if o["kind"] == "complete"]
        group = "fixed_time" if any(r.startswith("fixed_time_") for r in source["selection_reasons"]) else "selected_hard_case"
        for method in METHODS:
            predicted = source["predictions"][method]
            rows.append(dict(id=item["id"], q1=source["q1"], group=group, method=method,
                truth=truth, intervals=predicted, status=label["frame_status"],
                **match_intervals(predicted, truth), endpoint_errors_px=endpoint_errors(predicted, truth)))
    if output.exists():
        raise ValueError("Refusing to overwrite score")
    output.mkdir(parents=True)
    shutil.copyfile(answers, output/"original_answers.json")
    write(output/"score.json", dict(methods={m:aggregate([r for r in rows if r["method"] == m]) for m in METHODS},
        strata={g:{m:aggregate([r for r in rows if r["method"] == m and r["group"] == g]) for m in METHODS}
                for g in ("fixed_time", "selected_hard_case")},
        paired=paired_length_errors(rows), uncertain_ids=uncertain, details=rows,
        answer_sha256=sha(answers), package_freeze_sha256=sha(package/"freeze.json"),
        scoring_implementation_sha256=sha(Path(__file__)), models_retrained=False,
        physical_scale_certified=False, control_authorized=False,
        note="Fixed-time and outcome-selected challenges reported separately; same acquisition and no physical accuracy certification."))
    print(f"Scored {len(answer['images'])} reviewed images, {len(uncertain)} uncertain; no fitting", flush=True)


def manual_sample_envelopes(batches, stages) -> list[dict]:
    scales = {s["q1"]:s["nominal_axial_um_per_px"] for s in stages}
    values = {q:[] for q in scales}
    for _, sources, answers in batches:
        labels = {r["id"]:r for r in answers}
        for source in sources:
            answer = labels[source["id"]]; q = int(source["q1"])
            if not answer["review_complete"] or answer["frame_status"] in ("uncertain", "pending"):
                continue
            values[q].extend(equivalent_sphere_diameter_px((o["interval"][1]-o["interval"][0])*scales[q], 50., 50.)
                             for o in answer["objects"] if o["kind"] == "complete")
    return [dict(q1=q, annotated_objects=len(ds),
        conditional_sample_extrema_um=[float(min(ds)), float(max(ds))] if ds else None,
        repeated_boundary_verified=False, physical_scale_certified=False) for q, ds in values.items()]


def annotation_batches(correction: Path, experiments: Path):
    merged = correction/"range_repeated_20261106_v2"
    batches = [("development_old", read(merged/"merged_sources.json"), read(merged/"merged_answers.json"))]
    for label, package, answers in (
        ("verifier_development_answers5", "endpoint_precision_20261107_v1/new_block_review_final",
         "endpoint_precision_20261107_v1/new_block_scored_v1/original_answers.json"),
        ("reused_evaluation_answers6", "offline_completion_20261107_v2/vision_v2/new_review",
         "offline_completion_20261107_v2/vision_v2/new_review_scored_answers6_v1/original_answers.json"),
    ):
        sources = [dict(id=r["id"], **r["source"]) for r in read(experiments/package/"key_keep_closed.json")]
        batches.append((label, sources, read(experiments/answers)["images"]))
    return batches


def score_batches(batches, indexed: dict) -> dict:
    result = {}; all_rows = []
    for name, sources, answers in batches:
        labels = {r["id"]:r for r in answers}; scored = []; provenance = []
        for source in sources:
            answer = labels[source["id"]]
            if not answer["review_complete"] or answer["frame_status"] in ("uncertain", "pending"):
                continue
            original = Path(source["image"])
            if sha(original) != source["image_sha256"]:
                raise ValueError("Manual source hash changed")
            key = (int(source["q1"]), original.name)
            if key not in indexed:
                raise ValueError("Annotated original is absent from full replay")
            replayed = indexed[key]
            truth = [o["interval"] for o in answer["objects"] if o["kind"] == "complete"]
            provenance.append(dict(id=source["id"], q1=int(source["q1"]), frame_index=replayed["frame_index"], image_sha256=source["image_sha256"]))
            for method in METHODS:
                predicted = replayed[method]
                row = dict(id=name+"/"+source["id"], method=method, truth=truth, intervals=predicted,
                    status=answer["frame_status"], **match_intervals(predicted, truth),
                    endpoint_errors_px=endpoint_errors(predicted, truth))
                scored.append(row)
        result[name] = dict(methods={m:aggregate([r for r in scored if r["method"] == m]) for m in METHODS},
                            paired=paired_length_errors(scored), provenance=provenance)
        all_rows.extend(scored)
    result["all_reused_labels"] = dict(methods={m:aggregate([r for r in all_rows if r["method"] == m]) for m in METHODS},
                                       paired=paired_length_errors(all_rows))
    return result


def build_review(output: Path, selections: list[dict], replay: Path, correction: Path) -> list[dict]:
    output.mkdir()
    geometry = {int(s["q1"]):s for s in read(correction/"results_v1/results.json")["stages"]}
    key, public_rows, embedded = [], [], {}
    for ordinal, selected in enumerate(np.random.default_rng(20261109).permutation(selections), 1):
        q = selected["q1"]; row = selected["row"]; stage = geometry[q]
        original = Path(stage["source_run"])/row["image"]
        raw = cv2.imread(str(original), 0)
        strip = rectify_channel_frame(raw, stage["geometry"]["walls"])
        cache = np.load(correction/f"range_repeated_20261106_v1/Q{q}/strips.npy", mmap_mode="r", allow_pickle=False)
        if not np.array_equal(strip, cache[row["frame_index"]]):
            raise ValueError("Challenge raw rectification differs from replay cache")
        name = f"F{ordinal:03d}"; ok, png = cv2.imencode(".png", strip)
        if not ok:
            raise ValueError("PNG encoding failed")
        encoded = base64.b64encode(png.tobytes()).decode("ascii")
        embedded[name] = "data:image/png;base64,"+encoded
        key.append(dict(id=name, source=dict(q1=q, q2=20, t=row["time_s"], image=str(original),
            image_sha256=sha(original), walls=stage["geometry"]["walls"],
            width=strip.shape[1], height=strip.shape[0], predictions={m:row[m] for m in METHODS},
            completeness=row["completeness"], selection_reasons=selected["reasons"])))
        public_rows.append(dict(id=name, width=strip.shape[1], height=strip.shape[0], objects=[],
                                frame_status="pending", review_complete=False, note=""))
    write(output/"key_keep_closed.json", key)
    public = dict(schema="strip-endpoint-review-v1", package_id=sha(output/"key_keep_closed.json"),
        coordinate_system="registered_axial_strip_px", reviewer=None, human_review_complete=False, images=public_rows)
    write(output/"blank_answers.json", public)
    template = Path(__file__).with_name("strip_endpoint_review.html").read_text(encoding="utf-8")
    (output/"review.html").write_text(template.replace("__PUBLIC_JSON__", json.dumps(public)).replace(
        "__IMAGE_JSON__", json.dumps(embedded)), encoding="utf-8")
    write(output/"freeze.json", dict(assets={p.name:sha(p) for p in output.iterdir() if p.is_file()},
        replay_freeze_sha256=sha(replay/"freeze.json"), implementation_sha256=sha(Path(__file__)),
        human_review_pending=True, models_retrained=False, physical_scale_certified=False,
        note="Fixed new time strata and outcome-selected hard cases are separate reasons in the private key. Same acquisition, not independent new conditions. No labels inferred from model consensus."))
    return key


def select_challenges(stages, rows_by_q, batches):
    seen = {}; selected = {}
    for _, sources, _ in batches:
        for source in sources:
            seen.setdefault(int(source["q1"]), []).append(source["t"])

    def add(q, row, reason):
        key = (q, row["frame_index"])
        selected.setdefault(key, dict(q1=q, row=row, reasons=[]))["reasons"].append(reason)

    for stage in stages:
        q = stage["q1"]; rows = rows_by_q[q]; times = np.array([r["time_s"] for r in rows])
        for target in (15., 85., 155., 255.):
            candidates = [int(i) for i in np.argsort(abs(times-target)) if abs(times[i]-target) <= 5
                          and all(abs(times[i]-t) >= 3 for t in seen.get(q, []))]
            if not candidates:
                raise ValueError("No unseen fixed-time challenge stratum")
            add(q, rows[candidates[0]], f"fixed_time_{target:g}s")
        for method in ("conservative", "verified"):
            for bound in ("repeat_low", "repeat_high"):
                evidence = stage["methods"][method][bound]
                if evidence:
                    add(q, rows[evidence["frame_index"]], method+"_"+bound)
        # Fixed ranking by count disagreement; one example is not an estimated error rate.
        row = max(rows, key=lambda r: abs(len(r["conservative"])-len(r["verified"])))
        if len(row["conservative"]) != len(row["verified"]):
            add(q, row, "maximum_count_disagreement")
    return list(selected.values())


def make_figures(output: Path, results: dict, keys: list[dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    stages = results["stages"]
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    for offset, method, color in ((-.12, "conservative", "#3977b8"), (.12, "verified", "#b85427")):
        for i, s in enumerate(stages):
            m = s["methods"][method]; qs = m.get("conditional_quantiles_um")
            if qs:
                ax[0].plot([i+offset]*2, [qs[0], qs[2]], color=color, lw=3)
                ax[0].plot(i+offset, qs[1], "o", color=color)
        ax[1].bar(np.arange(len(stages))+offset, [s["methods"][method]["time_coverage"]*100 for s in stages],
                  width=.23, label=method, color=color)
    ax[0].set(ylabel="Conditional diameter (um)", title="All formal frames; time-weighted candidate P5 / median / P95")
    ax[1].set(ylabel="Candidate time support (%)", ylim=(0, 105), xlabel="Q1 / Q2=20 (uL/min)")
    for a in ax:
        a.set_xticks(range(len(stages)), [s["q1"] for s in stages]); a.grid(axis="y", alpha=.2)
    ax[1].legend(); fig.savefig(output/"all_frame_summary.png", dpi=150); plt.close(fig)
    fig, axs = plt.subplots(7, 1, figsize=(12, 12), constrained_layout=True)
    for a, stage in zip(axs, stages):
        geometry = read(output/f"Q{stage['q1']}/geometry_drift.json")
        for wall in range(2):
            for end in range(2):
                a.plot([g["time_s"] for g in geometry],
                       [g["walls"][wall]["endpoint_shift_px"][end] if g["status"] == "diagnostic_supported" else np.nan for g in geometry],
                       label=f"wall {wall+1} endpoint {end+1}", lw=1)
        for g in geometry:
            if g["status"] != "diagnostic_supported":
                a.axvspan(max(0, g["target_s"]-2.5), min(300, g["target_s"]+2.5), color="gray", alpha=.15)
        a.set(ylabel=f"Q{stage['q1']} px", xlim=(0, 300)); a.grid(alpha=.2)
    axs[0].legend(ncol=4, fontsize=8); axs[-1].set_xlabel("Elapsed seconds; dark optical ridge shift only; gray = unresolved")
    fig.savefig(output/"geometry_drift.png", dpi=150); plt.close(fig)
    # Annotated contact sheet shows both bounds and disagreements for visual triage;
    # the separate endpoint tool remains blank and blinded.
    chosen = [k for k in keys if any("repeat_" in r for r in k["source"]["selection_reasons"])]
    sheet = []
    for k in chosen:
        s = k["source"]; raw = cv2.imread(s["image"], 0)
        strip = rectify_channel_frame(raw, s["walls"])
        # Same soft display convention as the old review tool. Coordinates,
        # measurements, embedded raw PNGs and frozen predictions stay untouched.
        mid = np.median(strip); span = max(12., float(np.percentile(strip, 98)-np.percentile(strip, 2)))
        display = np.clip(128+72*np.tanh((strip.astype(float)-mid)*1.4/span), 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(cv2.resize(display, (1080, strip.shape[0]*3)), cv2.COLOR_GRAY2BGR)
        for a, b in s["predictions"]["verified"]:
            cv2.rectangle(rgb, (round(a*2), 0), (round(b*2), rgb.shape[0]-1), (0, 230, 0), 1)
        header = np.zeros((35, 1080, 3), np.uint8)
        label = f"{k['id']} Q{s['q1']} t={s['t']:.3f}  "+", ".join(s["selection_reasons"])
        cv2.putText(header, label[:145], (6, 23), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 230, 255), 1)
        sheet.extend([header, rgb])
    for i in range(0, len(sheet), 16):
        cv2.imwrite(str(output/f"boundary_contact_{i//16+1}.png"), np.vstack(sheet[i:i+16]))


def run(args):
    results = read(args.replay/"results.json"); freeze = read(args.replay/"freeze.json")
    for path, digest in freeze["asset_sha256"].items():
        if sha(Path(path)) != digest:
            raise ValueError("Frozen replay dependency changed")
    prior = {int(s["q1"]):s for s in read(args.prior_evidence)["source_provenance"]}
    for stage in freeze["stage_sources"]:
        previous = prior[stage["q1"]]
        if (stage["cache_sha256"] != previous["cache_sha256"]
                or stage["manifest_sha256"] != previous["manifest_sha256"]
                or Path(stage["source_run"]) != Path(previous["source_run"])):
            raise ValueError("Replay source differs from previously frozen cache provenance")
    write(args.replay/"prior_source_audit.json", dict(prior_evidence_sha256=sha(args.prior_evidence),
        all_stage_cache_and_manifest_hashes_match=True, stages=len(freeze["stage_sources"])))
    if (args.replay/"report.html").exists() or (args.replay/"review").exists():
        raise ValueError("Refusing to overwrite completed report/review")
    indexed = {}; rows_by_q = {}
    for stage in results["stages"]:
        rows = []
        for filename, digest in stage["chunks"].items():
            path = args.replay/f"Q{stage['q1']}"/filename
            if sha(path) != digest:
                raise ValueError("Checkpoint hash changed")
            rows.extend(read(path)["rows"])
        if [r["frame_index"] for r in rows] != list(range(stage["frames"])):
            raise ValueError("Replayed frame coverage is incomplete or duplicated")
        rows_by_q[stage["q1"]] = rows
        for row in rows:
            indexed[(stage["q1"], Path(row["image"]).name)] = row
    batches = annotation_batches(args.correction, args.correction.parent.parent)
    benchmark = score_batches(batches, indexed); write(args.replay/"manual_benchmark.json", benchmark)
    manual = manual_sample_envelopes(batches, results["stages"])
    write(args.replay/"manual_sample_envelopes.json", manual)
    manual_by_q = {s["q1"]:s for s in manual}
    selections = select_challenges(results["stages"], rows_by_q, batches)
    keys = build_review(args.replay/"review", selections, args.replay, args.correction)
    make_figures(args.replay, results, keys)
    table = []
    for stage in results["stages"]:
        def band(method):
            m = stage["methods"][method]; lo = m["repeat_low"]; hi = m["repeat_high"]
            return f"{lo['low_um']:.1f}–{hi['high_um']:.1f}" if lo and hi else "证据不足"
        hand = manual_by_q[stage["q1"]]; envelope = hand["conditional_sample_extrema_um"]
        hand_text = (f"{envelope[0]:.1f}–{envelope[1]:.1f} ({hand['annotated_objects']}个标注对象)"
                     if envelope else "未标注")
        table.append(f"<tr><td>{stage['q1']}/20</td><td>{stage['frames']:,}</td>"
            f"<td>{stage['methods']['conservative']['time_coverage']:.1%}</td>"
            f"<td>{stage['methods']['verified']['time_coverage']:.1%}</td>"
            f"<td>{band('conservative')}</td><td>{band('verified')}</td><td>{hand_text}</td>"
            f"<td>{stage['geometry_diagnostic']['max_absolute_endpoint_shift_px']}</td></tr>")
    metrics = benchmark["reused_evaluation_answers6"]["methods"]
    metric_table = "".join(f"<tr><td>{m}</td><td>{v['tp']}</td><td>{v['fp']}</td><td>{v['fn']}</td><td>{v['length_mae_px']:.3f}</td></tr>" for m, v in metrics.items())
    document = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>全帧离线识别复核</title>
    <style>body{{font:16px/1.65 'Microsoft YaHei',sans-serif;max-width:1200px;margin:40px auto;color:#263445;background:#f6f8fa}}table{{border-collapse:collapse;background:white;width:100%}}th,td{{border:1px solid #ccd5df;padding:8px}}img{{max-width:100%}}.note{{background:#fff3dc;padding:18px}}a{{color:#1566ad}}</style>
    <h1>92,436帧全量离线识别复核</h1><p>七档300秒正式帧全部进入冻结模型链，包括空输出。没有连接硬件，没有重训模型，没有改默认BO/MPC。</p>
    <p class="note">下表尺寸是50×50μm、光学暗壁脊线换算条件下的<strong>待复核候选范围</strong>。边界要求单帧三个互不重叠主体落在总宽2μm带内；它不代表已认证的独立生成滴范围，更不是稳定区或MPC可控范围。时间覆盖是检测可用性，空输出不能证明没有液滴。</p>
    <table><tr><th>流量μL/min</th><th>帧数</th><th>保守候选时间覆盖</th><th>完整性分支时间覆盖</th><th>保守重复候选范围μm</th><th>完整性分支重复候选范围μm</th><th>人工样本极值μm（不是重复边界）</th><th>最大暗壁端点偏移px</th></tr>{''.join(table)}</table>
    <p>各分支分别报告；相位扩展有漏检收益也有误报风险。人工已确认样本的极值同时保留，算法候选范围变窄不意味着这些样本失效。七档现场曾观测到生成的记录保留。未把高置信度分数当作真值，未对空缺时间插值。每帧多个主体平分该帧时间权重，100Hz突发段不按帧数放大。同一滴多帧出现及停留时间与长度的关系仍可能带来偏差，所以分位数/CV是画面候选分布，不是独立生成滴的分布或稳定性验收。</p>
    <img src="all_frame_summary.png"><h2>全程定位诊断</h2><p>每5秒取附近九个原图的局部中值，搜索冻结几何附近±8px暗脊线；支持不足保留未决。原图重新扶正与缓存逐像素核对。这里只是60点/档诊断，不能排除检查点间短暂移动，也没有认证物理内壁或独立比例尺。</p><img src="geometry_drift.png">
    <h2>与人工标注的同条件比较</h2><p>以下为已使用过的第6批28图、49个人工完整主体；它仍是复用评测，不能再称新盲测。全部旧/第5/第6批结果和共同匹配对象误差保存在manual_benchmark.json。完整性分支仅筛对象，筛后MAE下降不能说成端点测量本身提高。</p>
    <table><tr><th>分支</th><th>TP</th><th>FP</th><th>FN</th><th>匹配长度MAE/px</th></tr>{metric_table}</table>
    <h2>边界和漏检挑战包</h2><p>已导出{len(keys)}张待人工标注原条带：固定新时段与自动挑选的上下界、分支分歧分别记录。选图依据与预测均冻结。<a href="review/review.html">打开以前的端点作图工具</a>；这是待办验收材料，未把空白答案计作完成。</p>
    <h2>对工作点和MPC的含义</h2><p>目前能得到全时段候选分布、检测间歇、复现边界候选及定位诊断。单次Q2=20流量扫描仍不足以证明指定直径可稳定重复达到；没有独立运动界，不报告生成率或独立滴总数。缺少当前物理比例尺、动态阶跃和重复稳态验证，因此本轮不新授予实际MPC范围。</p>
    <p>追溯：freeze.json记录模型/配置/实现/原始manifest/全条带缓存SHA；每块结果带SHA校验。全部原图检查存在与文件大小，固定网格附近原图另外记录SHA和扶正一致性；没有宣称全部原图内容都重新哈希。</p></html>"""
    (args.replay/"report.html").write_text(document, encoding="utf-8")
    write(args.replay/"report_completion.json", dict(frames=results["frames"], review_images=len(keys),
        human_review_pending=True, implementation_sha256=sha(Path(__file__)),
        report_sha256=sha(args.replay/"report.html"), methods=list(METHODS)))
    print(f"Report complete: {results['frames']} frames, {len(keys)} frozen challenge images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--correction", type=Path)
    parser.add_argument("--prior-evidence", type=Path)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--score-output", type=Path)
    args = parser.parse_args()
    if args.answers:
        if not args.score_output:
            parser.error("--answers requires --score-output")
        score_review(args.replay, args.answers, args.score_output)
    else:
        if not args.correction or not args.prior_evidence or args.score_output:
            parser.error("Report requires --correction and --prior-evidence; scoring requires --answers")
        run(args)
