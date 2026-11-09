"""Compare frozen range proposals with reviewed endpoints; never fit a model."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from tools.full_vision_replay import distinct_triplet, read, sha, write
from tools.full_vision_report import annotation_batches
from tools.strip_endpoint_review import validate


def validate_proposed_band(predicted, manual, selected_indices, scale: float) -> dict:
    """Require three different manual bodies AND the original total 2um band.

    Recognition agreement and size-band agreement are separate. Dropping one
    mismatched body cannot turn a rejected triplet into accepted evidence.
    """
    if (len(selected_indices) != 3 or len(set(selected_indices)) != 3
            or any(type(i) is not int or not 0 <= i < len(predicted) for i in selected_indices)
            or not np.isfinite(scale) or scale <= 0):
        raise ValueError("Three distinct proposal indices and positive scale required")
    chosen = [predicted[i] for i in selected_indices]
    cost = np.ones((3, len(manual)))
    for i, (a, b) in enumerate(chosen):
        for j, (c, d) in enumerate(manual):
            cost[i, j] = 1-max(0., min(b, d)-max(a, c))/max(1., max(b, d)-min(a, c))
    matched = []
    if cost.size:
        ii, jj = linear_sum_assignment(cost)
        matched = [(int(i), int(j)) for i, j in zip(ii, jj) if cost[i, j] <= .5]
    ds = [equivalent_sphere_diameter_px((manual[j][1]-manual[j][0])*scale, 50., 50.) for _, j in matched]
    recognized = len(matched) == 3
    supported = recognized and bool(distinct_triplet([manual[j] for _, j in matched], ds))
    return dict(all_three_manually_matched=recognized, matched_manual_indices=[j for _, j in matched],
        manual_diameters_um=ds, manual_band_width_um=float(max(ds)-min(ds)) if ds else None,
        repeated_band_supported=supported, physical_scale_certified=False)


def merge_reviewed_frames(batches, scales: dict[int, float]) -> tuple[list[dict], list[dict]]:
    """Latest completed annotation of the exact original replaces older endpoints."""
    merged = {}; replaced = []
    for batch, sources, answers in batches:
        labels = {r["id"]:r for r in answers}
        for source in sources:
            label = labels[source["id"]]
            if not label["review_complete"] or label["frame_status"] in ("pending", "uncertain"):
                continue
            digest = source["image_sha256"]; q = int(source["q1"])
            if sha(Path(source["image"])) != digest:
                raise ValueError("Reviewed original changed")
            intervals = [o["interval"] for o in label["objects"] if o["kind"] == "complete"]
            ds = [equivalent_sphere_diameter_px((b-a)*scales[q], 50., 50.) for a, b in intervals]
            triples = distinct_triplet(intervals, ds)
            record = dict(batch=batch, id=source["id"], q1=q, time_s=source["t"],
                image=source["image"], image_sha256=digest, intervals=intervals,
                conditional_diameters_um=ds, repeated_triplets=triples, frame_status=label["frame_status"])
            if digest in merged:
                old = merged[digest]
                if old["q1"] != q:
                    raise ValueError("Same source image has conflicting flow assignment")
                replaced.append(dict(image_sha256=digest, old_batch=old["batch"], old_id=old["id"],
                    new_batch=batch, new_id=source["id"], endpoints_changed=old["intervals"] != intervals))
            merged[digest] = record
    return list(merged.values()), replaced


def run(args) -> None:
    if args.output.exists():
        raise ValueError("Refusing to overwrite range validation")
    key_path = args.replay/"review/key_keep_closed.json"
    answer = read(args.answers); score = read(args.score/"score.json")
    if (validate(answer, read(args.replay/"review/blank_answers.json"))["status"] != "ready_to_score"
            or sha(args.answers) != score["answer_sha256"]
            or sha(args.replay/"review/freeze.json") != score["package_freeze_sha256"]):
        raise ValueError("Answers are incomplete or differ from the frozen score")
    freeze = read(args.replay/"review/freeze.json")
    if (sha(args.replay/"freeze.json") != freeze["replay_freeze_sha256"]
            or any(sha(args.replay/"review"/name) != digest for name, digest in freeze["assets"].items())):
        raise ValueError("Frozen review package changed")
    key = read(key_path); labels = {r["id"]:r for r in answer["images"]}
    stages = read(args.replay/"results.json")["stages"]
    scales = {s["q1"]:s["nominal_axial_um_per_px"] for s in stages}
    batches = annotation_batches(args.correction, args.correction.parent.parent)
    batches.append(("answers7", [dict(id=r["id"], **r["source"]) for r in key], answer["images"]))
    frames, replaced = merge_reviewed_frames(batches, scales)
    stage_results = []
    for stage in stages:
        q = stage["q1"]; rows = [r for r in frames if r["q1"] == q]
        ds = [d for r in rows for d in r["conditional_diameters_um"]]
        triples = [dict(id=r["id"], batch=r["batch"], time_s=r["time_s"], image=r["image"],
                        image_sha256=r["image_sha256"], **triple) for r in rows for triple in r["repeated_triplets"]]
        stage_results.append(dict(q1=q, q2=20, unique_reviewed_frames=len(rows), annotated_objects=len(ds),
            conditional_sample_extrema_um=[min(ds), max(ds)] if ds else None,
            repeat_low=min(triples, key=lambda t:t["high_um"], default=None),
            repeat_high=max(triples, key=lambda t:t["low_um"], default=None),
            physical_scale_certified=False, stable_generation_verified=False, mpc_control_range_um=None))
    boundary_checks = []
    for stage in stages:
        for method in ("conservative", "verified"):
            for bound in ("repeat_low", "repeat_high"):
                proposed = stage["methods"][method][bound]
                if proposed is None:
                    continue
                entries = [k for k in key if k["source"]["q1"] == stage["q1"]
                           and abs(k["source"]["t"]-proposed["time_s"]) < 1e-9]
                if len(entries) != 1:
                    raise ValueError("Boundary proposal missing from frozen review")
                entry = entries[0]; label = labels[entry["id"]]
                manual = [o["interval"] for o in label["objects"] if o["kind"] == "complete"]
                checked = validate_proposed_band(entry["source"]["predictions"][method], manual,
                                                proposed["indices"], scales[stage["q1"]])
                boundary_checks.append(dict(q1=stage["q1"], method=method, bound=bound, id=entry["id"],
                    proposed_band_um=[proposed["low_um"], proposed["high_um"]], **checked))
    args.output.mkdir(parents=True)
    summary = dict(stages=stage_results, unique_reviewed_frames=len(frames),
        annotated_objects=sum(r["annotated_objects"] for r in stage_results), replaced_annotations=replaced,
        new_review_images=len(key), new_annotated_objects=sum(o["kind"] == "complete" for r in answer["images"] for o in r["objects"]),
        new_statuses=dict(Counter(r["frame_status"] for r in answer["images"])),
        boundary_checks=boundary_checks, frozen_models_retrained=False, physical_scale_certified=False,
        certified_mpc_range_um=None, temporal_independent_droplet_count=None,
        source_sha256={"answers":sha(args.answers), "score":sha(args.score/"score.json"),
            "key":sha(key_path), "implementation":sha(Path(__file__))},
        note="Manual endpoints confirm visible bodies and conditional dimensions only. Sample extrema are not repeated boundaries. Same-frame triplets avoid temporal recounting, but neither prove independent generation nor stable controllability.")
    write(args.output/"range_validation.json", summary)
    write(args.output/"merged_reviewed_frames.json", frames)
    write(args.output/"source_annotation_provenance.json", [dict(batch=batch,
        source_images=[dict(id=s["id"], image_sha256=s["image_sha256"]) for s in sources],
        answers_sha256=hashlib.sha256(json.dumps(answers, sort_keys=True).encode()).hexdigest())
        for batch, sources, answers in batches])
    table = []
    for s in stage_results:
        ds = s["conditional_sample_extrema_um"]; lo = s["repeat_low"]; hi = s["repeat_high"]
        repeat = f"{lo['low_um']:.2f}–{hi['high_um']:.2f}" if lo and hi else "重复证据不足"
        table.append(f"<tr><td>{s['q1']}/20</td><td>{s['annotated_objects']}</td><td>{ds[0]:.2f}–{ds[1]:.2f}</td><td>{repeat}</td></tr>")
    metric_rows = []
    for title, metrics in (("全部57图", score["methods"]), ("固定时段28图", score["strata"]["fixed_time"]),
                           ("挑选难例29图", score["strata"]["selected_hard_case"])):
        for method, m in metrics.items():
            metric_rows.append(f"<tr><td>{title}</td><td>{method}</td><td>{m['tp']}</td><td>{m['fp']}</td><td>{m['fn']}</td><td>{m['length_mae_px']:.3f}</td></tr>")
    checks = "".join(f"<tr><td>{c['q1']}</td><td>{c['method']}/{c['bound']}</td><td>{c['id']}</td><td>{'是' if c['all_three_manually_matched'] else '否'}</td><td>{'通过' if c['repeated_band_supported'] else '未通过'}</td><td>{html.escape(str([round(d,2) for d in c['manual_diameters_um']]))}</td></tr>" for c in boundary_checks)
    document = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>第七批人工答案评分与范围复核</title>
    <style>body{{font:16px/1.6 'Microsoft YaHei',sans-serif;max-width:1200px;margin:36px auto;color:#233;background:#f6f8fa}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:8px;border:1px solid #ccd}}.note{{padding:15px;background:#fff1ce}}</style>
    <h1>第七批：57图人工端点评分与重复边界复核</h1><p>57图全部完成，共154个完整主体、9张无完整滴，0张不确定。F057原文件的三组端点经用户确认，仅补全状态，原坐标未改。模型和阈值未拟合这批答案。</p>
    <p class="note">以下单位μm均以声明50×50μm及光学暗脊线换算为条件。人工可见主体不等于已验证稳定工作点；单帧三个互不重叠主体在总宽2μm带内是本次重复口径。没有把样本极值、分位数或连续多帧同一滴当成重复边界。</p>
    <h2>合并已有人工证据</h2><p>按原图SHA去重，最新已完成端点覆盖同一原图的旧标注。共{len(frames)}张不同原图、{summary['annotated_objects']}个标注主体；这是标注对象数，不是独立生成滴数。各档极值和重复边界分别列出，不保证区间内连续可达。</p>
    <table><tr><th>Q1/Q2 μL/min</th><th>标注对象</th><th>人工样本极值μm</th><th>人工同帧重复边界μm</th></tr>{''.join(table)}</table>
    <h2>旧算法边界逐项核对</h2><p>“三主体匹配”和“尺寸带通过”分开判定。50/20 F019原78.6–79.7μm候选的三个主体均有标注，但人工尺寸约75.8、77.1、79.6μm，未通过原2μm带；保留为样本记录。50/20 F015约80.9μm仍是单个样本。100/20 F034的三个主体约78.6–79.8μm，通过同帧重复口径。</p>
    <table><tr><th>Q1</th><th>分支/边界</th><th>原图</th><th>三主体均匹配</th><th>2μm重复带</th><th>匹配人工直径μm</th></tr>{checks}</table>
    <h2>冻结识别评分</h2><p>TP为匹配主体，FP为误报，FN为漏检。固定时段与按结果挑选的难例分别报告；整包比例不能当作全92,436帧误差率。完整性筛选不改变端点，筛选后MAE变化不是端点算法收益。</p>
    <table><tr><th>集合</th><th>分支</th><th>TP</th><th>FP</th><th>FN</th><th>匹配长度MAE/px</th></tr>{''.join(metric_rows)}</table>
    <p>共同匹配的116个手工对象：规则长度MAE约8.06px、保守细化4.49px、扩展及完整性4.18px。仍存在近图边漏检、上游液丝误报及跨主体合并；没有据本批分数自动调整在线阈值。</p>
    <p>详细原图、替代记录、重复三主体索引和评分均保存在同目录JSON；原冻结回放及原报告保持不变。本次MPC稳定可控范围仍未认证。</p></html>"""
    (args.output/"report.html").write_text(document, encoding="utf-8")
    print(f"Validated {len(boundary_checks)} proposed bounds; {len(frames)} unique manually reviewed frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "correction", "answers", "score", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    run(parser.parse_args())
