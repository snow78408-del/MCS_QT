"""Run all three offline research workflows and produce one reviewable report."""
from __future__ import annotations

import argparse
import html
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.prepare_research_inputs import prepare
from tools.research_common import new_output, provenance, read_json, write_json
from tools.research_forecast import run as forecast_run
from tools.research_sam import prepare as prompt_editor, propose
from tools.research_visual import build_report


def mask_extent_diagnostic(proposals: dict, directory: Path, item: dict) -> dict | None:
    """Compare against COARSE prompt-source extents; this is not an independent test."""
    if "rough_interval" not in item:
        return None
    entry = proposals["entries"][0]
    mask = cv2.imread(str(directory/entry["mask"]), 0)
    yy, xx = np.nonzero(mask)
    if not len(xx):
        return dict(status="empty_mask", independent=False)
    quad = np.asarray(item["quad"], float)
    start, end = (quad[0]+quad[3])/2, (quad[1]+quad[2])/2
    axis = end-start; length = np.linalg.norm(axis)
    coordinates = (np.column_stack((xx, yy))-start) @ axis/length
    predicted = [float(coordinates.min()), float(coordinates.max())]
    rough = np.asarray(item["rough_interval"])*length/719
    return dict(status="coarse_prompt_source_comparison", independent=False,
                unit="projected sensor-axis px (not certified length)",
                mask_extent=predicted, rough_extent=rough.tolist(),
                mean_endpoint_difference_px=float(np.mean(abs(np.array(predicted)-rough))),
                note="Same coarse labels generated the seed; no IoU or segmentation accuracy claim.")


def draw_forecasts(results: list[dict], output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = sum(bool(r["records"]) for r in results)
    if not rows:
        return
    columns = max(len(r["records"]) for r in results)
    fig, axes = plt.subplots(rows, columns, figsize=(6*columns, 3.8*rows), squeeze=False)
    for i, result in enumerate(r for r in results if r["records"]):
        for j, record in enumerate(result["records"]):
            ax = axes[i, j]; t = np.arange(5, 300, 10)
            actual = [np.nan if v is None else v for v in record["actual"]]
            ax.plot(t, actual, "ko-", markersize=3, label="observed")
            for name in ("hold", "fir", "arx", "chronos2"):
                if name in record["predictions"]:
                    ax.plot(t, record["predictions"][name], "--" if name == "hold" else "-", label=name)
            label = "train 1Hz / score 5Hz" if result["mixed_source_sampling"] else "train / score 1Hz"
            ax.set(title=record["group"]+" | "+label, xlabel="seconds after observation start", ylabel="length (strip px)")
            ax.legend(fontsize=8); ax.grid(alpha=.2)
        for j in range(len(result["records"]), columns):
            axes[i, j].set_visible(False)
    fig.tight_layout(); fig.savefig(output/"forecast_comparison.png", dpi=150); plt.close(fig)


def run_all(source: Path, labels: Path, dataset: Path, evaluation: Path | None,
            models: Path, output: Path) -> dict:
    new_output(output)
    prepared = prepare(source, labels, output/"inputs")
    print("Inputs prepared", flush=True)
    visual = build_report(output/"inputs/visual_manifest.json", models/"dinov2-small", output/"visual", 24)
    print("Visual review ready", flush=True)
    forecast = forecast_run(dataset, output/"forecast_1hz", models/"chronos-2")
    results = [forecast]
    if evaluation is not None:
        results.append(forecast_run(dataset, output/"forecast_primary5hz", models/"chronos-2", evaluation))
    draw_forecasts(results, output)
    print("Forecast comparison ready", flush=True)
    sam = []
    sam_inputs = []
    for item in prepared["sam_inputs"]:
        sam_inputs.extend([item, dict(item, source_id=item["source_id"]+"_box", prompts=item["box_prompts"])])
    for item in sam_inputs:
        directory = output/("sam_"+item["source_id"])
        predictions = propose(Path(item["clip"]), Path(item["prompts"]), models/"sam2-tiny", directory)
        prompt_editor(Path(item["clip"]), directory/"prompt_editor")
        sam.append(dict(id=item["source_id"], masks=len(predictions["entries"]),
                        seconds=predictions["inference_seconds"], review=str(directory/"review.html"),
                        diagnostic=mask_extent_diagnostic(predictions, directory, item)))
        print("SAM review ready:", item["source_id"], flush=True)
    report = dict(schema="foundation-research-delivery-v1", visual_records=prepared["visual_records"],
        visual_candidates=len(visual["records"]), visual_selected=len(visual["selected_ids"]),
        reference_verified=visual["normal_reference_verified"], sam=sam,
        evaluated_blocks=[len(r["records"]) for r in results],
        provenance=provenance("tools/run_foundation_research.py", "tools/prepare_research_inputs.py"),
        human_review_pending=True, control_authorized=False)
    write_json(output/"delivery.json", report)
    lines = ["# 三项跨领域方法离线验证", "", "本次使用真实历史图像和记录，不连接设备。所有模型保持离线候选。", "",
        f"- 视觉：{report['visual_records']}张原图，{report['visual_candidates']}张候选中选出{report['visual_selected']}张复核。",
        "- 参考图像未经过人工正常确认；特征距离不等于异常概率，不能计算缺壁检出率。",
        "- 使用DINOv2特征记忆库方法，借鉴PatchCore；不是原版PatchCore复现。",
        "- 动态模型仅有两个合格历史正向验证块；不存在已验证反向或频繁调流结论。",
        "- SAM候选没有自动成为训练标签；人工复核、修正及标注耗时比较仍待完成。", "",
        "## 可直接复核", "", "- [视觉难例和差异热图](visual/review.html)",
        "- [同为1Hz原图采样的预测对比](forecast_1hz/report.md)"]
    if evaluation:
        lines.append("- [历史1Hz训练／当前5Hz主采样评分（单独口径）](forecast_primary5hz/report.md)")
    for item in sam:
        lines.append(f'- [SAM {item["id"]}：{item["masks"]}项候选复核](sam_{item["id"]}/review.html)')
    lines += ["", "![预测曲线](forecast_comparison.png)", "", "## SAM粗端点诊断", "",
              "三张静态图的提示点来自历史人工粗端点中心；短片提示点来自原规则。均不是新人工确认。",
              "每项保留单点与单点加范围框两种提示。范围框同样由已有端点推导，不能用其结果证明独立精度。",
              "下表比较使用了提示来源，因此只作诊断，不是独立分割精度或人工节时验收。", "",
              "|样本|候选数|推理时间（秒）|粗端点平均差（传感器轴向px）|", "|---|---:|---:|---:|"]
    for item in sam:
        value = (item["diagnostic"] or {}).get("mean_endpoint_difference_px")
        difference = f"{value:.2f}" if value is not None else "无对应真值"
        lines.append(f'|{item["id"]}|{item["masks"]}|{item["seconds"]:.2f}|{difference}|')
    lines += ["", "## 继续使用", "", "先填写复核页并导出JSON。SAM接受项可通过research_sam.py export导出；未复核项禁止进入训练集。",
              "已有测试图属于开发／回归资料；下一轮精度判断需保留新日期或新实验块。",
              "模型和源图哈希、预测封存、包版本及源码哈希保存在各结果JSON中。预测封存是本次离线运行顺序，不是历史事前预测证据。"]
    (output/"report.md").write_text('\n'.join(lines), encoding="utf-8")
    links = '<li><a href="visual/review.html">视觉难例复核</a></li>'
    links += ''.join(f'<li><a href="sam_{html.escape(r["id"])}/review.html">SAM {html.escape(r["id"])} 候选复核</a>'
                     f' · <a href="sam_{html.escape(r["id"])}/prompt_editor/prompts.html">重新点选提示</a></li>' for r in sam)
    (output/"index.html").write_text('<!doctype html><meta charset="utf-8"><title>三项离线验证</title>'
        '<style>body{font:17px system-ui;max-width:1100px;margin:40px auto;background:#f4f6f8;color:#173044}li{margin:18px}img{width:100%}</style>'
        '<h1>三项跨领域方法离线验证</h1><p>使用真实历史数据。人工标注待复核，预测结果尚不构成闭环资格。</p>'
        '<ul>'+links+'</ul><h2>动态预测对比</h2><p>上排同为1Hz采样，下排历史1Hz训练／当前5Hz评分。'
        '每个验证块的模型排名不同，不能据此认定大模型整体更好。</p><img src="forecast_comparison.png">', encoding="utf-8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "labels", "dataset", "models", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--evaluation-dataset", type=Path)
    a = p.parse_args()
    run_all(a.source, a.labels, a.dataset, a.evaluation_dataset, a.models, a.output)
