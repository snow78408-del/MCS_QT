"""DINOv2 diversity review and PatchCore-inspired patch-distance diagnostics.

This is a DINO feature-memory ablation, not the original PatchCore benchmark
implementation. Reference distance is not an anomaly probability or wall label.
"""
from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.research_review_drafts import draft_script
from tools.research_common import load_image, model_identity, new_output, provenance, read_json, sha256, validate_records, write_json
from tools.convolution_geometry import FrozenWallMonitor


def unit_rows(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Finite feature matrix required")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms < 1e-8):
        raise ValueError("Zero feature vector")
    return values / norms


def farthest_first(features: np.ndarray, count: int, priority: np.ndarray | None = None) -> list[int]:
    """Deterministic cosine diversity, optionally seeded by diagnostic disagreement."""
    x = unit_rows(features)
    if not 1 <= count <= len(x):
        raise ValueError("Selection size out of range")
    p = np.zeros(len(x)) if priority is None else np.asarray(priority, float)
    if p.shape != (len(x),) or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("Invalid priority")
    p = p / max(float(p.max()), 1.)
    selected = [int(np.argmax(p))]
    distance = np.full(len(x), np.inf)
    for _ in range(count - 1):
        distance = np.minimum(distance, np.maximum(0, 1 - x @ x[selected[-1]]))
        utility = distance + .25 * p
        utility[selected] = -np.inf
        selected.append(int(np.argmax(utility)))
    return selected


def patch_distance(query: np.ndarray, memory: np.ndarray) -> np.ndarray:
    q, m = unit_rows(query), unit_rows(memory)
    if not len(m):
        raise ValueError("Empty reference memory")
    return np.concatenate([np.maximum(0, 1 - part @ m.T).min(axis=1)
                           for part in np.array_split(q, max(1, len(q) // 64))])


class DinoFeatures:
    def __init__(self, model_dir: Path):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.identity = model_identity(model_dir)
        self.torch = torch
        torch.set_num_threads(4)
        self.processor = AutoImageProcessor.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval()

    def __call__(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        from PIL import Image
        # Preserve the full field; the default centre crop can remove missing-wall evidence.
        inputs = self.processor(images=Image.fromarray(gray).convert("RGB"), do_center_crop=False,
                                size={"height": 224, "width": 224}, return_tensors="pt")
        with self.torch.inference_mode():
            tokens = self.model(**inputs).last_hidden_state[0].cpu().numpy()
        return tokens[0], tokens[1:]


def build_report(manifest: Path, model_dir: Path, output: Path, count: int = 24) -> dict:
    data = read_json(manifest)
    records = data["records"]
    validate_records(records)
    if not 1 <= count <= len(records):
        raise ValueError("Invalid review count")
    refs = [r for r in records if r.get("role") == "reference"]
    candidates = [r for r in records if r.get("role") == "candidate"]
    if not refs or not candidates or len(refs) + len(candidates) != len(records):
        raise ValueError("Explicit reference/candidate roles required")
    if ({r["group"] for r in refs} & {r["group"] for r in candidates}
            or {r["sha256"] for r in refs} & {r["sha256"] for r in candidates}):
        raise ValueError("Reference/candidate group or image leakage")
    new_output(output)
    extractor = DinoFeatures(model_dir)
    embeddings, patches, images, times = [], [], [], []
    for row in records:
        image = load_image(row)
        start = time.perf_counter()
        global_, local = extractor(image)
        times.append(time.perf_counter() - start)
        images.append(image); embeddings.append(global_); patches.append(local)
    memory = np.vstack([p for r, p in zip(records, patches) if r["role"] == "reference"])
    memory = memory[farthest_first(memory, min(256, len(memory)))]
    candidate_indices = [i for i, r in enumerate(records) if r["role"] == "candidate"]
    # Exact duplicates are listed but only one enters the human review queue.
    unique, seen = [], set()
    for i in candidate_indices:
        if records[i]["sha256"] not in seen:
            unique.append(i); seen.add(records[i]["sha256"])
    priorities = np.array([records[i].get("disagreement", 0.) for i in unique])
    chosen = [unique[i] for i in farthest_first(np.asarray(embeddings)[unique], min(count, len(unique)), priorities)]
    rows, cards = [], []
    monitors = {}
    for i in candidate_indices:
        row, gray = records[i], images[i]
        distance = patch_distance(patches[i], memory)
        side = int(np.sqrt(len(distance)))
        if side * side != len(distance):
            raise ValueError("Expected square DINO patch grid")
        quality = None
        if row.get("geometry_reference") and row.get("walls"):
            key = (row["group"], row["geometry_reference"]["sha256"], str(row["walls"]))
            if key not in monitors:
                monitors[key] = FrozenWallMonitor(load_image(row["geometry_reference"]), row["walls"])
            quality = monitors[key].check(gray)
        item = dict(id=row["id"], group=row["group"], sha256=row["sha256"], source_exclusion=row.get("source_exclusion"),
                    image=row["image"], reference_distance_p95=float(np.percentile(distance, 95)),
                    disagreement=row.get("disagreement"), selected=i in chosen,
                    geometry_diagnostic=quality, human_label=None, review_complete=False)
        rows.append(item)
        if i in chosen:
            # Fixed [0, 2] cosine scale across all images; no per-image heatmap rescaling.
            heat = cv2.resize(distance.reshape(side, side), (gray.shape[1], gray.shape[0]))
            colors = cv2.applyColorMap(np.uint8(np.clip(heat / 2, 0, 1) * 255), cv2.COLORMAP_TURBO)
            overlay = cv2.addWeighted(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), .6, colors, .4, 0)
            cv2.imwrite(str(output / f"heat_{i:04d}.png"), overlay)
            _, encoded = cv2.imencode(".png", gray)
            original = base64.b64encode(encoded).decode("ascii")
            state_names = {"stable_candidate": "与参考接近（待人工确认）", "wall_unresolved": "管壁证据不确定",
                           "wall_spacing_changed": "疑似壁距变化", "wall_tilt_changed": "疑似倾角变化",
                           "view_drift": "疑似视野移动", "geometry_unresolved": "几何条件无法确认"}
            quality_text = state_names.get((quality or {}).get("state"), "没有可用管壁诊断")
            cards.append(f'<article><h3>{html.escape(row["id"])}</h3><p>{html.escape(row["group"])} · '
                         f'参考距离 P95={item["reference_distance_p95"]:.4f}</p>'
                         f'<img src="data:image/png;base64,{original}"><img src="heat_{i:04d}.png">'
                         f'<p>现有管壁提示：{quality_text}</p><label>人工类别 '
                         f'<select data-id="{html.escape(row["id"], quote=True)}"><option value="">未复核</option>'
                         '<option>仅管道，无液滴</option><option>完整滴可见</option><option>液丝或间隙</option><option>管壁不完整</option>'
                         '<option>图像不可判读</option><option>不确定</option></select></label></article>')
    result = dict(schema="visual-research-v1", model=extractor.identity, source_manifest=str(manifest),
                  reference_ids=[r["id"] for r in refs], selected_ids=[records[i]["id"] for i in chosen],
                  method="DINOv2 global diversity + cosine patch memory, not canonical PatchCore",
                  normal_reference_verified=all(r.get("normal_confirmed") is True for r in refs),
                  duplicate_candidate_count=len(candidate_indices)-len(unique),
                  feature_seconds=times, records=rows, control_authorized=False,
                  limitations=["Reference distance is not a calibrated defect score.",
                               "Changed droplet phase and illumination may be normal.",
                               "Selection is development review, never an independent accuracy test."])
    result["provenance"] = provenance("tools/research_visual.py", "tools/research_common.py", "tools/convolution_geometry.py")
    result["source_manifest_sha256"] = sha256(manifest)
    write_json(output / "results.json", result)
    np.savez_compressed(output / "features.npz", global_features=np.asarray(embeddings), memory=memory)
    (output / "review.html").write_text('<!doctype html><meta charset="utf-8"><title>难例复核</title>'
        '<style>body{font:16px system-ui;background:#f2f4f7;margin:24px}article{background:white;padding:16px;'
        'margin:16px 0}img{width:48%;max-width:720px}</style><h1>多日期难例与视野诊断</h1>'
        '<p>左为原图，右为与参考图像的特征距离。热图仅提示差异，不判定缺壁或气泡；标注尚未填写。</p>'
        '<label>复核人<input id="reviewer"></label><button id="export">导出复核 JSON</button>'
        + ''.join(cards) + '<script>const source='+json.dumps(sha256(output/"results.json"))+';'
        'document.getElementById("export").onclick=()=>{const reviewer=document.getElementById("reviewer").value.trim();'
        'if(!reviewer){alert("请填写复核人");return;}const rows=[...document.querySelectorAll("select[data-id]")]'
        '.map(s=>({id:s.dataset.id,label:s.value||null,review_complete:!!s.value}));'
        'const u=URL.createObjectURL(new Blob([JSON.stringify({source_sha256:source,reviewer,rows},null,2)],{type:"application/json"}));'
        'const a=document.createElement("a");a.href=u;a.download="visual_review.json";a.click();'
        'setTimeout(()=>URL.revokeObjectURL(u),1000);};</script>' + draft_script('visual'), encoding="utf-8")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=24)
    args = p.parse_args()
    result = build_report(args.manifest, args.model, args.output, args.count)
    print(f"Selected {len(result['selected_ids'])} images for review")
