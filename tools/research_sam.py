"""Bounded offline SAM 2 annotation proposals with explicit human review export."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.research_review_drafts import draft_script
from tools.research_common import load_image, model_identity, new_output, provenance, read_json, sha256, write_json


def validate_clip(clip: dict) -> list[np.ndarray]:
    frames = clip["frames"]
    if not 1 <= len(frames) <= 32:
        raise ValueError("Use short clips of 1..32 original frames")
    if len({f["group"] for f in frames}) != 1:
        raise ValueError("Cannot propagate across experiment groups")
    stamps = np.array([f["time_s"] for f in frames], float)
    if not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0):
        raise ValueError("Strictly increasing actual timestamps required")
    if len({f["sha256"] for f in frames}) != len(frames):
        raise ValueError("Duplicate frames in clip")
    images = [load_image(f) for f in frames]
    if len({im.shape for im in images}) != 1:
        raise ValueError("Frame dimensions changed")
    return images


def validate_prompts(prompts: dict, frames: list[np.ndarray], clip_hash: str) -> None:
    if prompts.get("clip_sha256") != clip_hash:
        raise ValueError("Prompts belong to another clip")
    objects = prompts["objects"]
    if not 1 <= len(objects) <= 16 or len({o["object_id"] for o in objects}) != len(objects):
        raise ValueError("1..16 unique object prompts required")
    for obj in objects:
        if type(obj["object_id"]) is not int or obj["object_id"] <= 0:
            raise ValueError("Positive integer object IDs required")
        index = obj["frame_index"]
        if type(index) is not int or not 0 <= index < len(frames):
            raise ValueError("Prompt frame outside clip")
        points, labels = np.asarray(obj["points"], float), np.asarray(obj["labels"])
        h, w = frames[index].shape
        if (points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= 32
                or labels.shape != (len(points),) or not np.isfinite(points).all()
                or np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h)
                or not np.isin(labels, [0, 1]).all() or not np.any(labels == 1)):
            raise ValueError("Invalid foreground/background prompt coordinates")
        if not obj.get("source"):
            raise ValueError("Prompt source required")
        if obj.get("box") is not None:
            box = np.asarray(obj["box"], float)
            if (box.shape != (4,) or not np.isfinite(box).all()
                    or not 0 <= box[0] < box[2] < w or not 0 <= box[1] < box[3] < h):
                raise ValueError("Invalid prompt box")


def prepare(clip_path: Path, output: Path) -> None:
    clip = read_json(clip_path)
    images = validate_clip(clip)
    new_output(output)
    h, w = images[0].shape
    payload = dict(clip_sha256=sha256(clip_path), width=w, height=h, frames=[])
    for image in images:
        _, encoded = cv2.imencode(".png", image)
        payload["frames"].append("data:image/png;base64," + base64.b64encode(encoded).decode("ascii"))
    page = PROMPT_HTML.replace("__PAYLOAD__", json.dumps(payload).replace("<", "\\u003c"))
    (output / "prompts.html").write_text(page, encoding="utf-8")


def propose(clip_path: Path, prompts_path: Path, model_dir: Path, output: Path) -> dict:
    import torch
    from PIL import Image
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    clip, prompts = read_json(clip_path), read_json(prompts_path)
    images = validate_clip(clip)
    validate_prompts(prompts, images, sha256(clip_path))
    identity = model_identity(model_dir)
    new_output(output)
    torch.set_num_threads(4)
    model = Sam2VideoModel.from_pretrained(model_dir, local_files_only=True).eval()
    processor = Sam2VideoProcessor.from_pretrained(model_dir, local_files_only=True)
    session = processor.init_video_session(video=[Image.fromarray(im).convert("RGB") for im in images],
                                           inference_device="cpu")
    start = time.perf_counter()
    with torch.inference_mode():
        for obj in prompts["objects"]:
            processor.add_inputs_to_inference_session(session, frame_idx=obj["frame_index"],
                obj_ids=obj["object_id"], input_points=[[obj["points"]]], input_labels=[[obj["labels"]]],
                input_boxes=[[obj["box"]]] if obj.get("box") is not None else None)
            model(inference_session=session, frame_idx=obj["frame_index"])
        entries = []
        for result in model.propagate_in_video_iterator(session, start_frame_idx=0, max_frame_num_to_track=len(images)):
            idx = int(result.frame_idx)
            if not 0 <= idx < len(images):
                raise ValueError("SAM returned out-of-range frame")
            h, w = images[idx].shape
            masks = processor.post_process_masks([result.pred_masks], original_sizes=[[h, w]], binarize=False)[0]
            for j, obj_id in enumerate(session.obj_ids):
                mask = (masks[j, 0].cpu().numpy() > 0).astype(np.uint8)
                name = f"frame_{idx:03d}_object_{obj_id}"
                cv2.imwrite(str(output / (name + ".png")), mask*255)
                overlay = cv2.cvtColor(images[idx], cv2.COLOR_GRAY2BGR)
                overlay[mask > 0] = (.55*overlay[mask > 0] + .45*np.array([40, 220, 255])).astype(np.uint8)
                cv2.imwrite(str(output / (name + "_overlay.png")), overlay)
                raw_name = f"raw_{idx:03d}.png"
                cv2.imwrite(str(output / raw_name), images[idx])
                entries.append(dict(id=name, frame_index=idx, object_id=int(obj_id),
                    source=clip["frames"][idx], mask=name+".png", mask_sha256=sha256(output/(name+".png")),
                    overlay=name+"_overlay.png", raw=raw_name, width=w, height=h,
                    mask_area_px=int(mask.sum()), status="unreviewed", kind=None, polygon=None))
    result = dict(schema="sam-review-v1", clip_sha256=sha256(clip_path), prompts=prompts,
                  model=identity, inference_seconds=time.perf_counter()-start, entries=entries,
                  control_authorized=False, human_review_complete=False)
    result["provenance"] = provenance("tools/research_sam.py", "tools/research_common.py")
    write_json(output / "proposals.json", result)
    package_id = sha256(output / "proposals.json")
    payload = dict(package_id=package_id, entries=entries, reviewer="")
    (output / "review.html").write_text(REVIEW_HTML.replace("__PAYLOAD__", json.dumps(payload).replace("<", "\\u003c")), encoding="utf-8")
    return result


def export_review(proposals: Path, answers: Path, output: Path) -> dict:
    package, review = read_json(proposals), read_json(answers)
    if review.get("package_id") != sha256(proposals) or not str(review.get("reviewer", "")).strip():
        raise ValueError("Matching package and explicit reviewer required")
    original = {r["id"]: r for r in package["entries"]}
    responses = review.get("entries", [])
    if len(responses) != len(original) or {r["id"] for r in responses} != original.keys():
        raise ValueError("Review entries do not match proposals")
    accepted = []
    for row in responses:
        if row.get("status") not in {"accepted", "rejected", "uncertain", "unreviewed"}:
            raise ValueError("Unknown review status")
        if row["status"] != "accepted":
            continue
        if row.get("kind") not in {"complete_droplet", "filament", "gap", "wall", "uncertain"}:
            raise ValueError("Explicit class required for accepted mask")
        precision = row.get("label_precision", "unspecified")
        if precision not in {"unspecified", "coarse_region", "pixel_reviewed"}:
            raise ValueError("Unknown label precision")
        src = original[row["id"]]
        mask_path = proposals.parent / src["mask"]
        if sha256(mask_path) != src["mask_sha256"]:
            raise ValueError("Proposal mask changed since review")
        mask = cv2.imread(str(mask_path), 0)
        h, w = src["height"], src["width"]
        if mask is None or mask.shape != (h, w):
            raise ValueError("Proposal mask dimensions changed")
        polygon = row.get("polygon")
        if polygon is not None:
            points = np.asarray(polygon, float)
            if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all()
                    or np.any(points < 0) or np.any(points[:, 0] >= w) or np.any(points[:, 1] >= h)):
                raise ValueError("Correction polygon outside source image")
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 255)
        if not mask.any():
            raise ValueError("Cannot accept an empty object mask")
        accepted.append((dict(id=row["id"], source=src["source"], kind=row["kind"],
                              label_precision=precision,
                              annotation_use="search_region_only" if precision == "coarse_region" else "reviewed_candidate",
                              pixel_supervision_allowed=precision == "pixel_reviewed" and row["kind"] != "uncertain",
                              corrected=polygon is not None, mask=row["id"]+".png"), mask))
    if not accepted:
        raise ValueError("No human-accepted annotations; unreviewed masks cannot become training labels")
    new_output(output)
    for row, mask in accepted:
        cv2.imwrite(str(output / row["mask"]), mask)
        row["mask_sha256"] = sha256(output / row["mask"])
        if row["label_precision"] == "coarse_region":
            row["region_mask"] = row.pop("mask")
            row["region_mask_sha256"] = row.pop("mask_sha256")
    result = dict(schema="reviewed-annotations-v2", reviewer=review["reviewer"],
                  package_sha256=sha256(proposals), answers_sha256=sha256(answers),
                  objects=[r for r, _ in accepted], unlabeled_pixels_are_negative=False,
                  independent_test=False, control_authorized=False)
    write_json(output / "annotations.json", result)
    return result


PROMPT_HTML = '''<!doctype html><meta charset="utf-8"><title>SAM 2 提示标注</title>
<style>body{font:16px system-ui;margin:24px}canvas{max-width:100%;border:1px solid #aaa}button,input,select{margin:6px;padding:8px}</style>
<h1>SAM 2 短片提示</h1><p>选帧，在同一对象上添加前景点，必要时添加背景点。保存对象后可提示其他对象。坐标按原图保存。</p>
<label>帧 <input id="frame" type="number" min="0" value="0"></label><label>对象编号 <input id="obj" type="number" min="1" value="1"></label>
<select id="label"><option value="1">前景点</option><option value="0">背景点</option></select>
<button id="box">框选范围（两角点）</button><button id="clearbox">取消范围框</button><button id="undo">撤销点</button><button id="save">保存对象</button><button id="export">导出 prompts.json</button><p id="status"></p><canvas id="c"></canvas>
<script>const data=__PAYLOAD__,c=document.getElementById('c'),ctx=c.getContext('2d'),$=id=>document.getElementById(id);c.width=data.width;c.height=data.height;
let points=[],labels=[],objects=[],box=null,boxPoints=[],boxing=false,img=new Image();$('frame').max=data.frames.length-1;
function draw(){ctx.drawImage(img,0,0);points.forEach((p,i)=>{ctx.fillStyle=labels[i]?'#00ff66':'#ff3344';ctx.beginPath();ctx.arc(...p,4,0,7);ctx.fill();});if(box){ctx.strokeStyle='#00ccff';ctx.strokeRect(box[0],box[1],box[2]-box[0],box[3]-box[1]);}$('status').textContent=`当前点 ${points.length}，已保存对象 ${objects.length}`+(boxing?'；请点范围框的两个对角':'');}
function show(){points=[];labels=[];box=null;boxing=false;boxPoints=[];img.onload=draw;img.src=data.frames[+$('frame').value];} $('frame').onchange=show;
$('box').onclick=()=>{boxing=true;boxPoints=[];draw();};$('clearbox').onclick=()=>{box=null;boxing=false;boxPoints=[];draw();};
c.onclick=e=>{const r=c.getBoundingClientRect(),p=[Math.min(c.width-1,Math.max(0,(e.clientX-r.left)*c.width/r.width)),Math.min(c.height-1,Math.max(0,(e.clientY-r.top)*c.height/r.height))];if(boxing){boxPoints.push(p);if(boxPoints.length===2){const a=boxPoints[0],b=boxPoints[1];box=[Math.min(a[0],b[0]),Math.min(a[1],b[1]),Math.max(a[0],b[0]),Math.max(a[1],b[1])];boxing=false;}}else{points.push(p);labels.push(+$('label').value);}draw();};
$('undo').onclick=()=>{points.pop();labels.pop();draw();};$('save').onclick=()=>{if(!labels.includes(1)){alert('至少一个前景点');return;}objects=objects.filter(o=>o.object_id!==+$('obj').value);objects.push({object_id:+$('obj').value,frame_index:+$('frame').value,points,labels,box,source:'human_clicks'});points=[];labels=[];box=null;draw();};
$('export').onclick=()=>{if(!objects.length)return;const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify({clip_sha256:data.clip_sha256,objects},null,2)],{type:'application/json'}));a.href=u;a.download='prompts.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};show();</script>'''

REVIEW_HTML = '''<!doctype html><meta charset="utf-8"><title>SAM 2 候选复核</title>
<style>body{font:16px system-ui;background:#f3f5f7;margin:24px}canvas{max-width:100%;border:1px solid #aaa}button,input,select{padding:8px;margin:5px}</style>
<h1>SAM 2 候选复核</h1><p>传播掩膜只是候选。逐项接受、拒绝或保留不确定；需要修正时点击原图画多边形。未标注区域不作为负类。</p>
<label>复核人<input id="reviewer"></label><button id="export">导出复核 JSON</button><label>恢复复核<input id="import" type="file" accept=".json"></label><br>
<button id="prev">上一项</button><span id="position"></span><button id="next">下一项</button>
<select id="display"><option value="overlay">候选叠加</option><option value="raw">原图</option></select>
<select id="status"><option value="unreviewed">未复核</option><option value="accepted">接受</option><option value="rejected">拒绝</option><option value="uncertain">不确定</option></select>
<select id="kind"><option value="">选择类别</option><option value="complete_droplet">完整液滴</option><option value="filament">液丝</option><option value="gap">间隙</option><option value="wall">管壁</option><option value="uncertain">不确定</option></select>
<select id="precision"><option value="unspecified">精度未说明</option><option value="coarse_region">人工粗范围（仅搜索区域）</option><option value="pixel_reviewed">逐像素边界已复核</option></select><button id="correct">开始多边形修正</button><button id="undo">撤销点</button><button id="clear">取消修正</button><p id="hint"></p><canvas id="c"></canvas>
<script>const data=__PAYLOAD__,$=id=>document.getElementById(id),c=$('c'),ctx=c.getContext('2d');let rows=structuredClone(data.entries),i=0,img=new Image(),editing=false;
function draw(){ctx.drawImage(img,0,0);const p=rows[i].polygon;if(p&&p.length){ctx.strokeStyle='#ff44cc';ctx.beginPath();p.forEach((x,j)=>j?ctx.lineTo(...x):ctx.moveTo(...x));ctx.closePath();ctx.stroke();} $('hint').textContent=editing?'点击添加修正多边形顶点（至少3点），完成后选择接受。':'请核对边界和对象身份；空掩膜不能接受。';}
function show(){editing=false;const r=rows[i];c.width=r.width;c.height=r.height;$('position').textContent=r.id;$('status').value=r.status;$('kind').value=r.kind||'';$('precision').value=r.label_precision||'unspecified';img.onload=draw;img.src=r[$('display').value];$('prev').disabled=i===0;$('next').disabled=i===rows.length-1;}
$('prev').onclick=()=>{if(i>0){i--;show();}};$('next').onclick=()=>{if(i<rows.length-1){i++;show();}};$('display').onchange=show;
$('status').onchange=()=>{rows[i].status=$('status').value;editing=false;};$('kind').onchange=()=>{rows[i].kind=$('kind').value;rows[i].status='unreviewed';$('status').value='unreviewed';};
$('precision').onchange=()=>{rows[i].label_precision=$('precision').value;rows[i].status='unreviewed';$('status').value='unreviewed';};
$('correct').onclick=()=>{rows[i].polygon=[];rows[i].status='unreviewed';$('status').value='unreviewed';$('display').value='raw';show();editing=true;draw();};
c.onclick=e=>{if(!editing)return;const r=c.getBoundingClientRect();rows[i].polygon.push([(e.clientX-r.left)*c.width/r.width,(e.clientY-r.top)*c.height/r.height]);rows[i].status='unreviewed';$('status').value='unreviewed';draw();};
$('undo').onclick=()=>{rows[i].polygon?.pop();rows[i].status='unreviewed';$('status').value='unreviewed';draw();};$('clear').onclick=()=>{rows[i].polygon=null;rows[i].status='unreviewed';$('status').value='unreviewed';editing=false;draw();};
$('export').onclick=()=>{if(!$('reviewer').value.trim()){alert('请填写复核人');return;}const a=document.createElement('a'),u=URL.createObjectURL(new Blob([JSON.stringify({package_id:data.package_id,reviewer:$('reviewer').value,entries:rows},null,2)],{type:'application/json'}));a.href=u;a.download='sam_review.json';a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};
$('import').onchange=async e=>{try{const d=JSON.parse(await e.target.files[0].text());if(d.package_id!==data.package_id||d.entries.length!==rows.length||d.entries.some((r,k)=>r.id!==rows[k].id))throw Error('复核包不匹配');rows=rows.map((r,k)=>({...r,status:d.entries[k].status,kind:d.entries[k].kind,polygon:d.entries[k].polygon,label_precision:d.entries[k].label_precision||'unspecified'}));$('reviewer').value=d.reviewer;show();document.dispatchEvent(new Event('review-imported'));}catch(e){alert(e.message);}};show();</script>'''


REVIEW_HTML += draft_script("sam")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--clip", type=Path, required=True)
    prop = sub.add_parser("propose")
    prop.add_argument("--clip", type=Path, required=True)
    prop.add_argument("--prompts", type=Path, required=True)
    prop.add_argument("--model", type=Path, required=True)
    exp = sub.add_parser("export")
    exp.add_argument("--proposals", type=Path, required=True)
    exp.add_argument("--answers", type=Path, required=True)
    for parser in (prep, prop, exp):
        parser.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.action == "prepare":
        prepare(a.clip, a.output)
    elif a.action == "propose":
        print("Proposed masks:", len(propose(a.clip, a.prompts, a.model, a.output)["entries"]))
    else:
        print("Reviewed masks:", len(export_review(a.proposals, a.answers, a.output)["objects"]))
