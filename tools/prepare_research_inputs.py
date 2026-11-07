"""Deterministically sample existing manifests; never fabricate human labels."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.research_common import load_image, new_output, read_json, sha256, write_json
from tools.audit_convolution import measure
from backend.vision.rectified_roi import rectify_channel_frame, wall_line_quad


def box_prompt(path: Path, prompts: dict, corners: np.ndarray, shape: tuple[int, int]) -> Path:
    from copy import deepcopy
    h, w = shape
    left, top = np.maximum(0, corners.min(axis=0)-3)
    right, bottom = np.minimum([w-1, h-1], corners.max(axis=0)+3)
    variant = deepcopy(prompts)
    variant["objects"][0]["box"] = [float(left), float(top), float(right), float(bottom)]
    variant["objects"][0]["source"] += "; box derived from same coarse extent, not independent truth"
    destination = path.with_name(path.stem+"_box.json")
    write_json(destination, variant)
    return destination


def prepare(source: Path, labels: Path, output: Path) -> dict:
    data, human = read_json(source), read_json(labels)
    new_output(output)
    records = []
    stages = [s for s in data["stages"] if s["frames"]]
    first_date = min(s["date"] for s in stages)
    reference_groups = sorted({s["date"]+"/"+s["block"] for s in stages if s["date"] == first_date})[:2]
    for stage in stages:
        group = stage["date"]+"/"+stage["block"]
        frames = stage["frames"]
        reference = min(frames, key=lambda f: abs(f["t"]-10))
        reference = dict(image=reference["image"], sha256=sha256(Path(reference["image"])))
        seen = set()
        for stamp in (30., 150., 270.):
            frame = min(frames, key=lambda f: abs(f["t"]-stamp))
            if frame["image"] in seen:
                continue
            seen.add(frame["image"])
            row = dict(id=f'{stage["date"]}_{stage["block"]}_{stage["phase"]}_{int(stamp)}', group=group,
                image=frame["image"], sha256=sha256(Path(frame["image"])), time_s=frame["t"],
                role="reference" if group in reference_groups else "candidate", normal_confirmed=False,
                geometry_reference=reference, walls=stage["walls"], source_exclusion=stage.get("exclusion"))
            image = load_image(row)
            strip = rectify_channel_frame(image, stage["walls"])
            if strip is not None:
                predictions = [measure(strip, s) for s in (0., .7, 1.4, 2.8)]
                counts = [len(p) for p in predictions]
                row.update(disagreement=float(max(counts)-min(counts)), rule_counts=counts,
                           disagreement_method="candidate-count range over sigma 0/.7/1.4/2.8; not human error")
            else:
                row.update(disagreement=0., rule_counts=None)
            records.append(row)
    write_json(output/"visual_manifest.json", dict(records=records, source_sha256=sha256(source),
        note="Fixed time sampling; reference groups are exploratory, not human-verified normal images."))
    # Single-image probes use coarse existing human extents, NOT new verified SAM labels.
    sam_inputs = []
    chosen_dates = set()
    for record in human["records"]:
        intervals = [(a, b) for a, b in record["intervals"] if 15 < a < b < 705]
        if record["split"] != "train" or not intervals or record["date"] in chosen_dates:
            continue
        chosen_dates.add(record["date"])
        frame = dict(id=record["id"], image=record["image"], sha256=record["image_sha256"],
                     group=record["date"]+"/"+record["block"], time_s=0., split=record["split"],
                     time_basis="single image; zero is local index, not acquisition time")
        clip = output/f'clip_{record["id"]}.json'
        write_json(clip, dict(frames=[frame], source_labels_sha256=sha256(labels)))
        # Original label projection was linear along the channel centre, normalized to 719.
        quad = np.asarray(record["quad"], float)
        start, end = (quad[0]+quad[3])/2, (quad[1]+quad[2])/2
        a, b = intervals[0]
        point = start+(end-start)*((a+b)/2/719)
        prompts = dict(clip_sha256=sha256(clip), objects=[dict(object_id=1, frame_index=0,
            points=[point.tolist()], labels=[1], source="centre inferred from historical rough human endpoints; diagnostic only")])
        prompt_path = output/f'prompts_{record["id"]}.json'
        write_json(prompt_path, prompts)
        corners = np.array([quad[0]+(quad[1]-quad[0])*f for f in (a/719, b/719)]
                           + [quad[3]+(quad[2]-quad[3])*f for f in (a/719, b/719)])
        box_path = box_prompt(prompt_path, prompts, corners, load_image(frame).shape)
        sam_inputs.append(dict(clip=str(clip), prompts=str(prompt_path), rough_interval=[a, b],
                               box_prompts=str(box_path), quad=record["quad"], source_id=record["id"]))
        if len(chosen_dates) >= 3:
            break
    # A short true-time clip tests video propagation separately from the coarse-label probes.
    for stage in reversed(stages):
        if stage.get("exclusion"):
            continue
        frames = stage["frames"]
        start_index = min(range(len(frames)), key=lambda i: abs(frames[i]["t"]-270.))
        part = frames[start_index:start_index+6]
        if len(part) != 6 or np.any(np.diff([f["t"] for f in part]) > .2):
            continue
        rows = [dict(id=f"video_{i}", image=f["image"], sha256=sha256(Path(f["image"])),
                     time_s=f["t"], group=stage["date"]+"/"+stage["block"]) for i, f in enumerate(part)]
        im = load_image(rows[0]); strip = rectify_channel_frame(im, stage["walls"])
        intervals = measure(strip, 0.) if strip is not None else []
        if not intervals:
            continue
        # Invert the same registration used by the original rule, without rescaling by image width.
        a, b = intervals[0]
        walls = stage["walls"]; h, w = im.shape
        quad, nx, ny = wall_line_quad(w, h, walls)
        inverse = cv2.getPerspectiveTransform(np.array([[0, 0], [nx-1, 0], [nx-1, ny-1], [0, ny-1]], np.float32), quad)
        points = np.array([[(a+b)/2, (ny-1)/2], [a, 0], [b, 0], [b, ny-1], [a, ny-1]], np.float32)
        mapped = cv2.perspectiveTransform(points[None], inverse)[0]
        point = mapped[0]
        clip = output/"clip_video.json"; prompt_path = output/"prompts_video.json"
        write_json(clip, dict(frames=rows, walls=walls, sampling="actual recorded time; no identity truth"))
        prompts = dict(clip_sha256=sha256(clip), objects=[dict(object_id=1, frame_index=0,
            points=[point.tolist()], labels=[1], source="existing rule candidate centre; NOT human input")])
        write_json(prompt_path, prompts)
        box_path = box_prompt(prompt_path, prompts, mapped[1:], im.shape)
        sam_inputs.append(dict(clip=str(clip), prompts=str(prompt_path), box_prompts=str(box_path), source_id="video"))
        break
    result = dict(visual_records=len(records), reference_groups=reference_groups, sam_inputs=sam_inputs,
                  control_authorized=False)
    write_json(output/"prepared.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "labels", "output"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    print(prepare(args.source, args.labels, args.output))
