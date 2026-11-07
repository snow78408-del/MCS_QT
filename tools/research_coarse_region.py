"""Single-image diagnostic: use a coarse region to bound existing wall detection.

Never black out pixels outside the polygon: doing so would manufacture edges.
This diagnostic cannot establish temporal persistence or boundary accuracy.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.channel_region import detect_channel_region
from backend.vision.config import ChannelRegionConfig
from tools.research_common import load_image, new_output, read_json, sha256, write_json


def run(annotations: Path, output: Path) -> dict:
    package = read_json(annotations)
    if package.get("schema") != "reviewed-annotations-v2":
        raise ValueError("Precision-aware annotations required")
    new_output(output)
    results = []
    for item in package["objects"]:
        if item.get("annotation_use") != "search_region_only":
            continue
        gray = load_image(item["source"])
        path = annotations.parent / item["region_mask"]
        if sha256(path) != item["region_mask_sha256"]:
            raise ValueError("Region mask changed")
        region = cv2.imread(str(path), 0)
        if region is None or region.shape != gray.shape or not region.any():
            raise ValueError("Invalid coarse region")
        y, x = np.nonzero(region)
        # Fixed margin allows approximate human marks to miss a wall slightly.
        margin = 16
        x0, y0 = max(0, int(x.min())-margin), max(0, int(y.min())-margin)
        x1, y1 = min(gray.shape[1], int(x.max())+margin+1), min(gray.shape[0], int(y.max())+margin+1)
        comparisons = []
        for name, image in [("full", gray), ("coarse_crop", gray[y0:y1, x0:x1])]:
            result = detect_channel_region([image], ChannelRegionConfig())
            comparisons.append(dict(view=name, status=result.status, confidence=result.confidence,
                                    reason=result.reason, wall_lines=result.wall_lines,
                                    coordinate_system="normalized_within_view"))
            if result.line_overlay is not None:
                cv2.imwrite(str(output / f"{item['id']}_{name}.png"), result.line_overlay)
        results.append(dict(id=item["id"], crop_xyxy=[x0,y0,x1,y1], comparisons=comparisons))
    report = dict(annotation_sha256=sha256(annotations), results=results,
                  single_frame_only=True, independent_accuracy_evaluated=False,
                  pixel_supervision_allowed=False, control_authorized=False)
    write_json(output / "results.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.annotations, args.output)
