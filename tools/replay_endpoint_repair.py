"""Run the reviewed endpoint model on an original image and explicit walls."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.reference_endpoints import ReferenceEndpointModel
from backend.vision.review_coordinates import bounded_channel_view


def load_reviewed_bundle(path: Path):
    from backend.vision.model_bundle import load_reviewed_bundle as load

    return load(path)


def replay_image(model_path: Path | None, image_path: Path, walls_path: Path, output: Path,
                 flow_direction: str, artifact_mask_path: Path | None = None,
                 review_bundle_path: Path | None = None) -> dict:
    if flow_direction not in ("right_to_left", "left_to_right"):
        raise ValueError("Explicit image flow direction required")
    if output.exists():
        raise ValueError("Output already exists")
    if (model_path is None) == (review_bundle_path is None):
        raise ValueError("Select one endpoint model or a reviewed model bundle")
    sources = [image_path, walls_path, Path(__file__)]
    if model_path is not None:
        sources.append(model_path)
    if artifact_mask_path is not None:
        sources.append(artifact_mask_path)
    identity = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    raw = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        raise ValueError("Original grayscale image could not be read")
    walls = json.loads(walls_path.read_text(encoding="utf-8"))
    if isinstance(walls, dict):
        walls = walls["walls"]
    view, transform, quad = bounded_channel_view(raw, walls)
    if review_bundle_path is not None:
        model, model_sources = load_reviewed_bundle(review_bundle_path)
        identity.update(model_sources)
    else:
        model = ReferenceEndpointModel(model_path)
    if model.metadata.get("flow_direction", flow_direction) != flow_direction:
        raise ValueError("Model and current flow direction differ")
    ignored = []
    if artifact_mask_path is not None:
        mask = cv2.imread(str(artifact_mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != raw.shape:
            raise ValueError("Artifact mask must use the original sensor coordinates")
        mapped = cv2.warpPerspective(mask, transform, (view.shape[1], view.shape[0]), flags=cv2.INTER_NEAREST)
        columns = np.any(mapped > 0, axis=0)
        changes = np.diff(np.r_[False, columns, False].astype(np.int8))
        ignored = [[float(start), float(stop)] for start, stop in
                   zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))]
    result = model.predict(view, ignored_ranges=ignored)
    for pair in result["intervals"]:
        if flow_direction == "right_to_left":
            leading, trailing = pair
        else:
            trailing, leading = pair
        result.setdefault("oriented_endpoints", []).append(dict(leading_px=leading, trailing_px=trailing))
    result.update(source_sha256=identity, source_to_view=transform.tolist(), source_quad=quad.tolist(),
                  source_shape=list(raw.shape), view_shape=list(view.shape), flow_direction=flow_direction,
                  fixed_artifact_ranges=ignored, real_hardware_operations=0)
    if any(hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest for path, digest in identity.items()):
        raise ValueError("Source changed during endpoint replay")
    output.mkdir(parents=True, exist_ok=False)
    display = cv2.normalize(view, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    overlay = cv2.cvtColor(display, cv2.COLOR_GRAY2BGR)
    for left, right in result["intervals"]:
        for x in (left, right):
            cv2.line(overlay, (round(x), 0), (round(x), view.shape[0] - 1), (0, 210, 255), 1)
    if not cv2.imwrite(str(output / "endpoint_candidates.png"), overlay):
        raise OSError("Endpoint overlay could not be written")
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--model", type=Path)
    models.add_argument("--model-bundle", type=Path)
    for argument in ("image", "walls", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--flow-direction", choices=("right_to_left", "left_to_right"), required=True)
    parser.add_argument("--artifact-mask", type=Path)
    args = parser.parse_args()
    result = replay_image(args.model, args.image, args.walls, args.output, args.flow_direction, args.artifact_mask,
                          review_bundle_path=args.model_bundle)
    print(json.dumps(result, ensure_ascii=False))
