"""Fit array-only endpoint weights from source-bound, explicitly reviewed images."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.reference_endpoints import endpoint_context_features, ReferenceEndpointModel
from backend.vision.recognition_preprocess import endpoint_reference_weight, training_case


def train(manifest: Path, parent_bundle: Path, output: Path, *, approximate_weight: float = 0.) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if len({r["source_sha256"] for r in rows}) != len(rows) or not rows:
        raise ValueError("distinct source-bound reviewed images required")
    rows = [row for row in rows if endpoint_reference_weight(row, approximate_weight) > 0.]
    parent = json.loads(parent_bundle.read_text(encoding="utf-8"))
    directions = {r.get("flow_direction", parent.get("flow_direction")) for r in rows}
    if len(directions) != 1 or not directions.issubset({"left_to_right", "right_to_left"}):
        raise ValueError("training references require one consistent flow direction")
    flow_direction = next(iter(directions))
    xs = []
    ys = []
    weights = []
    for row in rows:
        source = Path(row["source"])
        if hashlib.sha256(source.read_bytes()).hexdigest() != row["source_sha256"]:
            raise ValueError("training source changed")
        case = training_case(row)
        image = case["view"]
        # Crops come from real sensor pixels. Bodies cut by a crop retain
        # occupancy to the edge and do not acquire a fabricated endcap.
        cuts = [(0, image.shape[1])]
        for a, b in case["references"]:
            cuts += [
                (max(0, int(a) - 3), min(image.shape[1], int(b) + 4)),
                (max(0, int(a) + 10), min(image.shape[1], int(b) + 20)),
                (max(0, int(a) - 20), min(image.shape[1], int(b) - 10)),
            ]
        for start, stop in cuts:
            if stop - start < 32:
                continue
            view = image[:, start:stop]
            x = np.arange(start, stop)
            target = np.zeros((len(x), 3))
            keep = np.zeros(len(x), bool)
            for a, b in case["references"]:
                target[:, 0] = np.maximum(target[:, 0], ((x >= a) & (x <= b)).astype(float))
                target[:, 1] = np.maximum(target[:, 1], np.exp(-0.5 * ((x - a) / 2.5) ** 2))
                target[:, 2] = np.maximum(target[:, 2], np.exp(-0.5 * ((x - b) / 2.5) ** 2))
                keep |= (x >= a - 18) & (x <= b + 18)
            for a, b in case.get("negative_ranges", []) if case.get("negative_ranges_reviewed") is True else []:
                keep |= (x >= a) & (x <= b)
            for a, b in case.get("training_excluded_ranges", case.get("ignored_ranges", [])):
                keep[(x >= a - 3) & (x <= b + 3)] = False
            uncertainty = case.get('endpoint_uncertainty_px', 0.)
            if uncertainty:
                for a, b in case['references']:
                    keep[(abs(x-a) <= uncertainty) | (abs(x-b) <= uncertainty)] = False
            if not keep.any():
                continue
            for blur in [0.0, 0.65]:
                altered = cv2.GaussianBlur(view, (0, 0), blur) if blur else view
                xs.append(endpoint_context_features(altered)[keep])
                ys.append(target[keep])
                weights.append(np.full(int(keep.sum()), endpoint_reference_weight(case, approximate_weight)))
    if not xs:
        raise ValueError("no reviewed training columns")
    # Bound artifact size and inference work as well as the tree depth.
    features, targets = np.vstack(xs), np.vstack(ys)
    rng = np.random.default_rng(20261113)
    chosen = rng.choice(len(features), min(60000, len(features)), replace=False)
    forest = ExtraTreesRegressor(
        n_estimators=160,
        max_depth=18,
        max_leaf_nodes=1024,
        min_samples_leaf=3,
        max_features=0.7,
        random_state=20261113,
        n_jobs=4,
    ).fit(features[chosen], targets[chosen], sample_weight=np.concatenate(weights)[chosen])
    arrays = {key: [] for key in ["left", "right", "feature", "threshold", "values"]}
    roots = []
    offset = 0
    for estimator in forest.estimators_:
        t = estimator.tree_
        roots.append(offset)
        for key, value in [
            ("left", np.where(t.children_left < 0, -1, t.children_left + offset)),
            ("right", np.where(t.children_right < 0, -1, t.children_right + offset)),
            ("feature", t.feature),
            ("threshold", t.threshold),
            ("values", t.value[:, :, 0]),
        ]:
            arrays[key].append(value)
        offset += t.node_count
    metadata = dict(
        schema="reference-endpoint-forest-v1",
        control_authorized=False,
        feature_kind="raw",
        threshold=0.5,
        radius_fraction=0.8,
        move_penalty=0.0,
        head_scale=[1.0, 1.0, 1.0],
        flow_direction=flow_direction,
        training_image_sha256=[r["source_sha256"] for r in rows],
        training_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        training_method="reviewed complete outer endpoints; genuine sensor crops and blur augmentation",
        uncertain_endpoint_columns_withheld=True,
        approximate_reference_weight=approximate_weight,
        annotation_kind=sorted({r.get("annotation_source", "unspecified") for r in rows}),
        input_preprocessing=rows[0].get("input_preprocessing", {}),
        physical_accuracy_validated=False,
    )
    path = output / "endpoint_model.npz"
    np.savez_compressed(
        path,
        metadata=json.dumps(metadata),
        roots=np.asarray(roots),
        **{k: np.concatenate(v) for k, v in arrays.items()},
    )
    ReferenceEndpointModel(path)
    bundle = parent
    bundle.pop("source_view_transform", None)
    bundle["flow_direction"] = flow_direction
    bundle["components"]["endpoint_model"] = dict(
        path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )
    (output / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    result = dict(
        training_images=len(rows),
        trees=160,
        training_columns=len(chosen),
        weights_sha256=bundle["components"]["endpoint_model"]["sha256"],
        hardware_operations=0,
    )
    (output / "training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--parent-bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(train(a.manifest, a.parent_bundle, a.output)), flush=True)


if __name__ == "__main__":
    main()
