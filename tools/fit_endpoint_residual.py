"""Fit a bounded local endpoint residual from original reviewed sensor columns."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.reference_endpoints import ReferenceEndpointModel, endpoint_context_features
from backend.vision.recognition_preprocess import endpoint_reference_weight, training_case


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def samples(view: np.ndarray, references: list, side: int):
    features = endpoint_context_features(view)
    span = view.shape[0] - 1
    xs, ys = [], []
    for pair in references:
        endpoint = pair[side]
        if not 0 < pair[0] < pair[1] < view.shape[1] - 1:
            raise ValueError("Local correction needs two complete reviewed endpoints")
        for offset in np.linspace(-0.25 * span, 0.25 * span, 13):
            position = endpoint + offset
            if not 1 <= position < view.shape[1] - 2:
                continue
            left = int(position)
            fraction = position - left
            xs.append(features[left] * (1 - fraction) + features[left + 1] * fraction)
            # The runtime clips the local predictor to .8 then applies .375
            # channel widths. No correction can exceed .3 channel widths.
            ys.append(-offset / (0.375 * span))
    return np.asarray(xs), np.asarray(ys)


def fit_local_mlp(cases: list[dict], *, approximate_weight: float = 0.) -> tuple[dict, dict]:
    """Select epochs using original-image folds before fitting all references."""
    import torch

    endpoint_reference_weight({}, approximate_weight)
    torch.set_num_threads(2)
    withheld = [case['source_sha256'] for case in cases if case.get('endpoint_uncertainty_px', 0.) > 0]
    cases = [case for case in cases if not case.get('endpoint_uncertainty_px', 0.)
             and endpoint_reference_weight(case, approximate_weight) > 0.]
    chunks, targets, weights, groups = [], [], [], []
    for index, case in enumerate(cases):
        quality_weight = endpoint_reference_weight(case, approximate_weight)
        for side in (0, 1):
            features, labels = samples(case["view"], case["references"], side)
            if not len(labels):
                continue
            target = np.zeros((len(labels), 2), np.float32)
            weight = np.zeros_like(target)
            target[:, side] = labels
            weight[:, side] = quality_weight / len(labels)
            chunks.append(features)
            targets.append(target)
            weights.append(weight)
            groups.extend([index % 5] * len(labels))
    if not chunks or len(set(groups)) < 5:
        raise ValueError("Five original-image folds with complete endpoint supervision required")
    features = torch.from_numpy(np.vstack(chunks).astype(np.float32))
    targets = torch.from_numpy(np.vstack(targets))
    weights = torch.from_numpy(np.vstack(weights))
    groups = np.asarray(groups)

    def network(seed):
        torch.manual_seed(seed)
        return torch.nn.Sequential(torch.nn.Linear(204, 48), torch.nn.Tanh(), torch.nn.Linear(48, 2))

    def train_step(model, optimizer, keep):
        loss = torch.nn.functional.smooth_l1_loss(model(features[keep]), targets[keep], reduction="none", beta=0.2)
        loss = (loss * weights[keep]).sum() / weights[keep].sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    curves = []
    for fold in range(5):
        model = network(20261114 + fold)
        train = groups != fold
        valid = ~train
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.02)
        curve = []
        for epoch in range(240):
            train_step(model, optimizer, train)
            if epoch % 10 == 9:
                with torch.inference_mode():
                    error = (model(features[valid]).clamp(-0.8, 0.8) - targets[valid]) ** 2
                    curve.append(float((error * weights[valid]).sum() / weights[valid].sum()))
        curves.append(curve)
    average = np.mean(curves, axis=0)
    epochs = (int(np.argmin(average)) + 1) * 10
    model = network(20261114)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.02)
    for _ in range(epochs):
        train_step(model, optimizer, np.ones(len(groups), bool))
    state = model.state_dict()
    arrays = dict(
        local_hidden_coef=state["0.weight"].numpy(),
        local_hidden_intercept=state["0.bias"].numpy(),
        local_coef=state["2.weight"].numpy().T,
        local_intercept=state["2.bias"].numpy(),
    )
    diagnostics = dict(
        architecture="context_mlp_v1",
        selected_epochs=epochs,
        source_group_cv_mse=float(average.min()),
        source_fold_curves=curves,
        training_originals=len(cases),
        withheld_uncertain_originals=withheld,
        approximate_reference_weight=approximate_weight,
        cv_scope="local simulated endpoint offsets on original-image held-out training folds",
    )
    return arrays, diagnostics


def fit(manifest: Path, bundle_path: Path, output: Path, *, architecture: str = "linear") -> dict:
    if architecture not in ("linear", "context_mlp_v1"):
        raise ValueError("Supported endpoint residual architecture required")
    rows = json.loads(manifest.read_text(encoding="utf-8"))
    if len(rows) < 5 or len({r["source_sha256"] for r in rows}) != len(rows):
        raise ValueError("Five distinct source images required")
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    endpoint_path = Path(bundle["components"]["endpoint_model"]["path"])
    bindings = {
        str(p): sha(p)
        for p in (
            manifest,
            bundle_path,
            endpoint_path,
            Path(__file__),
            Path(__file__).parents[1] / "backend/vision/reference_endpoints.py",
            Path(__file__).parents[1] / "backend/vision/recognition_preprocess.py",
            Path(__file__).parents[1] / "backend/vision/review_coordinates.py",
        )
    }
    if sha(endpoint_path) != bundle["components"]["endpoint_model"]["sha256"]:
        raise ValueError("Parent endpoint model changed")
    cases = []
    for row in rows:
        if sha(Path(row["source"])) != row["source_sha256"]:
            raise ValueError("Training original changed")
        bindings[row["source"]] = row["source_sha256"]
        if row.get("input_preprocessing", {}) != bundle.get("input_preprocessing", {}):
            raise ValueError("Endpoint residual training and model input conventions differ")
        case = training_case(row)
        cases.append((case, case['view']))
    withheld = [row['source_sha256'] for row, _ in cases if row.get('endpoint_uncertainty_px', 0.) > 0]
    cases = [(row, view) for row, view in cases if not row.get('endpoint_uncertainty_px', 0.)
             and endpoint_reference_weight(row) > 0.]
    if len(cases) < 5:
        raise ValueError('Five distinct source images with point endpoint supervision required')
    coefficients, intercepts, diagnostics = [], [], []
    for side in (0, 1):
        chunks, targets, groups, weights = [], [], [], []
        for index, (row, view) in enumerate(cases):
            x, y = samples(view, row["references"], side)
            if not len(y):
                continue
            chunks.append(x)
            targets.append(y)
            groups.extend([index % 5] * len(y))
            weights.extend([endpoint_reference_weight(row) / len(y)] * len(y))
        x, y, groups, weights = np.vstack(chunks), np.concatenate(targets), np.asarray(groups), np.asarray(weights)
        errors = []
        for alpha in (0.001, 0.01, 0.1, 1.0, 10.0):
            predictions = np.zeros(len(y))
            for fold in range(5):
                train = groups != fold
                if not train.any() or train.all():
                    raise ValueError("At least five annotated source groups required")
                model = Ridge(alpha=alpha).fit(x[train], y[train], sample_weight=weights[train])
                predictions[~train] = np.clip(model.predict(x[~train]), -0.8, 0.8)
            errors.append((float(np.average((predictions - y) ** 2, weights=weights)), alpha))
        error, alpha = min(errors)
        model = Ridge(alpha=alpha).fit(x, y, sample_weight=weights)
        coefficients.append(model.coef_)
        intercepts.append(float(model.intercept_))
        diagnostics.append(
            dict(
                side=side,
                alpha=alpha,
                source_group_cv_mse=error,
                zero_correction_mse=float(np.average(y * y, weights=weights)),
                samples=len(y),
                cv_scope="simulated local offsets on source-held-out training images",
            )
        )
    with np.load(endpoint_path, allow_pickle=False) as archive:
        arrays = {key: np.array(archive[key]) for key in archive.files if key != "metadata"}
        metadata = json.loads(str(archive["metadata"].item()))
    metadata["local_correction"] = dict(
        feature_kind="raw", strength=0.375, training_manifest_sha256=sha(manifest), maximum_shift_channel_widths=0.3
    )
    metadata["training_image_sha256"] = sorted(
        set(metadata.get("training_image_sha256", [])) | {row["source_sha256"] for row, _ in cases}
    )
    arrays.update(local_coef=np.asarray(coefficients).T, local_intercept=np.asarray(intercepts))
    if architecture == "context_mlp_v1":
        training = [dict(row, view=view) for row, view in cases]
        learned, diagnostics = fit_local_mlp(training)
        arrays.update(learned)
        metadata["local_correction"]["architecture"] = architecture
    output.mkdir(parents=True, exist_ok=False)
    path = output / "endpoint_model.npz"
    np.savez_compressed(path, metadata=json.dumps(metadata), **arrays)
    ReferenceEndpointModel(path)
    bundle["components"]["endpoint_model"] = dict(path=str(path.resolve()), sha256=sha(path))
    (output / "bundle.json").write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    result = dict(
        manifest=str(manifest),
        manifest_sha256=sha(manifest),
        parent_bundle=str(bundle_path),
        parent_bundle_sha256=sha(bundle_path),
        parent_endpoint_sha256=sha(endpoint_path),
        source_sha256=bindings,
        diagnostics=diagnostics,
        withheld_uncertain_originals=withheld,
        hardware_operations=0,
        physical_size_validated=False,
    )
    if any(sha(Path(path)) != expected for path, expected in bindings.items()):
        raise ValueError("Source changed during endpoint residual fitting")
    (output / "training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--architecture", choices=("linear", "context_mlp_v1"), default="linear")
    args = parser.parse_args()
    print(json.dumps(fit(args.manifest, args.bundle, args.output, architecture=args.architecture)))


if __name__ == "__main__":
    main()
