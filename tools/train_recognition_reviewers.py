"""Fit source-bound private CNN/DINO reviewers and export an executable feedback bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.learned_phase import context_mlp_to_cnn, native_context_features
from backend.vision.model_bundle import DinoEncoder, load_reviewed_bundle
from backend.vision.model_review import ENDPOINT_CONTEXT_LAYOUT, dino_candidate_crops, dino_candidate_features
from backend.vision.recognition_preprocess import training_case, reference_weight
from tools.train_reviewed_endpoint import train as train_endpoint


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def load_cases(rows: list[dict]) -> list[dict]:
    cases = []
    for row in rows:
        row = dict(row)
        if sha(Path(row["source"])) != row["source_sha256"]:
            raise ValueError("Training original changed")
        if row.get('negative_ranges') and row.get('negative_ranges_reviewed') is not True:
            row['withheld_negative_ranges'] = row['negative_ranges']
            if row.get('annotation_exhaustive') is True:
                row['noncomplete_ranges'] = row['negative_ranges']
            row['negative_ranges'] = []
        cases.append(training_case(row))
    return cases


def cnn_targets(case: dict) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(case["view"].shape[1])
    labels = np.zeros(len(x), np.float32)
    weights = np.zeros(len(x), np.float32)
    ordered = sorted(case["references"])
    uncertainty = case.get('endpoint_uncertainty_px', 0.)
    for left, right in ordered:
        # References are subpixel outer endpoints, while the CNN predicts
        # sensor-column occupancy. Hard centre labels systematically shorten
        # a fractional interval by up to one pixel across its two ends.
        occupancy = np.clip(np.minimum(x+.5, right)-np.maximum(x-.5, left), 0., 1.)
        labels = np.maximum(labels, occupancy.astype(np.float32))
        weights[(x >= left - 5) & (x <= right + 5)] = 1
        weights[(abs(x - left) < 3) | (abs(x - right) < 3)] = 2
    for (_, right), (left, _) in zip(ordered, ordered[1:]):
        weights[(x > right + uncertainty + 2) & (x < left - uncertainty - 2)] = 1
    for left, right in case.get("negative_ranges", []) if case.get('negative_ranges_reviewed') is True else []:
        weights[(x >= left) & (x <= right)] = 1
    for left, right in case.get("training_excluded_ranges", case.get("ignored_ranges", [])):
        weights[(x >= left - 3) & (x <= right + 3)] = 0
    if uncertainty:
        for left, right in ordered:
            weights[(abs(x - left) <= uncertainty) | (abs(x - right) <= uncertainty)] = 0
    return labels, weights * reference_weight(case)


def fit_native_cnn(cases: list[dict], output: Path, epochs: int) -> dict:
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(20261114)
    features, targets, weights = [], [], []
    for case in cases:
        target, weight = cnn_targets(case)
        for start, stop in training_crops(case):
            keep = weight[start:stop] > 0
            features.append(native_context_features(case["view"][:, start:stop])[keep])
            targets.append(target[start:stop][keep])
            weights.append(weight[start:stop][keep])
    x = torch.from_numpy(np.vstack(features))
    y = torch.from_numpy(np.concatenate(targets))[:, None]
    weight = torch.from_numpy(np.concatenate(weights))[:, None]
    if not len(y) or not 0 < y.sum() < len(y):
        raise ValueError("CNN fitting requires complete-body and known carrier supervision")
    network = torch.nn.Sequential(
        torch.nn.Linear(84, 48), torch.nn.Tanh(), torch.nn.Linear(48, 24), torch.nn.Tanh(), torch.nn.Linear(24, 1)
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=0.008, weight_decay=0.001)
    losses = []
    for _ in range(epochs):
        error = torch.nn.functional.binary_cross_entropy_with_logits(network(x), y, reduction="none")
        loss = (error * weight).sum() / weight.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    supported_lengths = [(b - a) / (case["view"].shape[0] - 1) for case in cases for a, b in case["references"]]
    maximum_length = max(6.0, 1.25 * max(supported_lengths))
    if maximum_length > 32:
        raise ValueError("Training length exceeds the supported private CNN range")
    checkpoint = dict(
        schema="rough-phase-cnn-v1",
        architecture="native_context_cnn_v1",
        training_method="current_chip_review_adaptation",
        production_authorized=False,
        photometric_gain=1.0,
        threshold=0.5,
        maximum_length_channels=maximum_length,
        state_dict=context_mlp_to_cnn(network.state_dict()),
        epochs=epochs,
        training_image_sha256=[case["source_sha256"] for case in cases],
        input_preprocessing=cases[0].get('input_preprocessing', {}),
    )
    torch.save(checkpoint, output)
    return dict(loss_history=losses, supervised_columns=len(y), maximum_length_channels=maximum_length)


def training_crops(case: dict) -> list[tuple[int, int]]:
    """Retain occupancy at genuine sensor cut edges, without invented endcaps."""
    width = case["view"].shape[1]
    cuts = {(0, width)}
    for left, right in case["references"]:
        margin = max(4., 0.15 * (right - left))
        cuts.update(((int(left + margin), width), (0, int(right - margin))))
    return sorted((start, stop) for start, stop in cuts if stop - start >= 32)


def truncated_review_examples(case: dict):
    """Actual cropped bodies teach DINO to reject fabricated edge crossings."""
    width = case["view"].shape[1]
    for left, right in case["references"]:
        length = right - left
        margin = max(4., 0.15 * length, case.get('endpoint_uncertainty_px', 0.) + 3.)
        start, stop = int(left + margin), int(right - margin)
        if width - start >= 32:
            # The body really continues into the left sensor boundary. Its
            # positive phase does not make a proposed inner box complete.
            for trim in (1., max(3., 0.1 * length)):
                if trim < right - start < width - start - 1:
                    yield case["view"][:, start:], dict(
                        interval=[trim, right - start], phase=1, extent=0, kind="cut_left_endcap")
        if stop >= 32:
            for trim in (1., max(3., 0.1 * length)):
                if 0 < left < stop - trim:
                    yield case["view"][:, :stop], dict(
                        interval=[left, stop - trim], phase=1, extent=0, kind="cut_right_endcap")


def review_regions(case: dict) -> list[dict]:
    regions = []
    width = case["view"].shape[1]
    ordered = sorted(case["references"])
    uncertainty = case.get('endpoint_uncertainty_px', 0.)
    for left, right in ordered:
        length = right - left
        regions.append(dict(interval=[left, right], phase=1,
            extent=-1 if uncertainty else 1, kind="complete_reference"))
        for a, b in ((left - 2, right - 2), (left + 2, right + 2), (left - 2, right + 2)):
            if 0 < a < b < width - 1:
                regions.append(dict(interval=[a, b], phase=1,
                    extent=-1 if uncertainty else 1, kind="annotation_jitter"))
        for a, b in (
            (left + max(4., 0.1 * length), right),
            (left, right - max(4., 0.1 * length)),
            (left + 0.22 * length, right),
            (left, right - 0.22 * length),
            (left + 0.2 * length, right - 0.2 * length),
        ):
            if 0 < a < b < width - 1:
                regions.append(dict(interval=[a, b], phase=1,
                    extent=0 if max(abs(a-left), abs(b-right)) > uncertainty else -1,
                    kind="incomplete_extent"))
        # Phase agreement alone cannot distinguish a full body from a box that
        # adds carrier fluid. Teach both signs of endpoint error explicitly.
        for margin in (max(4., 0.1 * length), 0.22 * length):
            for a, b in ((left - margin, right), (left, right + margin),
                         (left - margin, right + margin)):
                if 0 < a < b < width - 1:
                    regions.append(dict(interval=[a, b], phase=1,
                        extent=0 if margin > uncertainty else -1, kind="excessive_extent"))
    for (left, right), (next_left, next_right) in zip(ordered, ordered[1:]):
        if next_left - right > 10 + 2 * uncertainty:
            regions.append(dict(interval=[right + uncertainty + 3, next_left - uncertainty - 3],
                phase=0, extent=0, kind="carrier_gap"))
        regions.append(dict(interval=[left, next_right], phase=1, extent=0, kind="merged_objects"))
    known_carrier = case.get('negative_ranges', []) if case.get('negative_ranges_reviewed') is True else []
    noncomplete = case.get('noncomplete_ranges', []) if case.get('annotation_exhaustive') is True else []
    for ranges, phase, kind in ((known_carrier, 0, 'reviewed_negative'),
                                (noncomplete, -1, 'reviewed_noncomplete')):
        for left, right in ranges:
            channel = case["view"].shape[0] - 1
            for length in (channel, 2 * channel, 4 * channel):
                if length >= right - left:
                    continue
                count = max(3, int((right - left) / length))
                for center in np.linspace(left + length / 2, right - length / 2, count):
                    if 0 < center - length / 2 < center + length / 2 < width - 1:
                        regions.append(dict(interval=[center - length / 2, center + length / 2],
                                            phase=phase, extent=0, kind=kind))
    excluded = case.get("training_excluded_ranges", case.get("ignored_ranges", []))
    return [
        row
        for row in regions
        if row["extent"] == 1 or not any(min(row["interval"][1], b) > max(row["interval"][0], a) for a, b in excluded)
    ]


def fit_review_heads(features: np.ndarray, regions: list[dict]):
    """Unknown phase still supervises completeness when its absence was reviewed."""
    x = np.asarray(features)
    weights = np.asarray([row.get('weight', 1.) for row in regions], dtype=float)
    if not np.isfinite(weights).all() or np.any(weights <= 0) or np.any(weights > 1):
        raise ValueError('Finite positive reference weights at most one required')
    heads, accuracies = [], {}
    for task in ('phase', 'extent'):
        target = np.asarray([row[task] for row in regions])
        task_weights = np.asarray([row.get(task+'_weight', weight)
            for row, weight in zip(regions, weights)], dtype=float)
        if (not np.isfinite(task_weights).all() or np.any(task_weights < 0)
                or np.any(task_weights > 1)):
            raise ValueError('Finite task-specific reference weights in [0, 1] required')
        known = (target >= 0) & (task_weights > 0)
        if len(np.unique(target[known])) != 2:
            raise ValueError(f'DINO {task} requires positive and negative references')
        head = LogisticRegression(C=10., class_weight='balanced', max_iter=2000, random_state=20261114)
        head.fit(x[known], target[known], sample_weight=task_weights[known])
        heads.append(head)
        accuracies[task] = float(head.score(x[known], target[known]))
    return heads, accuracies


def fit_dino(cases: list[dict], encoder: DinoEncoder, backbone_hash: str, output: Path) -> dict:
    features, regions = [], []
    layout = ENDPOINT_CONTEXT_LAYOUT
    for index, case in enumerate(cases):
        extent_weight = 0. if case.get('endpoint_uncertainty_px', 0.) else reference_weight(case)
        proposals = review_regions(case)
        if not proposals:
            continue
        images = dino_candidate_crops(case["view"], [r["interval"] for r in proposals], layout)
        features.extend(dino_candidate_features(encoder.encode_many(images), len(proposals), layout,
                                                gray=case['view'], intervals=[r['interval'] for r in proposals]))
        regions.extend(dict(row, source_sha256=case["source_sha256"],
            weight=reference_weight(case), extent_weight=extent_weight) for row in proposals)
        for view, row in truncated_review_examples(case):
            crops = dino_candidate_crops(view, [row["interval"]], layout)
            features.extend(dino_candidate_features(encoder.encode_many(crops), 1, layout,
                                                    gray=view, intervals=[row['interval']]))
            regions.append(dict(row, source_sha256=case["source_sha256"], genuine_sensor_crop=True,
                weight=reference_weight(case), extent_weight=extent_weight))
        print(json.dumps(dict(event="dino_training", image=index + 1, total=len(cases))), flush=True)
    x = np.asarray(features)
    heads, accuracies = fit_review_heads(x, regions)
    np.savez_compressed(
        output.parent / "dino_training_features.npz",
        features=x,
        phase_labels=[r["phase"] for r in regions],
        extent_labels=[r["extent"] for r in regions],
    )
    metadata = dict(
        backbone_sha256=backbone_hash,
        production_authorized=False,
        feature_layout=layout,
        review_task="phase_and_extent",
        encoder_image_size=encoder.image_size,
        training_image_sha256=[case["source_sha256"] for case in cases],
        input_preprocessing=cases[0].get('input_preprocessing', {}),
    )
    np.savez_compressed(
        output,
        coef=np.vstack([head.coef_ for head in heads]),
        intercept=np.concatenate([head.intercept_ for head in heads]),
        classes=[0, 1],
        metadata=json.dumps(metadata),
    )
    return dict(regions=regions, training_accuracy=accuracies)


def train(
    manifest: Path,
    parent_bundle: Path,
    output: Path,
    *,
    epochs: int = 140,
    image_size: int = 112,
    reuse_cnn: bool = False,
    endpoint_search_fraction: float = 0.0,
    approximate_weight: float = 0.,
) -> dict:
    if type(epochs) is not int or not 1 <= epochs <= 2000:
        raise ValueError("Positive bounded CNN training epochs required")
    from backend.vision.recognition_feedback import RecognitionFeedbackPolicy
    RecognitionFeedbackPolicy(endpoint_search_fraction=endpoint_search_fraction)
    rows = read(manifest)
    if not rows or len({r["source_sha256"] for r in rows}) != len(rows):
        raise ValueError("Distinct source-bound training images required")
    conventions = {json.dumps(r.get('input_preprocessing', {}), sort_keys=True) for r in rows}
    if len(conventions) != 1:
        raise ValueError('One model input convention per training bundle required')
    preprocessing = rows[0].get('input_preprocessing', {})
    parent, sources = load_reviewed_bundle(parent_bundle)
    cases = load_cases(rows)
    del parent
    bundle = read(parent_bundle)
    if reuse_cnn and bundle.get('input_preprocessing', {}) != preprocessing:
        raise ValueError('Reused CNN and training input conventions differ')
    backbone = Path(bundle["components"]["dino_backbone"]["path"])
    import torch
    training_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    encoder = DinoEncoder(backbone, image_size=image_size, device=training_device)
    code = [Path(__file__), Path(__file__).with_name("train_reviewed_endpoint.py")]
    code += [
        Path(__file__).parents[1] / "backend/vision" / name
        for name in (
            "model_review.py",
            "model_bundle.py",
            "recognition_feedback.py",
            "learned_phase.py",
            "reference_endpoints.py",
            "review_coordinates.py",
            "recognition_preprocess.py",
        )
    ]
    output.mkdir(parents=True, exist_ok=False)
    protocol = dict(
        training_manifest=str(manifest),
        manifest_sha256=sha(manifest),
        parent_sources=sources,
        epochs=epochs,
        seed=20261114,
        dino_input_size=image_size,
        dino_training_device=training_device,
        annotation_policy='phase/extent classification keeps distinct supervision from endpoint regression',
        approximate_endpoint_reference_weight=approximate_weight,
        hardware_operations=0,
        code_sha256={str(p): sha(p) for p in code},
        physical_size_validated=False,
        background_semantics='only negative_ranges_reviewed=true supplies known carrier labels',
        withheld_background_frames=sum(bool(c.get('withheld_negative_ranges')) for c in cases),
    )
    write(output / "protocol.json", protocol)
    effective_manifest = output/'effective_training_references.json'
    write(effective_manifest, [{k:v for k,v in case.items() if k != 'view'} for case in cases])
    protocol['effective_manifest_sha256'] = sha(effective_manifest)
    write(output/'protocol.json', protocol)
    frozen = output / "frozen_source"
    frozen.mkdir()
    for path in code:
        (frozen / path.name).write_bytes(path.read_bytes())
    if reuse_cnn:
        source = Path(bundle["components"]["cnn_model"]["path"])
        (output / "cnn.pt").write_bytes(source.read_bytes())
        write(output / "cnn_training.json", dict(reused=True, source=str(source), source_sha256=sha(source)))
    else:
        write(output / "cnn_training.json", fit_native_cnn(cases, output / "cnn.pt", epochs))
    write(
        output / "dino_training.json",
        fit_dino(cases, encoder, sha(backbone / "model.safetensors"), output / "dino_head.npz"),
    )
    train_endpoint(effective_manifest, parent_bundle, output / "endpoint", approximate_weight=approximate_weight)
    bundle = read(output / "endpoint/bundle.json")
    # A source-view adapter belongs to the old imaging profile. Fresh weights
    # learn the convention declared by their own training manifest.
    bundle.pop('source_view_transform',None)
    for name, path in (("cnn_model", output / "cnn.pt"), ("dino_head", output / "dino_head.npz")):
        bundle["components"][name] = dict(path=str(path.resolve()), sha256=sha(path))
    bundle.update(
        dino_input_size=image_size,
        inference_device="auto",
        measurement_coordinates="source_channel_metric",
        input_preprocessing=preprocessing,
        feedback=dict(cnn_thresholds=[0.3, 0.7], minimum_phase_score=0.5, maximum_candidates=32,
                      weak_extent_recovery=False, endpoint_search_fraction=endpoint_search_fraction),
    )
    write(output / "bundle.json", bundle)
    if (
        sha(manifest) != protocol["manifest_sha256"]
        or sha(effective_manifest) != protocol['effective_manifest_sha256']
        or any(sha(Path(p)) != h for p, h in sources.items())
        or protocol["code_sha256"] != {str(p): sha(p) for p in code}
    ):
        raise ValueError("Training source or implementation changed")
    result = dict(
        completed=True,
        training_images=len(rows),
        hardware_operations=0,
        model_bundle=str(output / "bundle.json"),
        physical_size_validated=False,
    )
    write(output / "completion.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--parent-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=140)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument('--endpoint-search-fraction', type=float, default=0.,
                        help='Opt-in bounded endpoint search, in channel widths; validate accuracy and latency')
    parser.add_argument(
        "--reuse-cnn", action="store_true", help="Keep a previously validated private CNN while fitting other reviewers"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            train(
                args.manifest,
                args.parent_bundle,
                args.output,
                epochs=args.epochs,
                image_size=args.image_size,
                reuse_cnn=args.reuse_cnn,
                endpoint_search_fraction=args.endpoint_search_fraction,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
