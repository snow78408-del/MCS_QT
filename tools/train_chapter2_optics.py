"""Train the existing YOLO, phase CNN and endpoint MLP on source-reviewed frames."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from backend.vision.default_recognition import _sha
from backend.vision.learned_phase import CONTEXT_OFFSETS, context_mlp_to_cnn, native_context_features
from backend.vision.recognition_preprocess import model_view
from backend.vision.yolo_recognition import axial_yolo_image
from tools.benchmark_chapter2_recognition import archive_frame, read, write
from tools.fit_endpoint_residual import samples


FIT = ("20261026", "20261105", "20261112", "20261117", "20261118", "20261120")
VALID = "20261126"
HOLD = ("20261119", "20261127")
PREPROCESS = dict(channel_span_px=31, row_center=True)
SEED = 20261202


def scope(row):
    ranges = [*row["ignored_ranges"], *row["scoring_excluded_ranges"]]
    return [("complete", a, b) for a, b in row["references"]], ranges


def rows_for_study(args, base):
    known = read(args.archive / "known.json")
    fresh = read(args.labels)
    if _sha(args.labels) != read(args.labels.with_name("reference_freeze.json"))["frozen_labels_sha256"]:
        raise ValueError("Training labels changed after raw-only freeze")
    if _sha(args.pilot) != read(args.pilot.with_name("reference_freeze.json"))["frozen_labels_sha256"]:
        raise ValueError("Pilot references changed")
    # The source inventory already excludes unknown pump provenance.
    fit = []
    for day in FIT:
        exact = sorted((r for r in known if r["day"] == day and r.get("operator_exact") and r["references"]
                        and not r.get("partial_positive")), key=lambda r: r["source"])
        if len(exact) > 18:
            exact = [exact[i] for i in np.linspace(0, len(exact) - 1, 18).round().astype(int)]
        fit.extend(exact)
    fit.extend(fresh)
    val = [r for r in known if r["day"] == VALID and not r.get("partial_positive") and r["references"]]
    held = [r for r in known if r["day"] == HOLD[0] and not r.get("partial_positive")]
    held += [r for r in read(args.archive / "genuine_new_source/frozen_labels.json") if r["day"] == HOLD[0]]
    held += read(args.pilot)
    hashes = [{r["source_sha256"] for r in group} for group in (fit, val, held)]
    if any(len(h) != len(rows) for h, rows in zip(hashes, (fit, val, held), strict=True)):
        raise ValueError("Reused source within a split")
    if any(hashes[i] & hashes[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Overlapping originals in train, selection or held evaluation")
    if {r["day"] for r in [*val, *held]} & set(FIT):
        raise ValueError("An entire evaluation day must be outside training")
    development = base["training"]
    used = set(development["train_source_sha256"] + development["validation_source_sha256"])
    index = {r["source_sha256"]: r["day"] for r in [*known, *read(args.bundle.parents[1] / "dataset/rows.json")]}
    seen_days = {index[h] for h in used}
    if seen_days.intersection({VALID, *HOLD}) or used.intersection(hashes[1] | hashes[2]):
        raise ValueError("Inherited task localization weights already saw a selection or holdout day")
    return fit, val, held, sorted(seen_days)


def yolo_examples(row, image):
    """Remove unlabelled ranges from detector supervision rather than treating them as background."""
    refs, masks = scope(row)
    width = image.shape[1]
    keep = np.ones(width, bool)
    for a, b in masks:
        keep[max(0, int(np.floor(a)) - 2):min(width, int(np.ceil(b)) + 3)] = False
    # Explicitly marked long filaments are valid non-droplet YOLO examples.
    for a, b in row.get("known_connected_ranges", []):
        start, stop = int(np.ceil(a + 4)), int(np.floor(b - 3))
        if stop - start >= 85:
            yield image[:, start:stop], []
    cuts = np.flatnonzero(np.diff(np.r_[False, keep, False]))
    for start, stop in cuts.reshape(-1, 2):
        if stop - start < 120:
            continue
        anchors = [(a - start, b - start) for _, a, b in refs if start < a < b < stop - 1]
        if anchors and not any(a < stop and b > start and not start < a < b < stop - 1 for _, a, b in refs):
            yield image[:, start:stop], anchors


def write_yolo_dataset(output, fit, val):
    root = output / "dataset"
    counts = {}
    for split, rows in (("train", fit), ("val", val)):
        counts[split] = Counter()
        images, labels = root / "images" / split, root / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for row in rows:
            for i, (view, matches) in enumerate(yolo_examples(row, archive_frame(row))):
                name = f'{row["id"]}_{i:02d}'
                if not cv2.imwrite(str(images / f"{name}.png"), axial_yolo_image(view)):
                    raise OSError(f"Could not write {name}")
                width = view.shape[1]
                (labels / f"{name}.txt").write_text(
                    "".join(f"0 {(a+b)/2/width:.8f} .5 {(b-a)/width:.8f} 1.0\n" for a, b in matches),
                    encoding="utf-8",
                )
                counts[split]["tiles"] += 1
                counts[split]["box_labels"] += len(matches)
    config = root / "dataset.yaml"
    config.write_text(yaml.safe_dump(dict(path=str(root.resolve()), train="images/train", val="images/val",
                                          names={0: "complete_droplet_axial_envelope"})), encoding="utf-8")
    return config, counts


def phase_arrays(rows):
    xx, yy, ww = [], [], []
    counts = Counter(r["chip_group"] for r in rows)
    for row in rows:
        gray, matrix = model_view(archive_frame(row), PREPROCESS)
        x, weight = np.arange(gray.shape[1]), np.zeros(gray.shape[1], dtype=np.float32)
        labels = np.zeros_like(weight)
        scale = matrix[0, 0]
        pads = float(row.get("endpoint_uncertainty_px", 0)) * scale + 2
        refs = [(a * scale, b * scale) for a, b in row["references"]]
        for a, b in refs:
            pos = (x >= a + pads) & (x <= b - pads)
            labels[pos] = 1
            weight[pos] = 1
        for (_, b), (a, _) in zip(refs, refs[1:]):
            weight[(x > b + pads) & (x < a - pads)] = 1
        for a, b in row.get("known_connected_ranges", []):
            pos = (x >= a * scale + pads) & (x <= b * scale - pads)
            labels[pos] = 1
            weight[pos] = 1
        ignored = row.get("phase_training_excluded_ranges", row["scoring_excluded_ranges"])
        for a, b in [*ignored, *row["ignored_ranges"]]:
            weight[(x >= a * scale - 3) & (x <= b * scale + 3)] = 0
        eligible = weight > 0
        if eligible.any():
            xx.append(native_context_features(gray)[eligible])
            yy.append(labels[eligible])
            ww.append(weight[eligible] / (eligible.sum() * counts[row["chip_group"]]))
    return [torch.from_numpy(np.concatenate(parts).astype("float32")) for parts in (xx, yy, ww)]


def phase_network(base_path):
    source = torch.load(base_path, map_location="cpu", weights_only=True)
    network = torch.nn.Sequential(torch.nn.Linear(84, 48), torch.nn.Tanh(), torch.nn.Linear(48, 24),
                                  torch.nn.Tanh(), torch.nn.Linear(24, 1))
    source_state = dict(source["state_dict"])
    source_state["0.weight"] = torch.cat([source_state["0.weight"][:, :, 32 + offset]
                                          for offset in CONTEXT_OFFSETS], dim=1)
    for key in ("2.weight", "4.weight"):
        source_state[key] = source_state[key].squeeze(-1)
    network.load_state_dict(source_state)
    return network, source


def fit_cnn(output, base_path, train, val):
    model, checkpoint = phase_network(base_path)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.005)
    x, y, w = phase_arrays(train)
    xv, yv, wv = phase_arrays(val)
    scores, states = [], []
    for step in range(201):
        if step % 20 == 0:
            with torch.no_grad():
                error = torch.nn.functional.binary_cross_entropy_with_logits(model(xv)[:, 0], yv, reduction="none")
                scores.append((step, float((error * wv).sum() / wv.sum())))
                states.append(copy.deepcopy(model.state_dict()))
        ids = torch.multinomial(w, min(2048, len(w)), replacement=True)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x[ids])[:, 0], y[ids])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    best = min(range(1, len(scores)), key=lambda i: scores[i][1])
    checkpoint.update(state_dict=context_mlp_to_cnn(states[best]), training_method="multi_chip_review_training",
                      training_chip_groups=sorted({r["chip_group"] for r in train}),
                      training_image_sha256=[r["source_sha256"] for r in train], input_preprocessing=PREPROCESS)
    torch.save(checkpoint, output)
    return dict(fit_columns=len(x), selection_columns=len(xv), selected_step=scores[best][0], loss_curve=scores)


def endpoint_arrays(rows):
    arrays, labels, weights, sides = [], [], [], []
    for row in rows:
        gray, matrix = model_view(archive_frame(row), PREPROCESS)
        scale = matrix[0, 0]
        pairs = [(a * scale, b * scale) for a, b in row["references"] if 3 < a < b < row["shape"][1] - 3]
        if not pairs:
            continue
        for side in (0, 1):
            feature, target = samples(gray, pairs, side)
            if len(target):
                arrays.append(feature)
                labels.append(target)
                quality = 0.2 if row.get("endpoint_uncertainty_px") else 1.0 if row.get("operator_exact") else 0.25
                weights.extend([quality / len(target)] * len(target))
                sides.extend([side] * len(target))
    return [torch.as_tensor(t, dtype=d) for t, d in ((np.vstack(arrays), torch.float32),
            (np.concatenate(labels), torch.float32), (weights, torch.float32), (sides, torch.long))]


def fit_endpoints(path, initial, fit, val):
    model = torch.nn.Sequential(torch.nn.Linear(204, 48), torch.nn.Tanh(), torch.nn.Linear(48, 2))
    with np.load(initial, allow_pickle=False) as state, torch.no_grad():
        for name, dest in zip(("hidden", "hidden_bias", "coef", "bias"), model.parameters(), strict=True):
            dest.copy_(torch.as_tensor(state[name]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
    x, y, w, s = endpoint_arrays(fit)
    xv, yv, wv, sv = endpoint_arrays(val)
    selection = []
    fits = []
    for step in range(161):
        if step % 20 == 0:
            with torch.no_grad():
                p = model(xv)[torch.arange(len(xv)), sv].clamp(-0.8, 0.8)
                selection.append((step, float(((p - yv).abs() * wv).sum() / wv.sum())))
                fits.append(copy.deepcopy(model.state_dict()))
        ids = torch.multinomial(w, min(3072, len(w)), replacement=True)
        loss = torch.nn.functional.smooth_l1_loss(model(x[ids])[torch.arange(len(ids)), s[ids]], y[ids], beta=.2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    best = min(range(1, len(selection)), key=lambda i: selection[i][1])
    arrays = dict(zip(("hidden", "hidden_bias", "coef", "bias"), (v.numpy() for v in fits[best].values()), strict=True))
    np.savez_compressed(path, **arrays)
    return dict(fit_examples=len(x), selection_examples=len(xv), selected_step=selection[best][0], loss_curve=selection)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "bundle", "labels", "pilot", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=14)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    base = read(args.bundle)
    fit, val, held, seen_days = rows_for_study(args, base)
    # Save the complete soft-label and exact-label provenance before any fitting.
    write(args.output / "splits.json", dict(fit=fit, validation=val, held=held, initialization_task_days=seen_days))
    data, counts = write_yolo_dataset(args.output, fit, val)
    print("originals and tiles", len(fit), len(val), len(held), counts, flush=True)
    components = base["components"]
    initial = {k: Path(components[k]["path"]) for k in ("yolo_model", "cnn_model", "endpoint_mlp")}
    for name, path in initial.items():
        if _sha(path) != components[name]["sha256"]:
            raise ValueError(f"Initialization changed for {name}")
    cnn = args.output / "cnn.pt"
    endpoint = args.output / "endpoint.npz"
    metrics = dict(cnn=fit_cnn(cnn, initial["cnn_model"], fit, val),
                   endpoint=fit_endpoints(endpoint, initial["endpoint_mlp"], fit, val))
    write(args.output / "auxiliary_training.json", metrics)
    print("CNN and endpoint fits completed", flush=True)
    import os
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    from ultralytics import YOLO, settings
    settings.update({k: False for k in ("sync", "hub", "tensorboard", "wandb", "mlflow", "comet") if k in settings})
    model = YOLO(str(initial["yolo_model"]))
    model.train(data=str(data), epochs=args.epochs, batch=2, imgsz=640,
                device=0 if torch.cuda.is_available() else "cpu", workers=0, seed=SEED,
                project=str(args.output.resolve()), name="yolo", optimizer="AdamW", lr0=.00025, amp=False,
                rect=True, plots=False, mosaic=0., mixup=0., degrees=0., translate=0., scale=0.,
                flipud=.5, fliplr=.5, hsv_h=0., hsv_s=0., hsv_v=.15)
    bundle = copy.deepcopy(base)
    paths = dict(yolo_model=args.output / "yolo/weights/best.pt", cnn_model=cnn, endpoint_mlp=endpoint)
    bundle["components"].update({k: dict(path=str(p.resolve()), sha256=_sha(p)) for k, p in paths.items()})
    bundle["validation"] = dict(completed=False, scope="offline component training")
    bundle["training"] = dict(train_days=FIT, checkpoint_selection_day=VALID, held_days=HOLD,
                              inherited_task_days=seen_days, split_sha256=_sha(args.output / "splits.json"),
                              source_hashes={str(p): _sha(p) for p in (args.bundle, args.labels, Path(__file__))})
    write(args.output / "bundle.json", bundle)
    print("YOLO fitting completed", flush=True)


if __name__ == "__main__":
    main()
