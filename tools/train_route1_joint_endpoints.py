"""Train and cross-check joint image/phase endpoint residuals on exact originals."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import json

import cv2
import numpy as np
import torch
from torch import nn

from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.endpoint_shadow import bound_endpoint_proposals
from backend.vision.route1_endpoint_model import (
    FEATURE_COUNT, MAX_SHIFT_FRACTION, SOFT_PHYSICAL_SCHEMA, PHASE_COLUMNS, PATCH_COLUMNS, PERTURBATION_FRACTION,
    MIN_SOFT_PHASE_SUPPORT, MIN_SOFT_ENDCAP_SNR, MAX_SOFT_RELATIVE_SPREAD,
    PHASE_DAMPING_START, PHASE_DAMPING_FULL,
    endpoint_measurement_features, native_endcap_offsets, physical_endpoint_risk, soft_endpoint_geometry,
)
from backend.vision.route1_recognition import Route1Optics, route1_proposal_inputs
from backend.vision.yolo_recognition import overlap
from tools.benchmark_chapter2_recognition import archive_frame, endpoint_pairs, read, score_frame, write

FIT_METHODS = {
    "image_only": ("image_x", "prior", .10),
    "joint": ("x", "prior", .10),
    "joint_shrunk": ("x", "prior", .04),
    "joint_anchored": ("x", "blend", .08),
    "image_only_anchored": ("image_x", "blend", .08),
    "blend_only": ("x", "blend", 0.),
    "joint_phase_weighted": ("x", "phase_weighted", .08),
    "frozen_prior_quality": ("x", "prior", 0.),
    "joint_raw": ("raw_x", "anchor", .08),
    "image_only_raw": ("raw_image_x", "anchor", .08),
    "joint_raw_phase": ("raw_x", "anchor_phase", .08),
    "joint_raw_phase_moderate": ("raw_x", "anchor_phase", .06),
    "joint_raw_phase_small": ("raw_x", "anchor_phase", .04),
    "joint_raw_phase_aligned": ("raw_x", "anchor_phase", .08),
    "joint_raw_moderate": ("raw_x", "anchor", .06),
    "joint_raw_shrunk": ("raw_x", "anchor", .04),
    "raw_optical_gate": ("raw_x", "anchor", 0.),
}
FROZEN_METHOD = "joint_raw_phase"

def collect(rows, detector):
    data = defaultdict(list)
    for row in rows:
        gray = archive_frame(row)
        prepared = detector.prepare(gray, ignored_ranges=row["ignored_ranges"])
        candidates, native = route1_proposal_inputs(prepared, "raw", .1, optics=Route1Optics(refine_endpoints=False))
        available = {tuple(c["interval"]): c for c in candidates}
        matches = score_frame(row, gray.shape[1], list(available), None)["score"]["matches"]
        for match in matches:
            anchor = tuple(match["prediction"])
            candidate = available[anchor]
            variants = endpoint_pairs(list(anchor), prepared) if candidate["proposal_source"] == "yolo" else {}
            mlp = variants.get("installed_mlp", anchor)
            cnn_rows = [
                c["interval"] for c in prepared["candidates"]
                if ["cnn", "raw"] in c["origins"] and .5 in c["cnn_thresholds"]
            ]
            cnn = max(cnn_rows, key=lambda p: overlap(anchor, p), default=anchor)
            if overlap(cnn, anchor) < .50 or np.max(np.abs(np.subtract(cnn, anchor))) > .3 * (gray.shape[0] - 1):
                cnn = anchor
            span = gray.shape[0] - 1
            recentered = [tuple(a + sign * PERTURBATION_FRACTION * span for a in anchor) for sign in (-1, 1)]
            data[row["day"]].append(dict(
                anchor=anchor, prior=mlp, cnn=cnn, ref=match["reference"], source=row["source_sha256"],
                chip=row["chip_group"], flow=row.get("flow_direction"), width=gray.shape[1], span=span,
                x=endpoint_measurement_features(gray, native, [anchor], [mlp])[0],
                image_x=endpoint_measurement_features(gray, None, [anchor], [mlp])[0],
                raw_x=endpoint_measurement_features(gray, native, [anchor], [anchor])[0],
                raw_image_x=endpoint_measurement_features(gray, None, [anchor], [anchor])[0],
                shifted_raw_x=endpoint_measurement_features(gray, native, recentered, recentered),
                edge_offsets=native_endcap_offsets(gray, [anchor])[0],
                shifted_edge_offsets=native_endcap_offsets(gray, recentered),
                ignored_ranges=row["ignored_ranges"],
            ))
    return data


def to_batch(samples, feature_key):
    arrays = {
        "x": [r[feature_key] for r in samples], "anchor": [r["anchor"] for r in samples],
        "prior": [r["prior"] for r in samples],
        "span": [[r["span"]] for r in samples], "target": [r["ref"] for r in samples],
        "edge_offsets": [r["edge_offsets"] for r in samples],
    }
    return {k: torch.tensor(np.asarray(v), dtype=torch.float32) for k, v in arrays.items()}


def forward(model, batch, base, amplitude):
    result = model(batch["x"])
    side = torch.tensor([1., -1.])
    if base == "prior":
        center = batch["prior"]
    elif base in {"anchor", "anchor_phase"}:
        center = batch["anchor"]
    else:
        center = .5 * (batch["prior"] + batch["anchor"])
    shift = amplitude * batch["span"] * side * torch.tanh(result[..., 0])
    radius = MAX_SHIFT_FRACTION * batch["span"]
    delta = center + shift - batch["anchor"]
    if base in {"phase_weighted", "anchor_phase"}:
        phase = batch["x"][..., PHASE_COLUMNS:PHASE_COLUMNS + PATCH_COLUMNS]
        delta = delta * (phase[..., -4:].mean(dim=-1) - phase[..., :4].mean(dim=-1)).clamp(0, 1)
    prediction = batch["anchor"] + torch.clamp(delta, min=-radius, max=radius)
    return prediction, result[..., 1]


def augment_cap_features(batch):
    """Perturb contrast and mirror the image without changing the optical labels."""
    features = batch["x"].clone()
    count = len(features)
    scale = .9 + .2 * torch.rand((count, 1, 1))
    polarity = torch.where(torch.rand((count, 1, 1)) < .12, -1., 1.)
    features[..., :PHASE_COLUMNS] *= scale * polarity
    mirror = torch.rand(count) < .5
    features[mirror] = features[mirror].flip(1)
    batch = dict(batch, x=features)
    for name in ("anchor", "prior", "target", "edge_offsets"):
        batch[name] = batch[name].clone()
        batch[name][mirror] = -batch[name][mirror].flip(1)
    return batch


def fit(samples_by_day, *, feature_key, base, amplitude, align_length=False, seed=613):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(FEATURE_COUNT, 16), nn.Tanh(), nn.Linear(16, 2))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.03)
    train = to_batch([r for rows in samples_by_day for r in rows], feature_key)
    weights = torch.tensor([1 / len(rows)**.65 for rows in samples_by_day for _ in rows])
    for _ in range(140):
        selection = torch.multinomial(weights, 96, replacement=True)
        batch = {k: v[selection] for k, v in train.items()}
        if base in {"anchor", "anchor_phase"}:
            batch = augment_cap_features(batch)
        pairs, logits = forward(model, batch, base, amplitude)
        if align_length:
            shift = pairs - batch["anchor"]
            change = shift.diff(dim=1)
            native = batch["edge_offsets"].diff(dim=1)
            allowed = torch.where(change * native > 0, change.sign() * torch.minimum(change.abs(), native.abs()), 0.)
            constrained = batch["anchor"] + shift.mean(dim=1, keepdim=True) + (
                allowed * torch.tensor((-.5, .5))
            )
            # Keep part of the unconstrained loss so the head can correct a
            # wrong change direction even where the physical clamp is flat.
            pairs = .4 * pairs + .6 * constrained
        residual = (pairs - batch["target"]) / batch["span"]
        length_error = residual.diff(dim=1) * batch["span"] / batch["target"].diff(dim=1)
        geometry_loss = nn.functional.smooth_l1_loss(residual, torch.zeros_like(residual), beta=.075)
        tail_loss = nn.functional.smooth_l1_loss(length_error, torch.zeros_like(length_error), beta=.08, reduction="none")
        long_tail = 1 + (length_error.detach().abs() > .10).float()
        cap_error = (pairs.detach() - batch["target"]).abs() / batch["target"].diff(dim=1)
        target = ((length_error.detach().abs() > .10) | (cap_error > .15)).float()
        loss = (geometry_loss + .65 * (tail_loss * long_tail).mean()
                + .08 * nn.functional.binary_cross_entropy_with_logits(logits, target)
                + .005 * model[-1].weight[0].square().sum())
        if base in {"anchor", "anchor_phase"}:
            change = (pairs.diff(dim=1) - batch["anchor"].diff(dim=1)) / batch["target"].diff(dim=1)
            loss += .06 * change.square().mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    return model.eval()


def report_matches(samples, predictions):
    original = np.asarray([c["ref"] for c in samples])
    observed = np.asarray(predictions)
    signed = np.ptp(observed, axis=1) / np.ptp(original, axis=1) - 1
    relative = abs(signed)
    worst = {}
    for chip in {c["chip"] for c in samples}:
        ix = [i for i,c in enumerate(samples) if c["chip"] == chip]
        worst[chip] = dict(pairs=len(ix), p95=float(np.percentile(relative[ix], 95)),
                           signed_bias=float(signed[ix].mean()))
    return dict(pairs=len(samples), endpoint_mae_px=float(abs(observed-original).mean()),
                p95=float(np.percentile(relative, 95)), within_10pct=int(np.count_nonzero(relative <= .10)),
                signed_bias=float(signed.mean()),
                by_chip=worst), relative


def predict(model, samples, feature_key, base, amplitude, *, outward_retention):
    batch = to_batch(samples, feature_key)
    raw = batch["anchor"].numpy()
    physically_bounded = feature_key in {"raw_x", "raw_image_x"}
    shifted_predictions = []
    with torch.inference_mode():
        pairs, _ = forward(model, batch, base, amplitude)
        positions = pairs.numpy()
        if physically_bounded:
            positions = soft_endpoint_geometry(
                raw, positions, np.asarray([r["edge_offsets"] for r in samples]), batch["x"].numpy(),
                retention=outward_retention,
            )
        if feature_key == "raw_x":
            shifted_features = torch.as_tensor(np.asarray([s["shifted_raw_x"] for s in samples]), dtype=torch.float32)
            for i, sign in enumerate((-1, 1)):
                offset = sign * PERTURBATION_FRACTION * batch["span"]
                shifted = dict(batch, x=shifted_features[:, i], anchor=batch["anchor"] + offset)
                relocated, _ = forward(model, shifted, base, amplitude)
                shifted_edges = np.asarray([r["shifted_edge_offsets"][i] for r in samples])
                shifted_predictions.append(soft_endpoint_geometry(
                    shifted["anchor"].numpy(), relocated.numpy(), shifted_edges, shifted["x"].numpy(),
                    retention=outward_retention,
                ) - offset.numpy())
    bounded = []
    for r, out in zip(samples, positions, strict=True):
        if any(min(out[1], b) > max(out[0], a) for a, b in r["ignored_ranges"]):
            out = r["anchor"]
        bounded.append(bound_endpoint_proposals([r["anchor"]], [out], r["width"],
                                                max_shift_px=.3 * r["span"] + 1e-5)[0])
    risk = (physical_endpoint_risk(batch["x"].numpy(), positions, shifted_predictions, relaxed=True)
            if feature_key == "raw_x" else None)
    return bounded, risk


def qualifies(samples, predictions):
    _, length_error = report_matches(samples, predictions)
    reference = np.asarray([r["ref"] for r in samples])
    caps = abs(np.asarray(predictions) - reference) / np.ptp(reference, axis=1)[:, None]
    return (length_error <= .10) & (caps.max(axis=1) <= .15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "bundle", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--outward-retention", type=float, default=.5)
    args = parser.parse_args()
    if not 0 < args.outward_retention < 1:
        parser.error("--outward-retention must be between zero and one")
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    detector, weights = load_yolo_bundle(args.bundle)
    known = args.archive / "known.json"
    manifest = read(known)
    unique = {}
    for row in manifest:
        if (row.get("operator_exact") or row.get("endpoint_precision_qualified")) and not row.get("partial_positive"):
            unique.setdefault(row["source_sha256"], row)
    rows = list(unique.values())
    grouped = collect(rows, detector)
    all_samples = [r for rows in grouped.values() for r in rows]
    predictions = defaultdict(list)
    folds = {}
    outer = {}
    components = read(args.bundle)["components"]
    selection = dict(mode="physical", threshold=1., minimum_phase_support=MIN_SOFT_PHASE_SUPPORT,
                     minimum_native_endcap_snr=MIN_SOFT_ENDCAP_SNR,
                     maximum_relative_spread=MAX_SOFT_RELATIVE_SPREAD, outward_retention=args.outward_retention)
    geometry_policy = dict(phase_damping_start=PHASE_DAMPING_START, phase_damping_full=PHASE_DAMPING_FULL)

    def freeze(path, model, base, amplitude):
        meta = dict(
            schema=SOFT_PHYSICAL_SCHEMA, yolo_sha256=components["yolo_model"]["sha256"],
            cnn_sha256=components["cnn_model"]["sha256"], maximum_measurable_risk=selection["threshold"],
            physically_qualified=False, residual_base=base, residual_amplitude=amplitude, quality_mode="physical",
            outward_retention=args.outward_retention,
        )
        arrays = (v.detach().cpu().numpy() for v in model.parameters())
        np.savez_compressed(path, metadata=json.dumps(meta),
                            **dict(zip(("hidden", "hidden_bias", "output", "output_bias"), arrays, strict=True)))

    for day, items in grouped.items():
        others = [rows for d, rows in grouped.items() if d != day]
        folds[day] = {}
        for label, (key, base, amplitude) in FIT_METHODS.items():
            net = fit(others, feature_key=key, base=base, amplitude=amplitude,
                      align_length=label == "joint_raw_phase_aligned")
            result, risk = predict(net, items, key, base, amplitude, outward_retention=args.outward_retention)
            folds[day][label], _ = report_matches(items, result)
            predictions[label].extend(result)
            if label == FROZEN_METHOD:
                fold_path = args.output / f"held_{day}.npz"
                freeze(fold_path, net, base, amplitude)
                submitted = risk <= selection["threshold"]
                accurate = qualifies(items, result)
                outer[day] = dict(
                    method=label, calibration=selection, training_days=[d for d in grouped if d != day],
                    model_file=fold_path.name, model_sha256=_sha(fold_path), metrics=folds[day][label],
                    submitted=int(submitted.sum()), qualified_accurate=int((submitted & accurate).sum()),
                )
        print(day, len(items), flush=True)
        for label, key in (("raw", "anchor"), ("prior_mlp", "prior"), ("cnn_only", "cnn")):
            result = [sample[key] for sample in items]
            folds[day][label], _ = report_matches(items, result)
            predictions[label].extend(result)
    evaluation = {}
    for k,v in predictions.items():
        evaluation[k], _ = report_matches(all_samples, v)
    def rank(label):
        return (max(r[label]["p95"] for r in folds.values()), evaluation[label]["p95"], evaluation[label]["endpoint_mae_px"])
    chosen = FROZEN_METHOD
    geometry_qualified = all(
        rank(chosen)[0] <= .155
        and evaluation[chosen]["p95"] < evaluation[control]["p95"]
        and evaluation[chosen]["endpoint_mae_px"] < evaluation[control]["endpoint_mae_px"]
        and evaluation[chosen]["within_10pct"] > evaluation[control]["within_10pct"]
        for control in ("raw", "image_only_raw")
    )
    good = qualifies(all_samples, predictions[chosen])
    day_ids = np.repeat(list(grouped), [len(r) for r in grouped.values()])
    path = args.output / "joint_endpoint.npz"
    key, base, amplitude = FIT_METHODS[chosen]
    net = fit(list(grouped.values()), feature_key=key, base=base, amplitude=amplitude)
    freeze(path, net, base, amplitude)
    write(args.output / "report.json", dict(
        frames_by_day=dict(Counter(r["day"] for r in rows)), exact_proposal_pairs=len(all_samples),
        exact_proposal_pairs_by_flow=Counter(r["flow"] or "undocumented" for r in all_samples),
        exact_proposal_pairs_by_day_and_flow={d: Counter(r["flow"] or "undocumented" for r in v) for d, v in grouped.items()},
        source_hashes_by_day={d: sorted({r["source"] for r in rows}) for d,rows in grouped.items()},
        grouped_holdout=folds, overall=evaluation, selected=chosen, calibration=selection, nested_holdout=outer,
        geometry_policy=geometry_policy,
        selection_beats_raw_worst_and_image_control=geometry_qualified,
        calibration_geometry=dict(
            axis_error_limit=.10, cap_error_limit_relative_to_body=.15, minimum_precision=.80,
            minimum_selected_pairs_per_day=5,
            available_correct_by_day={d:int(good[day_ids == d].sum()) for d in grouped}),
        fold_scope="Fixed phase-weighted joint refiner, trained on complementary days. No inner selection or gate fitting. Frozen upstream weights may know these days.",
        model_sha256=_sha(path), code_sha256=_sha(Path(__file__)), archived_manifest_sha256=_sha(known),
        upstream_weights=weights, hardware_operations=0,
    ))
    print("pairs", len(all_samples), "quality calibration", selection, flush=True)


if __name__ == "__main__":
    main()
