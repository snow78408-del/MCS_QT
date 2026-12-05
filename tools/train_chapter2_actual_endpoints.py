"""Refit the existing endpoint MLP against errors on actual YOLO proposals."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import cv2
import numpy as np
import torch

from backend.vision.ablation_diagnostics import MatchedDropletPair, signed_endpoint_error_summary
from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.endpoint_shadow import bound_endpoint_proposals
from backend.vision.reference_endpoints import endpoint_context_features
from tools.benchmark_chapter2_recognition import archive_frame, read, score_frame, selected_yolo, write


KEYS = ("hidden", "hidden_bias", "coef", "bias")


def cache_examples(model, rows):
    cases = []
    for row in rows:
        image = archive_frame(row)
        data = model.prepare(image, ignored_ranges=row["ignored_ranges"])
        anchors = [c["interval"] for c in selected_yolo(data, .25)]
        matches = score_frame(row, image.shape[1], anchors, None)["score"]["matches"]
        if not matches:
            continue
        features = endpoint_context_features(data["normalized"])
        scale = float(data["matrix"][0][0])
        native_span = (data["normalized"].shape[0] - 1) / scale
        pred = np.asarray([m["prediction"] for m in matches], dtype=float)
        ref = np.asarray([m["reference"] for m in matches], dtype=float)
        sampled = np.column_stack([
            np.interp((pred * scale).ravel(), np.arange(len(features)), features[:, i])
            for i in range(features.shape[1])
        ]).reshape(len(pred), 2, -1)
        order = np.argsort(pred[:, 0])
        cases.append(dict(x=torch.from_numpy(sampled[order].astype("float32")), native_span=native_span,
                          reference=ref[order], anchor=pred[order], width=image.shape[1],
                          weight=.25 if not row.get("operator_exact") else 1.,
                          id=row["id"], chip=row["chip_group"], source_sha256=row["source_sha256"]))
    return cases


def network(initial):
    net = torch.nn.Sequential(torch.nn.Linear(204, 48), torch.nn.Tanh(), torch.nn.Linear(48, 2))
    with torch.no_grad():
        for k, dest in zip(KEYS, net.parameters(), strict=True):
            dest.copy_(torch.as_tensor(initial[k]))
    return net


def prediction(net, inputs):
    value = net(inputs)
    return torch.stack((value[:, 0, 0], value[:, 1, 1]), axis=1)


def assess(cases, net, *, detailed=False):
    all_pairs, chip_pairs = [], {}
    trace = []
    with torch.inference_mode():
        for c in cases:
            anchor = c["anchor"]
            pairs = anchor if net is None else bound_endpoint_proposals(
                anchor, anchor + .375 * c["native_span"] * prediction(net, c["x"]).clamp(-.8, .8).numpy(),
                c["width"], max_shift_px=.3 * c["native_span"],
            )
            examples = [MatchedDropletPair(*ref, *pred, *raw)
                        for ref, pred, raw in zip(c["reference"], pairs, anchor, strict=True)]
            all_pairs.extend(examples)
            chip_pairs.setdefault(c["chip"], []).extend(examples)
            if detailed:
                trace.append(dict(id=c["id"], chip=c["chip"], source_sha256=c["source_sha256"],
                                  predicted=np.asarray(pairs).tolist(), references=c["reference"].tolist()))
    return dict(overall=signed_endpoint_error_summary(all_pairs),
                by_chip={k: signed_endpoint_error_summary(v) for k, v in chip_pairs.items()},
                **({"trace": trace} if detailed else {}))


def select_key(value):
    return (max(x["length_rel_p95"] for x in value["by_chip"].values()),
            value["overall"]["length_rel_p95"], value["overall"]["endpoint_mae_px"])


def fit(cases, dev, init):
    model = network(init)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0008, weight_decay=.01)
    x = torch.cat([c["x"] for c in cases])
    changes = torch.from_numpy(np.vstack([
        (c["reference"] - c["anchor"]) / (.375 * c["native_span"]) for c in cases
    ]).astype("float32")).clamp(-.8, .8)
    weights = torch.tensor([c["weight"] / len(c["x"]) for c in cases for _ in c["x"]])
    trials = {}
    best_step, best_state = None, None
    for step in range(161):
        if step % 20 == 0:
            trials[step] = assess(dev, model)
            if step and (best_step is None or select_key(trials[step]) < select_key(trials[best_step])):
                best_step, best_state = step, copy.deepcopy(model.state_dict())
        ids = torch.multinomial(weights, 256, replacement=True)
        p, y = prediction(model, x[ids]), changes[ids]
        loss = torch.nn.functional.smooth_l1_loss(p, y, beta=.15)
        loss += .5 * torch.nn.functional.smooth_l1_loss(p.diff(dim=1), y.diff(dim=1), beta=.15)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.load_state_dict(best_state)
    return model, best_step, trials


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("experiment", "previous-bundle", "output"):
        p.add_argument(f"--{k}", required=True, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(20261202)
    bundle = args.experiment / "bundle.json"
    split = args.experiment / "splits.json"
    current, hash_set = load_yolo_bundle(bundle)
    if _sha(split) != read(bundle)["training"]["split_sha256"]:
        raise ValueError("The frozen source split changed")
    train, val = [read(split)[label] for label in ("fit", "validation")]
    train = cache_examples(current, train)
    val = cache_examples(current, val)
    original = read(args.previous_bundle)["components"]["endpoint_mlp"]
    prior_path = Path(original["path"])
    if _sha(prior_path) != original["sha256"]:
        raise ValueError("Prior endpoint checkpoint changed")
    with np.load(prior_path, allow_pickle=False) as archive:
        initial = {k: archive[k] for k in KEYS}
    prior = network(initial)
    updated, step, trials = fit(train, val, initial)
    models = dict(raw=None, prior=prior, approximate_offset_fit=network(current.mlp), actual_proposal_fit=updated)
    validation = {k: assess(val, model) for k, model in models.items()}
    selected = min(models, key=lambda k: select_key(validation[k]))
    selected_path = args.output / "actual_endpoint.npz"
    np.savez_compressed(selected_path, **dict(zip(KEYS, (v.detach().numpy() for v in updated.parameters()), strict=True)))
    write(args.output / "frozen_selection.json", dict(selected=selected, trained_step=step, results=validation,
        training_anchors=sum(len(c["anchor"]) for c in train), training_frames=len(train), trials=trials,
        code_sha256=_sha(Path(__file__)), trained_head_sha256=_sha(selected_path), initialization_sha256=original["sha256"],
        sources=hash_set, test_clock="loaded after selection"))
    held = cache_examples(current, read(split)["held"])
    report = {k: assess(held, model, detailed=True) for k, model in models.items()}
    write(args.output / "held.json", report)
    print("validation selected", selected, "actual fit step", step,
          "held pairs", report[selected]["overall"]["count"], flush=True)


if __name__ == "__main__":
    main()
