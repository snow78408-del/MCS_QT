"""Offline 2-D context phase proposals, selected without the evaluation labels."""
from __future__ import annotations

import argparse
import base64
import html
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.rectified_roi import rectify_channel_frame
from backend.vision.endpoint_shadow import bound_endpoint_proposals
from tools.endpoint_precision_review import endpoint_errors, read, sha, write
from tools.replay_bo_measurement import match_intervals
from tools.strip_endpoint_review import validate


OFFSETS = (-32, -16, -8, 0, 8, 16, 32)
THRESHOLDS = (.3, .4, .5, .6, .7)


def phase_features(gray: np.ndarray) -> np.ndarray:
    """Local transverse image context; deliberately excludes flow, time and x position."""
    if gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all():
        raise ValueError("Finite grayscale strip required")
    height, width = gray.shape
    strip = cv2.resize(gray.astype(np.float32), (width, 12), interpolation=cv2.INTER_AREA)
    strip = (strip - np.median(strip)) / max(float(np.std(strip)), 5.)
    padded = np.pad(strip, ((0, 0), (32, 32)), mode="edge")
    return np.concatenate([padded[:, 32 + dx:32 + dx + width].T for dx in OFFSETS], axis=1).astype(np.float32)


def training_targets(width: int, objects: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Uncertain/truncated annotations and a 2px boundary band are not negatives."""
    x = np.arange(width)
    labels = np.zeros(width, np.float32)
    valid = np.ones(width, bool)
    for obj in objects:
        a, b = obj["interval"]
        if not np.isfinite([a, b]).all() or not 0 <= a < b <= width - 1:
            raise ValueError("Invalid training endpoints")
        if obj["kind"] == "complete":
            labels[(x >= a) & (x <= b)] = 1
            valid[(abs(x - a) <= 2) | (abs(x - b) <= 2)] = False
        else:
            valid[(x >= a - 4) & (x <= b + 4)] = False
    return labels, valid


class ContextPhaseModel:
    """Small patch classifier using the project's optional research PyTorch dependency."""

    def __init__(self) -> None:
        import torch
        self.torch = torch
        torch.set_num_threads(2)
        torch.manual_seed(20261107)
        self.network = torch.nn.Sequential(torch.nn.Linear(84, 48), torch.nn.Tanh(),
            torch.nn.Linear(48, 24), torch.nn.Tanh(), torch.nn.Linear(24, 1))

    def predict(self, x: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            return self.network(self.torch.from_numpy(x)).sigmoid().numpy().ravel()

    def save(self, path: Path) -> None:
        self.torch.save(dict(schema="offline-phase-context-v1", state_dict=self.network.state_dict(),
                             offsets=OFFSETS, control_authorized=False), path)

    @classmethod
    def load(cls, path: Path) -> ContextPhaseModel:
        model = cls()
        checkpoint = model.torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint.get("schema") != "offline-phase-context-v1"
                or checkpoint.get("control_authorized") is not False
                or tuple(checkpoint.get("offsets", ())) != OFFSETS):
            raise ValueError("Invalid offline phase model contract")
        if any(not model.torch.isfinite(v).all() for v in checkpoint["state_dict"].values()):
            raise ValueError("Nonfinite phase weights")
        model.network.load_state_dict(checkpoint["state_dict"], strict=True)
        model.network.eval()
        return model


def train_model(cases: list[dict]) -> ContextPhaseModel:
    if not cases:
        raise ValueError("No training images")
    xs, ys = [], []
    for case in cases:
        labels, valid = training_targets(case["gray"].shape[1], case["answer"]["objects"])
        # Equal spatial sampling per image; adjacent columns cannot inflate image count.
        valid[1::2] = False
        xs.append(case["features"][valid]); ys.append(labels[valid])
    x, y = np.vstack(xs), np.concatenate(ys)
    if len(np.unique(y)) != 2:
        raise ValueError("Both complete-droplet and background labels required")
    model = ContextPhaseModel()
    torch = model.torch
    tx, ty = torch.from_numpy(x), torch.from_numpy(y[:, None])
    optimizer = torch.optim.Adam(model.network.parameters(), lr=.008, weight_decay=.001)
    # Fixed epochs, seed and architecture; evaluation labels do not choose any of them.
    for _ in range(140):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model.network(tx), ty)
        loss.backward()
        optimizer.step()
    model.network.eval()
    return model


def intervals_from_probability(probability, height: int, threshold: float) -> list[list[float]]:
    """Subpixel threshold crossings; never converts lengths to physical units."""
    p = np.asarray(probability, np.float32)
    if (p.ndim != 1 or len(p) < 8 or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1) or not 0 < threshold < 1 or height < 8):
        raise ValueError("Invalid axial probability contract")
    p = cv2.GaussianBlur(p.reshape(1, -1), (0, 0), 1.).ravel()
    active = p >= threshold
    changes = np.diff(np.r_[False, active, False].astype(np.int8))
    starts, ends = np.flatnonzero(changes == 1), np.flatnonzero(changes == -1) - 1
    margin = max(3, int(np.ceil(.2 * (height - 1))))
    result = []
    for a, b in zip(starts, ends):
        if a < margin or b >= len(p) - margin:
            continue
        left = a - 1 + (threshold - p[a - 1]) / max(float(p[a] - p[a - 1]), 1e-9)
        right = b + (p[b] - threshold) / max(float(p[b] - p[b + 1]), 1e-9)
        if .75 * (height - 1) <= right - left <= 6 * (height - 1):
            result.append([float(left), float(right)])
    return result


def measure(probability, case: dict, threshold: float) -> dict:
    intervals = intervals_from_probability(probability, case["gray"].shape[0], threshold)
    truth = [o["interval"] for o in case["answer"]["objects"] if o["kind"] == "complete"]
    return dict(id=case["id"], q1=case["q1"], truth=truth, intervals=intervals,
                status=case["answer"]["frame_status"], **match_intervals(intervals, truth),
                endpoint_errors_px=endpoint_errors(intervals, truth))


def aggregate(rows: list[dict]) -> dict:
    errors = [e for r in rows for e in r["length_errors_px"]]
    ends = [e for r in rows for e in r["endpoint_errors_px"]]
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    return dict(images=len(rows), tp=tp, fp=fp, fn=fn,
                precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / (tp + fn) if tp + fn else None,
                length_mae_px=float(np.mean(errors)) if errors else None,
                length_p95_px=float(np.percentile(errors, 95)) if errors else None,
                endpoint_mae_px=float(np.mean(ends)) if ends else None,
                negative_images=sum(r["status"] == "no_complete" for r in rows),
                negative_images_with_candidates=sum(r["status"] == "no_complete" and r["fp"] > 0 for r in rows),
                selection_loss=float(2 * fp + fn + sum(min(e, 20.) / 20. for e in errors)))


def paired_length_errors(rows: list[dict]) -> dict:
    """Compare the same manual objects, alongside the full FP/FN accounting."""
    matched = {}
    for row in rows:
        truth, predicted = row["truth"], row["intervals"]
        cost = np.ones((len(truth), len(predicted)))
        for i, (a, b) in enumerate(truth):
            for j, (c, d) in enumerate(predicted):
                cost[i, j] = 1 - max(0., min(b, d) - max(a, c)) / max(1., max(b, d) - min(a, c))
        errors = matched.setdefault(row["method"], {})
        if cost.size:
            ii, jj = linear_sum_assignment(cost)
            for i, j in zip(ii, jj):
                if cost[i, j] <= .5:
                    a, b = truth[i]; c, d = predicted[j]
                    errors[(row["id"], int(i))] = abs((b - a) - (d - c))
    common = set.intersection(*(set(v) for v in matched.values())) if matched else set()
    return dict(common_manual_objects=len(common),
                methods={m: dict(length_mae_px=float(np.mean([v[k] for k in common])) if common else None,
                                 length_p95_px=float(np.percentile([v[k] for k in common], 95)) if common else None)
                         for m, v in matched.items()})


def refine_shadow_with_context(existing, candidates, width: int) -> list[tuple[float, float]]:
    """Conservative branch: unique association and existing 8px bound, no new bodies."""
    def overlaps(pair, other):
        a, b = pair; c, d = other
        return max(0., min(b, d) - max(a, c)) / max(1., max(b, d) - min(a, c)) >= .6
    proposals = []
    for original in existing:
        matches = [p for p in candidates if overlaps(original, p)]
        if len(matches) == 1 and sum(overlaps(p, matches[0]) for p in existing) == 1:
            proposals.append(matches[0])
        else:
            proposals.append(original)
    return bound_endpoint_proposals(existing, proposals, width, max_shift_px=8.)


def load_case(source: dict, answer: dict) -> dict:
    if source["id"] != answer["id"]:
        raise ValueError("Image/answer mismatch")
    if sha(source["image"]) != source["image_sha256"]:
        raise ValueError("Original image changed")
    gray = rectify_channel_frame(cv2.imread(source["image"], 0), source["walls"])
    if gray.shape != (answer["height"], answer["width"]):
        raise ValueError("Geometry/answer mismatch")
    return dict(id=source["id"], q1=source["q1"], gray=gray, answer=answer,
                features=phase_features(gray), image_sha256=source["image_sha256"])


def run(a: argparse.Namespace) -> None:
    if a.output.exists():
        raise ValueError("Refusing overwrite")
    cv2.setNumThreads(1)
    sources, answers = read(a.training / "merged_sources.json"), read(a.training / "merged_answers.json")
    if len(sources) != len(answers):
        raise ValueError("Incomplete training source mapping")
    cases = [load_case(s, r) for s, r in zip(sources, answers) if r["frame_status"] != "uncertain"]
    held = []
    for flow in sorted({c["q1"] for c in cases}):
        train = [c for c in cases if c["q1"] != flow]
        forest = train_model(train)
        for case in [c for c in cases if c["q1"] == flow]:
            probability = forest.predict(case["features"])
            for threshold in THRESHOLDS:
                held.append(dict(threshold=threshold, **measure(probability, case, threshold)))
        print(f"Q{flow:g}: held-flow phase proposals evaluated", flush=True)
    selection = [dict(threshold=t, **aggregate([r for r in held if r["threshold"] == t])) for t in THRESHOLDS]
    selected = min(selection, key=lambda r: r["selection_loss"])["threshold"]
    forest = train_model(cases)
    a.output.mkdir(parents=True)
    forest.save(a.output / "phase_context.pt")
    frozen = dict(threshold=selected, thresholds=THRESHOLDS, training_images=len(cases),
                  architecture="84-48(tanh)-24(tanh)-1", epochs=140, seed=20261107,
                  torch_version=forest.torch.__version__, optimizer="Adam lr=.008 weight_decay=.001",
                  training_sources_sha256=sha(a.training / "merged_sources.json"),
                  refinement_policy="unique IoU>=0.6, <=8px per endpoint, original count retained",
                  dependency_sha256={str(p): sha(p) for p in [
                      Path(__file__).resolve().parents[1] / "backend/vision/endpoint_shadow.py",
                      Path(__file__).resolve().parents[1] / "backend/vision/rectified_roi.py"]},
                  training_image_sha256=[c["image_sha256"] for c in cases],
                  training_answers_sha256=sha(a.training / "merged_answers.json"),
                  implementation_sha256=sha(Path(__file__)), model_sha256=sha(a.output / "phase_context.pt"),
                  selection=selection, labels_used_to_fit="Previous merged manual annotations only",
                  physical_scale_certified=False, control_authorized=False)
    write(a.output / "frozen_model.json", frozen)
    # Evaluation answers are read only after model/threshold are fixed and persisted.
    evaluation = read(a.answers)
    if validate(evaluation, read(a.package / "blank_answers.json"))["status"] != "ready_to_score":
        raise ValueError("Incomplete evaluation answers")
    key = read(a.package / "key_keep_closed.json")
    rows, gallery = [], []
    old_hashes = set(frozen["training_image_sha256"])
    for entry, answer in zip(key, evaluation["images"]):
        source = dict(entry["source"], id=entry["id"])
        if source["image_sha256"] in old_hashes:
            raise ValueError("Evaluation image overlaps training")
        if answer["frame_status"] == "uncertain" or any(o["kind"] != "complete" for o in answer["objects"]):
            continue
        case = load_case(source, answer)
        probability = forest.predict(case["features"])
        row = dict(method="context_phase", **measure(probability, case, selected))
        rows.append(row)
        bounded = refine_shadow_with_context(source["shadow"], row["intervals"], case["gray"].shape[1])
        for method in ("baseline", "shadow", "bounded_context_refinement"):
            predicted = bounded if method == "bounded_context_refinement" else source[method]
            rows.append(dict(id=case["id"], q1=case["q1"], method=method, status=answer["frame_status"],
                truth=row["truth"], intervals=predicted, **match_intervals(predicted, row["truth"]),
                endpoint_errors_px=endpoint_errors(predicted, row["truth"])))
        canvas = cv2.cvtColor(case["gray"], cv2.COLOR_GRAY2BGR)
        canvas = cv2.resize(canvas, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
        for pairs, colour in ((row["truth"], (255, 180, 0)), (row["intervals"], (0, 255, 0))):
            for left, right in pairs:
                cv2.rectangle(canvas, (int(left * 2), 0), (int(right * 2), canvas.shape[0]-1), colour, 1)
        ok, encoded = cv2.imencode(".png", canvas)
        if not ok:
            raise ValueError("Preview encoding failed")
        gallery.append(f'<p>{case["id"]} Q{case["q1"]:g}: TP={row["tp"]}, FP={row["fp"]}, FN={row["fn"]}</p><img src="data:image/png;base64,'
                       + base64.b64encode(encoded).decode("ascii") + '">')
    methods = ("baseline", "shadow", "context_phase", "bounded_context_refinement")
    summary = [dict(method=m, **aggregate([r for r in rows if r["method"] == m])) for m in methods]
    by_flow = [dict(q1=q, method=m, **aggregate([r for r in rows if r["q1"] == q and r["method"] == m]))
               for q in sorted({r["q1"] for r in rows}) for m in methods]
    paired = paired_length_errors(rows)
    write(a.output / "results.json", dict(summary=summary, by_flow=by_flow, images=rows, paired_length_comparison=paired,
          evaluation_answers_sha256=sha(a.answers), frozen_model_sha256=sha(a.output / "frozen_model.json"),
          evaluation_package_sha256=sha(a.package / "key_keep_closed.json"),
          control_authorized=False, physical_scale_certified=False,
          limits="Evaluation labels previously scored other models and motivated this research; reused benchmark, not a new blind acceptance. Learned occupancy is not proof of a severed neck. Subpixel probability crossings are not metrologically certified meniscus fits. Conditional endpoint errors exclude FP/FN, which are separately retained."))
    write(a.output / "training_oof.json", held)
    (a.output / "report.html").write_text('<meta charset="utf-8"><title>二维上下文识别</title><h1>二维上下文液滴候选：离线复用评测</h1>'
        f'<p>蓝色为人工，绿色为新候选。旧标注中{len(cases)}张可用图用于按流量留出选择，整图不确定项排除；新28张只评分。该批答案已评过旧模型，不能视为新的盲验收。</p><pre>'
        + html.escape(json.dumps(dict(summary=summary, same_object_comparison=paired), ensure_ascii=False, indent=2))
        + '</pre>' + ''.join(gallery), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "package", "answers", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
