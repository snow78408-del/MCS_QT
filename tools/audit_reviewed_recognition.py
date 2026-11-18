"""Repeatable source-image recognition audit against explicit complete-object references."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.model_bundle import load_reviewed_bundle
from backend.vision.review_coordinates import bounded_channel_view, source_channel_length_ratios


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_original(path: Path) -> np.ndarray:
    gray = np.load(path, allow_pickle=False) if path.suffix.lower() == ".npy" else cv2.imread(str(path), 0)
    if (
        gray is None
        or gray.ndim != 2
        or min(gray.shape) < 8
        or gray.dtype.kind not in "uif"
        or not np.isfinite(gray).all()
    ):
        raise ValueError("Finite grayscale original required: " + str(path))
    return gray


def compare(intervals: list, references: list, width: int, excluded=()) -> dict:
    """One-to-one matches; count extra proposals instead of hiding them."""
    if any(not 0 < a < b < width - 1 or any(min(b, d) > max(a, c) for c, d in excluded) for a, b in references):
        raise ValueError("reference bodies must be complete and inside the declared scoring scope")
    # Match complete references before masking unlabelled regions. A candidate
    # that overshoots an uncertain boundary still has a measurable endpoint
    # error and must not vanish from both recall and size scoring.
    usable = list(intervals)
    overlap = np.array(
        [[max(0.0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c)) for c, d in usable] for a, b in references]
    ).reshape(len(references), len(usable))
    pairs = []
    if overlap.size:
        ii, jj = linear_sum_assignment(1 - overlap)
        pairs = [(int(i), int(j)) for i, j in zip(ii, jj) if overlap[i, j] >= 0.5]
    matches = [
        dict(
            reference=references[i],
            prediction=usable[j],
            endpoint_mae_px=float(np.mean(abs(np.asarray(references[i]) - usable[j]))),
            signed_relative_length_error=float(
                (usable[j][1] - usable[j][0]) / (references[i][1] - references[i][0]) - 1
            ),
        )
        for i, j in pairs
    ]
    extras = [
        p
        for j, p in enumerate(usable)
        if j not in {b for _, b in pairs} and not any(min(p[1], d) > max(p[0], c) for c, d in excluded)
    ]
    return dict(
        reference_count=len(references),
        matched=len(pairs),
        missed=len(references) - len(pairs),
        extra=len(extras),
        matches=matches,
        missed_references=[p for i, p in enumerate(references) if i not in {a for a, _ in pairs}],
        extra_predictions=extras,
        predictions_excluded_from_scoring=len(intervals) - len(pairs) - len(extras),
        width_px=width,
    )


def aggregate(rows: list[dict]) -> dict:
    n = sum(r["reference_count"] for r in rows)
    tp = sum(r["matched"] for r in rows)
    fp = sum(r["extra"] for r in rows)
    matches = [m for r in rows for m in r["matches"]]
    errors = np.array([m["signed_relative_length_error"] for m in matches])
    accurate = int(np.count_nonzero(abs(errors) <= 0.1 + 1e-12))
    return dict(
        frames=len(rows),
        reference_count=n,
        matched=tp,
        missed=n - tp,
        extra=fp,
        recall=tp / n if n else None,
        precision=tp / (tp + fp) if tp + fp else None,
        length_error_tolerance_fraction=0.1,
        accurate_measurements=accurate,
        measurement_precision=accurate / (tp + fp) if tp + fp else None,
        measurement_recall=accurate / n if n else None,
        endpoint_mae_px=float(np.mean([m["endpoint_mae_px"] for m in matches])) if matches else None,
        median_absolute_relative_length_error=float(np.median(abs(errors))) if len(errors) else None,
        p95_absolute_relative_length_error=float(np.percentile(abs(errors), 95)) if len(errors) else None,
        mean_signed_relative_length_error=float(np.mean(errors)) if len(errors) else None,
        undersized_more_than_10_percent=int(np.count_nonzero(errors < -0.1)),
        oversized_more_than_10_percent=int(np.count_nonzero(errors > 0.1)),
    )


def run(manifest: Path, bundle: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    records = json.loads(manifest.read_text(encoding="utf-8"))
    model, sources = load_reviewed_bundle(bundle)
    protocol = dict(
        reference_manifest=str(manifest),
        reference_sha256=sha(manifest),
        model_sources=sources,
        reference_kind="manifest-defined optical references, not physical diameter truth",
        hardware_operations=0,
    )
    repo = Path(__file__).resolve().parents[1]
    code = [
        Path(__file__),
        *[
            repo / "backend/vision" / name
            for name in [
                "model_review.py",
                "unclosed_structure.py",
                "reference_endpoints.py",
                "model_bundle.py",
                "review_coordinates.py",
                "recognition_feedback.py",
                "recognition_preprocess.py",
                "learned_phase.py",
                "endpoint_review_policy.py",
                "endpoint_shadow.py",
                "rectified_roi.py",
            ]
        ],
    ]
    protocol["code_sha256"] = {str(p.relative_to(repo)): sha(p) for p in code}
    for p in code:
        destination = output / "frozen_source" / p.relative_to(repo)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(p.read_bytes())
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    results = []
    panels = []
    for row in records:
        source = Path(row["source"])
        if sha(source) != row["source_sha256"]:
            raise ValueError("source image changed")
        gray = load_original(source)
        view, transform, _ = bounded_channel_view(gray, row["walls"])
        started = perf_counter()
        result = model.predict(view, ignored_ranges=row.get("ignored_ranges", []))
        processing_ms = (perf_counter() - started) * 1000.0
        metrics = compare(result["intervals"], row["references"], view.shape[1], row.get("scoring_excluded_ranges", []))
        results.append(
            dict(
                q1=row["q1"],
                target_s=row["target_s"],
                source=str(source),
                **metrics,
                source_channel_length_ratios=source_channel_length_ratios(result["intervals"], transform, view.shape),
                reference_channel_length_ratios=source_channel_length_ratios(row["references"], transform, view.shape),
                processing_ms=processing_ms,
                prediction=result,
            )
        )
        display = cv2.cvtColor(cv2.normalize(view, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR)
        display_width = 1040
        axial_scale = display_width / view.shape[1]
        display = cv2.resize(display, (display_width, 96))
        panel = np.full((244, 1060, 3), 245, np.uint8)
        for color, intervals, start in [
            ((255, 255, 0), row["references"], 24),
            ((0, 180, 255), result["intervals"], 140),
        ]:
            shown = display.copy()
            for a, b in intervals:
                cv2.rectangle(shown, (round(a * axial_scale), 0), (round(b * axial_scale), 95), color, 1)
            panel[start : start + 96, :display_width] = shown
        cv2.putText(
            panel,
            f"Q{row['q1']} t{row['target_s']:g}: reference | "
            + row.get("annotation_source", "reference provenance in manifest")[:85],
            (4, 18),
            0,
            0.4,
            (0, 0, 0),
            1,
        )
        cv2.putText(
            panel,
            f"Model candidates | misses {metrics['missed']} extras {metrics['extra']}; full transverse extent shown",
            (4, 136),
            0,
            0.42,
            (0, 0, 0),
            1,
        )
        panels.append(panel)
        print(
            json.dumps(
                dict(
                    q1=row["q1"],
                    time=row["target_s"],
                    matched=metrics["matched"],
                    missed=metrics["missed"],
                    extra=metrics["extra"],
                )
            ),
            flush=True,
        )
    summary = aggregate(results)
    summary["processing_p95_ms"] = float(np.percentile([r["processing_ms"] for r in results], 95))
    per_q = {str(q): aggregate([r for r in results if r["q1"] == q]) for q in sorted({r["q1"] for r in results})}
    disjoint = not ({r["source_sha256"] for r in records} & set(model.metadata.get("training_image_sha256", [])))
    evaluated = {r["source_sha256"] for r in records}
    training_sources = dict(
        endpoint=model.metadata.get("training_image_sha256"),
        cnn=getattr(getattr(model, "cnn", None), "training_image_sha256", None),
        dino=getattr(getattr(model, "classifier", None), "metadata", {}).get(
            "training_image_sha256",
            getattr(getattr(model, "classifier", None), "metadata", {}).get("train_image_sha256"),
        ),
    )
    overlaps = {
        name: sorted(evaluated & set(values)) if isinstance(values, list) else None
        for name, values in training_sources.items()
    }
    all_disjoint = (
        False
        if any(v for v in overlaps.values() if v is not None)
        else None
        if any(v is None for v in overlaps.values())
        else True
    )
    payload = dict(
        summary=summary,
        per_q=per_q,
        records=results,
        disjoint_from_endpoint_training=disjoint,
        model_training_overlap=overlaps,
        disjoint_from_model_training=all_disjoint,
        physical_size_validated=False,
        hardware_operations=0,
    )
    (output / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    for start in range(0, len(panels), 7):
        cv2.imwrite(str(output / f"overlay_{start // 7}.png"), np.vstack(panels[start : start + 7]))
    if sha(manifest) != protocol["reference_sha256"] or any(sha(Path(p)) != s for p, s in sources.items()):
        raise ValueError("model or reference changed during audit")
    if protocol["code_sha256"] != {str(p.relative_to(repo)): sha(p) for p in code}:
        raise ValueError("audit code changed; completion withheld")
    (output / "completion.json").write_text(json.dumps(dict(completed=True, hardware_operations=0)), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.manifest, args.bundle, args.output)), flush=True)


if __name__ == "__main__":
    main()
