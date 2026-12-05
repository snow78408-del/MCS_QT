"""Check frozen Route 1 refinements on additional November 26 original frames."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.dino_gray_review import DinoGrayReviewer
from backend.vision.route1_recognition import Route1RecognitionSession
from tools.benchmark_chapter2_recognition import read, write
from tools.benchmark_chapter2_route1_dino import fit_bank, frame_replay, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("archive", "bundle", "head", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    model, weights = load_yolo_bundle(args.bundle)
    metadata = read(args.bundle)
    reviewer = DinoGrayReviewer(
        args.head, backbone_sha256=metadata["components"]["dino_backbone"]["sha256"],
        image_size=model.classifier.encoder.image_size, corroborate=True,
    )
    manifest = args.archive / "known.json"
    rows = [
        row for row in read(manifest)
        if row["day"] == "20261126" and not row.get("partial_positive") and row.get("q1") is not None
        and row.get("t") is not None and row.get("walls") and row.get("session")
        and row["chip_group"].startswith("private_chip_20261126")
    ]
    fitting_sources = set(reviewer.metadata["fit_source_sha256"] + reviewer.metadata["select_source_sha256"])
    if "20261126" in reviewer.metadata["training_days"] + reviewer.metadata["threshold_selection_days"]:
        raise ValueError("November 26 must be separate from training and threshold selection by day")
    out = {}
    for chip in sorted({row["chip_group"] for row in rows}):
        group = [dict(r, cohort="additional_1126") for r in rows if r["chip_group"] == chip]
        for row in group:
            row["flow_direction"] = read(Path(row["session"]) / "effective_plan.json")["flow_direction"]
        flows = {row["flow_direction"] for row in group}
        if len(flows) != 1:
            raise ValueError(f"Conflicting flow directions within {chip}")
        flow = flows.pop()
        startup = sorted([r for r in group if r["q1"] == 30 and r["references"]], key=lambda r: r["t"])
        test = sorted([r for r in group if r["q1"] != 30], key=lambda r: (r["q1"], r["t"]))
        if {r["source_sha256"] for r in group} & fitting_sources:
            raise ValueError(f"Fitting frame in {chip}")
        bank, boot = fit_bank(model, chip, flow, startup)
        if bank is None or not test:
            raise ValueError(f"Missing disjoint reference or score cohort for {chip}")
        detector = model.new_session()
        detector.metadata["flow_direction"] = flow
        session = Route1RecognitionSession(detector, bank, reviewer, optics=None)
        records = [frame_replay(model, row, bank, flow, session) for row in test]
        entry = dict(flow_direction=flow, bank=boot, summary=summarize(records))
        write(args.output / f"{chip}.json", dict(entry, records=records))
        out[chip] = entry
        print(chip, len(test), entry["summary"]["arms"]["physics_chip_dino_and_trained_head"]["matched"], flush=True)
    write(args.output / "summary.json", out)
    write(args.output / "provenance.json", dict(
        model_weights=weights, head_sha256=_sha(args.head), source_manifest_sha256=_sha(manifest),
        code_sha256=_sha(Path(__file__)), training_day_disjoint=True,
        source_disjoint_with_startup=True, scope="retrospective archive extension",
    ))


if __name__ == "__main__":
    main()
