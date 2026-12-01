"""Assemble source-bound historical size and attempt evidence for calibration replay."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean, stdev
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.steady_specialization import SteadyNode, _verify_generation
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter
from backend.vision.review_dataset import sha256
from tools.benchmark_first_action_mpc import read
from tools.benchmark_quality_calibration import GRID, WIDTH


def grid_flow(flow):
    q = tuple(flow)
    matches = [pair for pair in GRID if abs(pair[0] - q[0]) < .5 and abs(pair[1] - q[1]) < .01]
    if len(matches) != 1:
        raise ValueError(f"Flow is outside the prespecified replay grid: {q}")
    return matches[0]


class Cohort:
    def __init__(self, parent):
        self.sources = {}
        self.chips = defaultdict(dict)
        self.test_only = set()
        self.notes = {}
        framework = self.open(parent)["framework"]
        _verify_generation(framework, "shared-steady-framework-v1")
        self.domain, self.scope = framework["measurement_domain"], framework["quality_scope"]
        for row in framework["training_records"]:
            node = SteadyNode(**row)
            self.add(node.chip, node.flow, "usable", parent, node)

    def open(self, path):
        data = read(path)
        self.sources[str(path)] = sha256(path)
        return data

    def add(self, chip, flow, state, source, node=None):
        flow = tuple(flow)
        candidate = grid_flow(flow)
        if candidate in self.chips[chip]:
            raise ValueError(f"Duplicate historical attempt for {chip}: {candidate}")
        self.chips[chip][candidate] = dict(flow=candidate, recorded_flow=flow, state=state, source=str(source),
                                          node=asdict(replace(node, flow=candidate)) if node else None)


def verified_photos(rows, path_key, hash_key):
    hashes = set()
    for row in rows:
        path, digest = Path(row[path_key]), row[hash_key]
        if sha256(path) != digest:
            raise ValueError(f"Changed original frame: {path}")
        hashes.add(digest)
    if not hashes:
        raise ValueError("The optical record has no source frames")
    return tuple(sorted(hashes))


def node_from_windows(cohort, chip, flow, windows, hashes):
    ratios = [plug_length_px_from_equivalent_diameter(value, WIDTH, WIDTH) / WIDTH for value in windows]
    return SteadyNode(chip, cohort.domain, flow, mean(ratios), stdev(ratios) / math.sqrt(len(ratios)),
                      hashes, cohort.scope)


def capture_review(cohort, root, folder):
    path = root / folder / "measurement_review_inputs.json"
    raw = cohort.open(path)
    if not raw["completed"] or not raw["stop"]["verified"]:
        raise ValueError(f"Expected a completed pump capture: {path}")
    for stage in raw.get("stage_reports", []):
        if not stage["completed"]:
            continue
        flow = stage["q1"], stage["q2"]
        images = verified_photos(stage["review_frames"], "source_original_path", "source_original_sha256")
        windows = stage["tail_means_um"]
        passed = stage["stable_screen"] and len(windows) == 6 and all(value is not None for value in windows)
        node = node_from_windows(cohort, root.name, flow, windows, images) if passed else None
        cohort.add(root.name, flow, "usable" if node else "measurement_unresolved", path, node)


def reviewed_20261120(cohort, root):
    for suffix in ("", "_60_70"):
        path = root / f"private_capture_review{suffix}.json"
        reviewed = cohort.open(path)
        pending = cohort.open(root / f"capture_pending_review{suffix}.json")
        if (not reviewed["capture_complete"] or not reviewed["stop"]["verified"]
                or not pending["capture_completed"] or not pending["stop"]["verified"]):
            raise ValueError(f"Expected a complete source review: {path}")
        for review, stage in zip(reviewed["stages"], pending["stages"], strict=True):
            flow = tuple(review["actual_flows"])
            if flow != tuple(stage["actual_flows"]):
                raise ValueError(f"Mismatched readback in {path}")
            images = verified_photos(review["raw_cases"], "raw_path", "source_sha256")
            windows = stage["tail_window_means_um"]
            passed = review["stable_screen"] and len(windows) == 6 and all(v is not None for v in windows)
            node = node_from_windows(cohort, root.name, flow, windows, images) if passed else None
            cohort.add(root.name, flow, "usable" if node else "measurement_unresolved", path, node)


def collect(cohort, experiments):
    path = experiments / "private_chip_20261117_02" / "private_model_v1"
    records = cohort.open(path / "nodes.json")
    audit = cohort.open(path / "node_admission_audit.json")
    photos = cohort.open(path / "source_files.json")
    for node in map(lambda row: SteadyNode(**row), records):
        item, = (row for row in audit if tuple(row["actual_flow"]) == node.flow)
        for digest in node.source_sha256:
            if sha256(Path(photos[digest])) != digest:
                raise ValueError("Changed November 17 original")
        passed = item["formal_90_percent_quality_passed"]
        # This is a research-only private calibration of conditional optical size.
        normalized = replace(node, chip=path.parent.name, domain=cohort.domain, quality_scope=cohort.scope)
        cohort.add(path.parent.name, node.flow, "usable" if passed else "measurement_unresolved",
                   path / "node_admission_audit.json", normalized if passed else None)
    root = experiments / "private_chip_20261120_170615"
    reviewed_20261120(cohort, root)
    cohort.test_only.add(root.name)
    root = experiments / "private_chip_20261120_new_chip_02"
    for folder in ("capture_40_30_50", "capture_60_70"):
        capture_review(cohort, root, folder)
    cohort.test_only.add(root.name)
    cohort.notes[root.name] = "Archived six-window optical screen for replay only. Training was not authorized."

    for name in ("private_chip_20261126_new", "private_chip_20261126_replacement_02",
                 "private_chip_20261126_chapter4_new_03"):
        root = experiments / name
        path = root / "capture_30_50_40" / "measurement_review_inputs.json"
        raw = cohort.open(path)
        if not raw["stop"]["verified"]:
            raise ValueError(f"Missing stop verification: {path}")
        for stage in raw["stages"].values():
            flow = stage["actual_readbacks_ul_min"]
            if flow[0] is None:
                continue
            status = ("interrupted" if not stage["completed"] else
                      "quality_not_admitted" if stage.get("exploratory_temporal_screen") else "measurement_unresolved")
            cohort.add(name, flow, status, path)
        cohort.test_only.add(name)

    name = "private_chip_20261127_chapter4_new_03"
    root = experiments / name
    path = root / "private_scan_reviewed_result_v2.json"
    raw = cohort.open(path)
    bundle, = raw["models"]
    _verify_generation(bundle["model"], "private-steady-specialization-v1")
    confirmed = {}
    for node in map(lambda row: SteadyNode(**row), bundle["model"]["training_records"]):
        for digest in node.source_sha256:
            if sha256(Path(bundle["source_files"][digest])) != digest:
                raise ValueError("Changed November 27 original")
        confirmed[node.flow] = node
    for stage in raw["stations"]:
        flow = tuple(stage["readback"])
        node = confirmed.get(flow)
        if bool(stage["admitted_steady_fit"]) != (node is not None):
            raise ValueError("Inconsistent November 27 optical admission")
        state = "usable" if node else "measurement_unresolved" if stage["completed"] else "interrupted"
        cohort.add(name, flow, state, path, node)
    name = "private_chip_20261127_chapter4_new_01"
    path = experiments / name / "chip_junction_condition_disposition.json"
    record = cohort.open(path)
    for stage in record["excluded_windows"]:
        if stage["run"] != "capture_30_40_50":
            continue
        state = "condition_changed" if stage["setting"][0] == 40 else "measurement_unresolved"
        cohort.add(name, stage["setting"], state, path)
    name = "private_chip_20261127_chapter4_new_02"
    path = experiments / name / "private_scan_reviewed_result.json"
    raw = cohort.open(path)
    for stage in raw["stations"]:
        if not stage["admitted_steady_fit"]:
            cohort.add(name, stage["readback"], "measurement_unresolved", path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True, type=Path)
    parser.add_argument("--experiments", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    cohort = Cohort(args.parent)
    collect(cohort, args.experiments)
    result = dict(chips=[dict(chip=chip, donor_eligible=chip not in cohort.test_only,
                              note=cohort.notes.get(chip), attempts=list(rows.values()))
                         for chip, rows in sorted(cohort.chips.items())],
                  source_sha256=cohort.sources,
                  script_sha256=sha256(Path(__file__)), physical_diameter_validated=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
