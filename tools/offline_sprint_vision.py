"""Shared source selection for the December 4 archived generation replays."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.dino_gray_review import DinoGrayReviewer
from backend.vision.rectified_measurement import precheck_wall_centering
from backend.vision.rectified_roi import rectify_channel_frame
from backend.vision.route1_recognition import Route1Optics, Route1RecognitionSession
from tools.offline_sprint_io import (
    CHIP_A, CHIP_B, DEFAULT_REGISTRY, ROUTE_PROTOCOL, digest, evenly_spaced, grayscale, manifest_rows, read, scale,
)


@dataclass(frozen=True)
class Stage:
    chip: Path
    capture: Path
    phase: str
    q1_label: int
    readback: tuple[float, float]
    metadata: dict
    tail: list[dict]
    selected: list[dict]
    geometry_path: Path
    walls: list[dict]

    def frame_path(self, row: dict) -> Path:
        return self.capture / row["image"]

    def rectify(self, raw: np.ndarray) -> np.ndarray:
        view = rectify_channel_frame(raw, self.walls)
        if view is None:
            raise ValueError(f"Cannot rectify {self.capture}/{self.phase}")
        return view

    def precheck(self) -> dict:
        raw = [grayscale(self.frame_path(row)) for row in evenly_spaced(self.tail, 9)]
        return precheck_wall_centering(raw, self.walls, auto_center=False)


def archived_stages(chip: Path, *, include_air: bool = True) -> list[Stage]:
    review = read(chip / "private_survey_review.json")
    attempts = review["attempts"] if chip == CHIP_A else review["ordered_attempts"]
    stages = []
    for entry in attempts:
        q1, _ = entry["requested"] if chip == CHIP_A else entry["requested_ul_min"]
        capture = chip / entry.get("batch", entry.get("source_batch"))
        label = entry.get("label") or {30: "target_0", 40: "reference", 50: "target_1",
                                        60: "Q1_60", 70: "Q1_70"}[round(q1)]
        if not include_air and chip == CHIP_A and label == "target_0":
            continue
        path = capture / "registered_geometry.json"
        walls = read(path)["walls"]
        session = read(capture / "session_summary.json")
        metadata = next(row for row in session["segments"] if row["label"] == label)
        flow = float(metadata["actual_q1"]), float(metadata["actual_q2"])
        reviewed = {int(path.stem.partition("_hw_")[2]) for path in
                    (capture / "online/review_source_frames").glob("epoch_*_hw_*.png")}
        tail = [r for r in manifest_rows(capture) if r["phase"] == label and 120 <= r["elapsed_s"] < 180]
        selected = [row for row in tail if row["hardware_frame_id"] in reviewed]
        if len(selected) != 30:
            raise ValueError(f"Expected 30 archived online selection frames at {capture}/{label}; got {len(selected)}")
        stages.append(Stage(chip, capture, label, round(q1), flow, metadata, tail, selected, path, walls))
    return stages


def load_arms() -> tuple:
    protocol = read(ROUTE_PROTOCOL)
    registry = read(DEFAULT_REGISTRY)
    if registry["bundle"] != protocol["baseline"] or digest(Path(registry["bundle"])) != registry["sha256"]:
        raise ValueError("Frozen baseline and research protocol disagree")
    old, old_hashes = load_yolo_bundle(Path(protocol["baseline"]))
    candidate, candidate_hashes = load_yolo_bundle(Path(protocol["candidate"]))
    head_path = Path(protocol["dino_head"])
    component_hashes = {**old_hashes, **candidate_hashes, str(head_path): digest(head_path)}
    if any(protocol["source_hashes"].get(path, sha) != sha for path, sha in component_hashes.items()):
        raise ValueError("Recognition component hash differs from the frozen optical protocol")
    bundle = read(Path(protocol["candidate"]))
    head = DinoGrayReviewer(
        head_path, backbone_sha256=bundle["components"]["dino_backbone"]["sha256"],
        image_size=candidate.classifier.encoder.image_size, corroborate=True,
        oil_gap_evidence="corroborated", guard_weak_body=True,
    )
    return old, candidate, head, component_hashes


def route_session(candidate, head, *, chip_id: str, view_references: list, flow_direction="right_to_left"):
    model = candidate.new_session()
    model.metadata.update(flow_direction=flow_direction, channel_width_um=50., um_per_px=scale()[0])
    return Route1RecognitionSession.from_verified_references(
        model, head, chip_id=chip_id, frames=view_references,
        optics=Route1Optics(cnn_endcap_guard=True, adaptive_endcap_evidence=True),
    )


def overlay_intervals(view: np.ndarray, result: dict) -> np.ndarray:
    canvas = cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)
    for row in result["candidate_reviews"]:
        if (row.get("dino_review_status") == "not_required_by_selection"
                and all(item[1] != "raw" for item in row.get("origins", []))):
            continue
        a, b = map(round, row["interval"])
        cv2.rectangle(canvas, (a, 1), (b, canvas.shape[0] - 2), (25, 70, 205), 1)
    for a, b in result["intervals"]:
        cv2.rectangle(canvas, (round(a), 1), (round(b), canvas.shape[0] - 2), (20, 210, 20), 1)
    return canvas
