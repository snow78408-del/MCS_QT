"""Replay source-bound raw frames through the actual asynchronous observer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.config import DetectorConfig
from backend.vision.model_bundle import load_reviewed_bundle
from backend.vision.online_observer import OnlineDropletObserver


def read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


class DelayedReview:
    def __init__(self, model, seconds: float):
        self.model = model
        self.metadata = model.metadata
        self.seconds = seconds

    def prepare(self, image, *, ignored_ranges):
        return self.model.prepare(image, ignored_ranges=ignored_ranges)

    def review(self, image, prepared):
        threading.Event().wait(self.seconds)
        return self.model.review(image, prepared)


def replay_run(model, sources: dict, run: dict, output: Path) -> dict:
    frames = []
    for row in run["frames"]:
        path = Path(row["image"])
        if digest(path) != row["sha256"]:
            raise ValueError("Replay source changed")
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError("Replay original could not be read")
        frames.append((row, image))
    if not frames or any(b[0]["offset_s"] <= a[0]["offset_s"] for a, b in zip(frames, frames[1:])):
        raise ValueError("Strictly increasing replay source times required")
    reference = cv2.imread(run["reference_image"], cv2.IMREAD_GRAYSCALE)
    mask = cv2.imread(run["artifact_mask"], cv2.IMREAD_GRAYSCALE)
    if reference is None or mask is None:
        raise ValueError("Explicit raw geometry reference and artifact mask required")
    fault = run.get("fault", "none")
    if fault not in ("none", "geometry_shift", "review_delay"):
        raise ValueError("Unknown replay fault")
    active_model = DelayedReview(model, 2.0) if fault == "review_delay" else model
    worker = OnlineDropletObserver(
        directory=output,
        detector_config=DetectorConfig(),
        walls=run["walls"],
        scale=1.0,
        reference=reference,
        reference_patch=run["reference_patch_px"],
        reviewed_model=active_model,
        artifact_mask=mask,
        flow_direction=run["flow_direction"],
        model_sources=sources,
    )
    late = []
    worker.start()
    origin = time.monotonic() + 0.1
    worker.set_workpoint(float(run["q1"]), float(run["q2"]), origin)
    last_id = 0
    try:
        for row, original in frames:
            due = origin + row["offset_s"]
            threading.Event().wait(max(0.0, due - time.monotonic()))
            late.append(time.monotonic() - due)
            image = original
            if fault == "geometry_shift" and 2.0 <= row["offset_s"] < 5.0:
                image = np.roll(original, 5, axis=1)
            last_id = int(row["hardware_frame_id"])
            worker.submit(SimpleNamespace(image=image, hardware_frame_id=last_id, host_monotonic_timestamp=due))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            worker.check()
            latest = worker.snapshot()
            if latest is not None and latest["hardware_frame_id"] == last_id:
                break
            threading.Event().wait(0.01)
        else:
            raise RuntimeError("Online replay did not complete its newest source frame")
    finally:
        worker.close()
    rows = [
        json.loads(line) for line in (output / "online_measurements.ndjson").read_text(encoding="utf-8").splitlines()
    ]
    duration = float(frames[-1][0]["offset_s"] - frames[0][0]["offset_s"])
    latency = [row["latency_ms"] for row in rows]
    prepared = [row["fast_processing_ms"] for row in rows]
    assert all(b["hardware_frame_id"] > a["hardware_frame_id"] for a, b in zip(rows, rows[1:]))
    assert all(not row["valid"] or row["latency_ms"] <= 1500 for row in rows)
    assert all(row["physical_accuracy_validated"] is False for row in rows)
    source_by_id = {int(row["hardware_frame_id"]): row for row, _ in frames}
    for row in rows:
        source = source_by_id[row["hardware_frame_id"]]
        row["source_image"] = source["image"]
        row["source_sha256"] = source["sha256"]
        assert abs(row["capture_monotonic"] - origin - source["offset_s"]) < 1e-8
    write(output / "source_bound_measurements.json", rows)
    periods = worker.periods()
    write(output / "feedback_periods.json", periods)
    result = dict(
        name=run["name"],
        q1=run["q1"],
        fault=fault,
        submitted=len(frames),
        source_duration_s=duration,
        reviewed=len(rows),
        valid=sum(row["valid"] for row in rows),
        geometry_rejected=sum(not row["geometry_valid"] for row in rows),
        stale_rejected=sum(row["reason"] == "reviewed_measurement_stale" for row in rows),
        review_rate_hz=len(rows) / duration,
        latency_median_ms=float(np.median(latency)),
        latency_p95_ms=float(np.percentile(latency, 95)),
        latency_max_ms=max(latency),
        fast_median_ms=float(np.median(prepared)),
        fast_p95_ms=float(np.percentile(prepared, 95)),
        scheduler_p95_ms=float(1000 * np.percentile(late, 95)),
        dino_crop_calls=sum(row["model_calls"].get("dino_crops", 0) for row in rows),
        completed_frame_source_hashes_verified=True,
        conditional_only=True,
        completed_periods=len(periods),
        valid_complete_periods=sum(
            period["complete"] and period["invalid_fraction"] <= 0.1 and period["mean_um"] is not None
            for period in periods
        ),
        real_hardware_operations=0,
        **worker.summary(),
    )
    write(output / "summary.json", result)
    return result


def run(args):
    manifest = read(args.manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    model, sources = load_reviewed_bundle(args.model_bundle)
    paths = [
        Path(__file__),
        args.manifest,
        args.model_bundle,
        Path("backend/vision/online_observer.py"),
        Path("backend/vision/model_review.py"),
        Path("backend/vision/model_bundle.py"),
        Path("backend/vision/reference_endpoints.py"),
    ]
    source_hashes = {str(path.resolve()): digest(path) for path in paths}
    write(
        args.output / "protocol_before_replay.json",
        dict(
            source_sha256=source_hashes,
            model_source_sha256=sources,
            replay_intent="source-paced raw images through online worker threads",
            accuracy_truth="existing reference labels evaluated separately",
            actual_device_operations=0,
        ),
    )
    results = []
    for item in manifest["runs"]:
        result = replay_run(model, sources, item, args.output / item["name"])
        results.append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
    assert all(digest(Path(path)) == value for path, value in source_hashes.items())
    write(
        args.output / "completion.json",
        dict(
            completed=True,
            runs=results,
            source_bindings_verified=True,
            real_hardware_operations=0,
            physical_measurement_accepted=False,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--model-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
