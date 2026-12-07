"""Read and seal the December 5 offline experiments without touching live state."""
from __future__ import annotations

import json
import os
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterable

import cv2
import numpy as np

from backend.vision.default_recognition import _sha as digest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r"E:\MCS_QT_Data")
ANALYSIS = DATA / "analysis"
EXPERIMENTS = DATA / "experiments"
SCALE_FILE = DATA / "calibrations/hikrobot_stage_micrometer_20261204_213025/micrometer_scale_measurement.json"
CHIP_A = EXPERIMENTS / "chapter3_generation_location_20261204_184820"
CHIP_B = EXPERIMENTS / "new_chip_generation_private_20261204_204013"
GENERATION = EXPERIMENTS / "fixed_flow_generation_20261204_183437"
OBSERVATION = EXPERIMENTS / "fixed_flow_observation_20261204_183950"
DEFAULT_REGISTRY = DATA / "recognition/default.json"
ROUTE_PROTOCOL = ANALYSIS / "chapter2_route1_closeout_20261203_152732/three_chip_protocol.json"


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path: Path, value: Any) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def scale() -> tuple[float, float]:
    receipt = read(SCALE_FILE)
    return float(receipt["pixel_to_micron"]), float(receipt["uncertainty_um_per_px"])


def manifest_rows(capture: Path) -> list[dict[str, Any]]:
    with (capture / "frame_manifest.ndjson").open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def evenly_spaced(rows: list, count: int) -> list:
    if count < 1:
        raise ValueError("Positive sample count required")
    if len(rows) <= count:
        return list(rows)
    return [rows[index] for index in np.linspace(0, len(rows) - 1, count, dtype=int)]


def grayscale(path: Path) -> np.ndarray:
    gray = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Unable to decode {path}")
    return gray


def png(path: Path, image: np.ndarray) -> None:
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Unable to encode {path}")
    with path.open("xb") as stream:
        stream.write(data.tobytes())


def hashes(paths: Iterable[Path]) -> dict[str, str]:
    return {str(path): digest(path) for path in sorted(set(paths))}


def json_sha256(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()


def offline_models(output: Path) -> None:
    os.environ.update(YOLO_CONFIG_DIR=str(output / "yolo_runtime"), YOLO_AUTOINSTALL="false",
                      YOLO_OFFLINE="true", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(1)


def seal(output: Path, *, code: Iterable[Path], inputs: dict[str, str],
         linked_archive: Path | None = None) -> str:
    """Publish the manifest last; its existence marks a completed package."""
    final = output / "manifest.json"
    if final.exists():
        raise FileExistsError(final)
    if linked_archive is not None and (
            linked_archive.parent.resolve() != output.resolve() or linked_archive.name == final.name):
        raise ValueError("The linked archive must be a sibling of manifest.json")
    files = {path.relative_to(output).as_posix(): digest(path) for path in sorted(output.rglob("*"))
             if path.is_file() and path != linked_archive}
    manifest = dict(hardware_operations=0, inputs=inputs, code=hashes(code), outputs=files)
    if linked_archive is not None:
        archive = read(linked_archive)
        archive.pop("manifest_sha256", None)
        # Omitting the backlink from this digest breaks the circular dependency
        # while sealing every other field in the calibration.
        manifest["manifest_linked_outputs"] = {
            linked_archive.name: {"canonical_sha256_without_manifest_sha256": json_sha256(archive)}}
    with TemporaryDirectory(dir=output, prefix=".seal-") as temporary:
        staging = Path(temporary)
        manifest_temp = staging / final.name
        write(manifest_temp, manifest)
        manifest_hash = digest(manifest_temp)
        if linked_archive is not None:
            archive_temp = staging / linked_archive.name
            write(archive_temp, dict(archive, manifest_sha256=manifest_hash))
            archive_temp.replace(linked_archive)
        manifest_temp.rename(final)
    return manifest_hash
