"""Shared, device-free research I/O; outputs never authorize measurement."""
from __future__ import annotations

import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import cv2
import numpy as np


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def new_output(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=False)
    return path


def load_image(record: dict) -> np.ndarray:
    path = Path(record["image"])
    if sha256(path) != record["sha256"]:
        raise ValueError("Source image hash mismatch")
    image = np.load(path, allow_pickle=False) if path.suffix.lower() == ".npy" else cv2.imread(str(path), 0)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("Expected original Mono8 image")
    return image


def model_identity(directory: Path) -> dict:
    """Record actual local weights/configs, not just a mutable model name."""
    files = sorted(p for p in directory.rglob("*") if p.is_file()
                   and p.suffix in {".json", ".safetensors"} and ".cache" not in p.parts)
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("Local safetensors model required; download explicitly before running")
    return {str(p.relative_to(directory)): sha256(p) for p in files}


def validate_records(records: list[dict]) -> None:
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Nonempty records with unique IDs required")
    if any(not r.get("group") or not r.get("sha256") for r in records):
        raise ValueError("Group and source hash required")


def provenance(*sources: str) -> dict:
    root = Path(__file__).resolve().parents[1]
    packages = {}
    for name in ("numpy", "opencv-python", "torch", "torchvision", "transformers", "chronos-forecasting"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(source_sha256={name: sha256(root/name) for name in sources}, packages=packages,
                hardware_requested=False, control_authorized=False)
