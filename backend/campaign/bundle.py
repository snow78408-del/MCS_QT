"""Immutable, atomic, hash-bound campaign audit bundle writer (never overwrites)."""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import CampaignProtocol

RESERVED_BUNDLE_FILES = frozenset({"protocol.json", "result.json", "manifest.json"})


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return _sha256_bytes(raw)


def write_campaign_bundle(
    output_dir: str | Path,
    protocol: CampaignProtocol,
    result: dict[str, Any],
    *,
    git_sha: str,
    extra_files: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Validate inputs, stage into a same-volume temp dir, and atomically publish."""
    target = Path(output_dir)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty campaign directory: {target}")

    validated_extras: list[tuple[str, dict[str, Any]]] = []
    seen_names: set[str] = set()
    for filename, payload in (extra_files or {}).items():
        safe_name = Path(filename).name
        if not safe_name or safe_name != str(filename):
            raise ValueError(f"Extra artifact filename must be a plain single-segment name: {filename!r}")
        if safe_name in RESERVED_BUNDLE_FILES:
            raise ValueError(f"Reserved bundle filename: {safe_name}")
        if safe_name in seen_names:
            raise ValueError(f"Duplicate extra bundle filename: {safe_name}")
        seen_names.add(safe_name)
        validated_extras.append((safe_name, payload))

    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.parent / f".staging_{target.name}_{uuid.uuid4().hex}"
    staging.mkdir(parents=True, exist_ok=False)
    try:
        digests: dict[str, str] = {}
        digests["protocol.json"] = _write_json(staging / "protocol.json", protocol.to_dict())
        digests["result.json"] = _write_json(staging / "result.json", result)
        for safe_name, payload in validated_extras:
            digests[safe_name] = _write_json(staging / safe_name, payload)

        manifest = {
            "schema": "mcs-campaign-bundle-v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_id": protocol.protocol_id,
            "protocol_sha256": protocol.protocol_sha256(),
            "paper_track": protocol.paper_track,
            "mode": protocol.mode,
            "chip_id": protocol.chip_id,
            "git_sha": git_sha,
            "calibration_sha256": protocol.calibration_sha256,
            "model_bundle_sha256": protocol.model_bundle_sha256,
            "physical_scale_verified": protocol.physical_scale_verified,
            "files_sha256": digests,
        }
        _write_json(staging / "manifest.json", manifest)

        if target.exists():
            # Target existed as an empty directory; remove it right before atomic rename.
            target.rmdir()
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return target / "manifest.json"
