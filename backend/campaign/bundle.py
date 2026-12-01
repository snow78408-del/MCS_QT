"""Immutable, hash-bound campaign audit bundle writer (never overwrites)."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import CampaignProtocol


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
    """Persist protocol, result, optional artifacts, and a SHA-256 manifest atomically."""
    target = Path(output_dir)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty campaign directory: {target}")
    target.mkdir(parents=True, exist_ok=True)

    digests: dict[str, str] = {}
    digests["protocol.json"] = _write_json(target / "protocol.json", protocol.to_dict())
    digests["result.json"] = _write_json(target / "result.json", result)
    for filename, payload in (extra_files or {}).items():
        safe_name = Path(filename).name
        if safe_name in {"protocol.json", "result.json", "manifest.json"}:
            raise ValueError(f"Reserved bundle filename: {safe_name}")
        digests[safe_name] = _write_json(target / safe_name, payload)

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
    _write_json(target / "manifest.json", manifest)
    return target / "manifest.json"
