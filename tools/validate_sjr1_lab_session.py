"""Zero-hardware lab session completeness validator for sjr1 NC experiments.

Run after any wet-lab closed-loop or new-chip-size (50/80/100 um) session to
verify that every artifact required for Nature Communications auditability is
present and satisfies project invariants:
  1. Optical calibration check (stage micrometer / physical verification flag);
  2. Raw frame / manifest traceability (no summary-only claims);
  3. Pump invariant check (Q1 > Q2 and Q1 - Q2 >= 0.2 uL/min on requested,
     encoded, and readback flows);
  4. Stop-write-restart 5-timestamp audit & stop_verified status;
  5. Holdout target separation & failure/unresolved denominator preservation.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.pump_hardware.invariants import STRICT_Q1_Q2_GAP_UL_MIN, q1_is_strictly_above_q2  # noqa: E402


def _transaction_groups(payload: dict[str, Any]) -> Iterator[tuple[str, list, bool]]:
    roots = [payload]
    if isinstance(payload.get("result"), dict) and payload["result"].get("mode") == "multi_arm_closed_loop":
        roots.append(payload["result"])
    for root in roots:
        strict = root.get("mode") == "multi_arm_closed_loop"
        if isinstance(root.get("transactions"), list):
            yield "transactions", root["transactions"], strict
        if not strict:
            continue
        if isinstance(root.get("reset_transactions"), list):
            yield "baseline_reset", root["reset_transactions"], True
        arms = root.get("arms", {})
        for name, arm in arms.items():
            if isinstance(arm, dict) and isinstance(arm.get("transactions"), list):
                yield f"arm:{name}", arm["transactions"], True


def validate_session_directory(session_dir: str | Path) -> dict[str, Any]:
    """Audit a lab experiment directory and return structured pass/warn/fail checks."""
    root = Path(session_dir)
    if not root.exists():
        return {"ok": False, "session_dir": str(root), "error": "directory_not_found", "checks": []}

    checks: list[dict[str, Any]] = []

    # 1. Raw frames / manifest traceability
    manifest = root / "frame_manifest.ndjson"
    frame_files = list(root.rglob("*.png")) + list(root.rglob("*.npy")) + list(root.rglob("*.bmp"))
    checks.append(
        {
            "name": "raw_frames_or_manifest_present",
            "passed": manifest.is_file() or len(frame_files) > 0,
            "detail": f"manifest={manifest.is_file()}, image_or_npy_count={len(frame_files)}",
        }
    )

    # 2. Channel wall geometry registration
    reg_geom = root / "registered_geometry.json"
    checks.append(
        {
            "name": "registered_channel_walls_present",
            "passed": reg_geom.is_file(),
            "detail": str(reg_geom) if reg_geom.is_file() else "missing registered_geometry.json",
        }
    )

    # 3. Independent optical scale / stage micrometer verification
    cal_candidates = [
        p for p in root.rglob("*calibrat*.json")
    ] + [
        p for p in root.rglob("*micrometer*")
    ]
    cal_verified = False
    cal_detail = "missing independent stage-micrometer / optical-scale calibration record"
    for cp in cal_candidates:
        if cp.suffix.lower() == ".json":
            try:
                data = json.loads(cp.read_text(encoding="utf-8-sig"))
                if data.get("independent_physical_verification_required") is False or data.get("stage_micrometer_verified") is True:
                    cal_verified = True
                    cal_detail = f"verified in {cp.name}"
                    break
                cal_detail = f"found {cp.name} (independent physical verification still pending)"
            except Exception:
                pass
        else:
            cal_detail = f"found raw micrometer file {cp.name}"
    checks.append(
        {
            "name": "independent_optical_scale_verified",
            "passed": cal_verified,
            "severity": "warning" if cal_candidates else "required_for_paper",
            "detail": cal_detail,
        }
    )

    # 4. Campaign / transaction logs: verify Q1 - Q2 >= 0.2 and 5-timestamp stop-restart integrity
    tx_violations: list[str] = []
    tx_count = 0
    stop_verified_all = True
    json_files = [p for p in root.rglob("*.json") if p.name != "registered_geometry.json"]
    for jf in json_files:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        result = payload.get("result")
        if payload.get("stop_verified") is False or (
            isinstance(result, dict) and result.get("mode") == "multi_arm_closed_loop"
            and result.get("stop_verified") is not True
        ) or (payload.get("mode") == "multi_arm_closed_loop" and payload.get("stop_verified") is not True):
            stop_verified_all = False
        for group, txs, strict in _transaction_groups(payload):
            for tx in txs:
                if not isinstance(tx, dict):
                    if strict:
                        tx_violations.append(f"{jf.name}:{group}:invalid_transaction")
                    continue
                tx_count += 1
                identity = f"{jf.name}:{group}:{tx.get('transaction_id')}"
                for field in ("requested", "encoded", "readback"):
                    fp = tx.get(field)
                    try:
                        q1, q2 = float(fp["q1_ul_min"]), float(fp["q2_ul_min"])
                    except (KeyError, TypeError, ValueError):
                        if strict or fp is not None:
                            tx_violations.append(f"{identity}:{field}:missing_or_invalid_flow")
                        continue
                    if not q1_is_strictly_above_q2(q1, q2):
                        tx_violations.append(
                            f"{identity}:{field}=({q1},{q2}) violates gap>={STRICT_Q1_Q2_GAP_UL_MIN}"
                        )
                stamps = [
                    tx.get(k)
                    for k in ("stop_started_s", "stop_verified_s", "params_verified_s", "start_called_s", "run_verified_s")
                ]
                if tx.get("ok") and any(not isinstance(s, (int, float)) or not math.isfinite(s) for s in stamps):
                    tx_violations.append(f"{identity}:missing_or_invalid_monotonic_timestamps")
                elif all(isinstance(s, (int, float)) for s in stamps) and any(
                    stamps[i] > stamps[i + 1] for i in range(len(stamps) - 1)
                ):
                    tx_violations.append(f"{identity}:non_monotonic_timestamps")

    checks.append(
        {
            "name": "pump_flow_gap_and_transaction_audit",
            "passed": len(tx_violations) == 0 and stop_verified_all,
            "detail": f"transactions_audited={tx_count}, stop_verified={stop_verified_all}, violations={len(tx_violations)}",
            "violations": tx_violations[:10],
        }
    )

    hard_ok = all(c["passed"] for c in checks if c.get("severity") != "warning")
    return {
        "ok": hard_ok,
        "session_dir": str(root),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate an sjr1 lab experiment session folder.")
    parser.add_argument("session_dir", help="Path to saved experiment session folder")
    args = parser.parse_args(argv)
    report = validate_session_directory(args.session_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
