"""Fit audited post-restart residual windows with independent episode checks."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.restart_identification import RestartObservation, fit_restart_response
from backend.pid_control.restart_response import RestartResidualModel
from backend.vision.review_dataset import sha256


def fit_file(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if payload.get("schema") != "audited-restart-windows-v1" or type(payload.get("synthetic_test_only")) is not bool:
        raise ValueError("explicit audited restart window schema and source kind required")
    rows = [RestartObservation(**row) for row in payload["windows"]]
    sources = {row.source: row.source_sha256 for row in rows}
    if any(not Path(row.source).is_file() or sha256(Path(row.source)) != row.source_sha256 for row in rows):
        raise ValueError("restart source missing or changed")
    report = fit_restart_response(rows)
    return dict(
        schema="restart-model-profile-v1",
        experimental_only=True,
        physical_performance_validated=False,
        synthetic_test_only=payload["synthetic_test_only"],
        model=report["model"],
        fit_report=report,
        input_sha256=sha256(path),
        sources=sources,
        windows=[asdict(r) for r in rows],
    )


def load_restart_profile(path: Path, *, allow_synthetic: bool = False) -> RestartResidualModel:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        payload.get("schema") != "restart-model-profile-v1"
        or payload.get("experimental_only") is not True
        or payload.get("physical_performance_validated") is not False
        or type(payload.get("synthetic_test_only")) is not bool
        or payload["synthetic_test_only"]
        and not allow_synthetic
    ):
        raise ValueError("source-bound experimental restart model required")
    rows = [RestartObservation(**row) for row in payload["windows"]]
    if any(not Path(row.source).is_file() or sha256(Path(row.source)) != row.source_sha256 for row in rows):
        raise ValueError("restart source missing or changed")
    verified = fit_restart_response(rows)
    if not verified["validation_passed"] or verified["model"] != payload["model"]:
        raise ValueError("restart candidate changed or failed independent validation")
    return RestartResidualModel(**verified["model"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = fit_file(args.records)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result["fit_report"]))


if __name__ == "__main__":
    main()
