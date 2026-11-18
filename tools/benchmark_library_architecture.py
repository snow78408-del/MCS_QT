"""Read-only historical replay and independent synthetic architecture ablations."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.runtime_paths import user_data_dir
from backend.pid_control.model_library.models import ResponseExperiment, digest
from backend.pid_control.model_library.offline_benchmark import (
    markdown_report, run_simulation_benchmark, simulation_protocol,
)
from backend.pid_control.model_library.offline_replay import evaluate_causal_replay


def write_new(path: Path, payload: dict) -> None:
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def read_shared_records(path: Path) -> list[ResponseExperiment]:
    # Read-only SQLite URI prevents creating a new empty database or changing
    # production model versions during a research comparison.
    db = sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=ro", uri=True)
    try:
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("unsupported response-library schema")
        rows = db.execute("SELECT payload FROM experiments WHERE scope='shared' ORDER BY id").fetchall()
    finally:
        db.close()
    return [ResponseExperiment.from_mapping(json.loads(row[0])) for row in rows]


def source_hashes() -> dict:
    root = Path(__file__).resolve().parents[1]
    files = [root / "tools" / "benchmark_library_architecture.py", *sorted(
        (root / "backend" / "pid_control" / "model_library").glob("*.py")),
        *[root / name for name in ("backend/runtime_paths.py", "backend/pid_control/historical_adapter.py",
                                   "backend/optimization/wide_range.py", "backend/vision/plug_geometry.py")]]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=user_data_dir() / "models" / "response_library.sqlite3")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--section", choices=("all", "replay", "simulation"), default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 901])
    parser.add_argument("--duration-s", type=int, default=300)
    args = parser.parse_args(argv)
    protocol = simulation_protocol(seeds=tuple(args.seeds), duration_s=args.duration_s)
    records = read_shared_records(args.database) if args.section in {"all", "replay"} else []
    args.output.mkdir(parents=True, exist_ok=False)
    hashes = source_hashes()
    root = Path(__file__).resolve().parents[1]
    for name, hashed in hashes.items():
        payload = (root / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != hashed:
            raise ValueError("research source changed while freezing the experiment")
        destination = args.output / "frozen_source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(payload)
    # Save all cases, objectives, source fingerprints and data identities before
    # any result is generated. No ranking, hyperparameter search or promotion.
    write_new(args.output / "protocol.json", dict(protocol, requested_section=args.section,
              database=str(args.database.resolve()),
              data_hash=digest([asdict(r) for r in records]),
              admitted_ids=[r.record_id for r in records if r.eligible and r.role == "adaptation"],
              excluded_ids=[r.record_id for r in records if not r.eligible or r.role != "adaptation"],
              input_records=[asdict(r) for r in records], source_sha256=hashes,
              runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, sqlite=sqlite3.sqlite_version)))
    replay = simulation = None
    if args.section in {"all", "replay"}:
        replay = evaluate_causal_replay(records)
        write_new(args.output / "historical_replay.json", replay)
        print(json.dumps(dict(stage="historical_replay", available_curves=replay["available_curves"],
                              common_supported=len(replay["common_supported_curves"])), ensure_ascii=False), flush=True)
    if args.section in {"all", "simulation"}:
        simulation = run_simulation_benchmark(protocol)
        write_new(args.output / "simulation_results.json", simulation)
        print(json.dumps(dict(stage="synthetic_closed_loop", runs=len(simulation["runs"]),
                              summary=simulation["summary"]), ensure_ascii=False), flush=True)
    with (args.output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(markdown_report(replay, simulation))
    if source_hashes() != hashes:
        raise ValueError("research sources changed during evaluation; results are not a frozen comparison")
    write_new(args.output / "completion.json", dict(completed=True, hardware_requested=False,
              control_authorized=False, source_sha256=hashes,
              report=str((args.output / "report.md").resolve())))
    print(json.dumps(dict(report=str((args.output / "report.md").resolve()), hardware_requested=False)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
