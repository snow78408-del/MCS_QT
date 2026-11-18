"""Freeze and run synthetic-only private-library reuse comparisons; no device I/O."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import scipy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.pid_control.model_library.reuse_benchmark import reuse_protocol, reuse_report, run_reuse_benchmark
from tools.benchmark_library_architecture import source_hashes, write_new


def study_sources() -> dict[str, str]:
    hashes = source_hashes()
    hashes["tools/benchmark_private_reuse.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return hashes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[314, 159])
    parser.add_argument("--counts", nargs="+", type=int, default=[1, 5, 10, 20])
    parser.add_argument("--duration-s", type=int, default=300)
    args = parser.parse_args(argv)
    protocol = reuse_protocol(seeds=tuple(args.seeds), counts=tuple(args.counts), duration_s=args.duration_s)
    hashes = study_sources()
    args.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[1]
    for name, expected in hashes.items():
        payload = (root / name).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError("source changed during experiment freeze")
        target = args.output / "frozen_source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payload)
    write_new(args.output / "protocol.json", dict(protocol, source_sha256=hashes,
              runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__)))
    print("Frozen protocol; running synthetic workloads.", flush=True)
    result = run_reuse_benchmark(protocol)
    write_new(args.output / "results.json", result)
    with (args.output / "report.md").open("x", encoding="utf-8") as stream:
        stream.write(reuse_report(result))
    if study_sources() != hashes:
        raise ValueError("source changed during benchmark; completion withheld")
    write_new(args.output / "completion.json", dict(episode_runs=result["episode_runs"],
              source_unchanged=True, hardware_requested=False, control_authorized=False))
    print(f"Completed {result['episode_runs']} episodes: {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
