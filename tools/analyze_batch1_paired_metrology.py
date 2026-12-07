"""Run the frozen Batch 1 offline analysis in a dedicated output directory."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.offline_sprint_io import (ANALYSIS, DEFAULT_REGISTRY, EXPERIMENTS, digest, read, scale, write)

OUTPUT = ANALYSIS / "batch1_paired_metrology_20261207"
DEFAULT_HASH = "64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc"
CAPTURES = {
    30: "new_chip_30_paired_20261207_162532",
    40: "new_chip_40_paired_20261207_163744",
    50: "new_chip_50_paired_20261207_164846",
    60: "new_chip_60_paired_20261207_170158",
    70: "new_chip_70_paired_20261207_171450",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generation", "phase-audit", "observation", "calibration", "report", "seal"))
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Independent directory under the analysis root")
    parser.add_argument("--refit-observation", action="store_true", help="Reuse stored raw circle fits from this batch")
    parser.add_argument("--observation-70-start-s", type=float, help="Start of the 70/20 steady window (default 100 s)")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.parent != ANALYSIS.resolve():
        parser.error("Output must be a direct child of the analysis directory")
    if (output / "manifest.json").exists():
        parser.error("The output is sealed; choose an independent directory")
    if args.observation_70_start_s is not None and not 0. <= args.observation_70_start_s < 180.:
        parser.error("The 70/20 observation steady window must start within [0, 180) s")
    if digest(DEFAULT_REGISTRY) != DEFAULT_HASH:
        raise ValueError("Frozen default registry hash changed")
    output.mkdir(exist_ok=True)
    (output / "overlays").mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(output / "matplotlib_runtime"))
    value, uncertainty = scale()
    if args.phase == "observation":
        import cv2
        from tools.batch1_metrology_observation import analyze_observation

        cv2.setNumThreads(1)
        destination = output / "observation_audit.json"
        cached = read(destination) if args.refit_observation else {}
        results = {}
        for q, name in CAPTURES.items():
            path = EXPERIMENTS / name / ("observation_180s" if q == 30 else "observation")
            start = args.observation_70_start_s if q == 70 else None
            results[q] = analyze_observation(path, output, q, value, cached=cached.get(str(q)), steady_start_s=start)
            print(q, results[q]["span_um"], results[q]["steady"].get("d1_um"), flush=True)
        results["30_partial"] = analyze_observation(
            EXPERIMENTS / CAPTURES[30] / "observation", output, 30, value, partial=True,
            cached=cached.get("30_partial"))
        if cached:
            staging = destination.with_suffix(".tmp")
            write(staging, results)
            staging.replace(destination)
        else:
            write(destination, results)
    elif args.phase == "generation":
        from tools.batch1_metrology_generation import analyze_generation
        from tools.offline_sprint_io import offline_models
        from tools.offline_sprint_vision import load_arms

        offline_models(output)
        old, candidate, head, model_hashes = load_arms()
        results = {}
        for q, name in CAPTURES.items():
            results[q] = analyze_generation(EXPERIMENTS / name / "generation", output, q, value, old, candidate, head)
            print(q, results[q]["wall"]["status"],
                  {arm: (value["nonempty_frames"], value["median"]) for arm, value in results[q]["arms"].items()},
                  flush=True)
        write(output / "generation_audit.json", dict(results=results, model_hashes=model_hashes))
        from tools.batch1_metrology_generation import refresh_dust_audit

        refresh_dust_audit(output)
    elif args.phase == "calibration":
        from tools.batch1_metrology_calibration import calibrate

        calibrate(output, value, uncertainty)
    elif args.phase == "phase-audit":
        from tools.batch1_metrology_generation import model_activity_audit

        model_activity_audit(output)
    elif args.phase == "report":
        from tools.batch1_metrology_report import render_report

        render_report(output)
    elif args.phase == "seal":
        from tools.batch1_metrology_calibration import seal_batch

        seal_batch(output, list(CAPTURES.values()), DEFAULT_HASH)


if __name__ == "__main__":
    main()
