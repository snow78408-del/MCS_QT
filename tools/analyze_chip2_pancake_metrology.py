"""Reproduce the Chip 2 offline pancake metrology and provenance package."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.offline_sprint_io import ANALYSIS, DEFAULT_REGISTRY, EXPERIMENTS, digest, scale

OUTPUT = ANALYSIS / "chip2_pancake_exposure_metrology_20261208"
REVIEW_OUTPUT = ANALYSIS / "chip2_pancake_exposure_metrology_20261208_m2_review"
DEFAULT_HASH = "64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc"
CAPTURES = {
    "30_80": ("30", "173655"), "40_80": ("40", "174424"),
    "50_80": ("50", "175342"), "50_40": ("50", "175342"), "50_20": ("50", "175342"),
    "60_80": ("60", "181049"), "70_80": ("70", "181806"),
}
INTERRUPTED = EXPERIMENTS / "new_chip_50_paired_20261208_175204"
DEPTHS = (45., 47., 48., 50., 52., 55.)


def capture(key, region):
    q, stamp = CAPTURES[key]
    exposure = key.split("_")[1]
    suffix = "" if exposure == "80" else f"_{exposure}us"
    return EXPERIMENTS / f"new_chip_{q}_paired_20261208_{stamp}" / f"{region}{suffix}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("generation", "observation", "calibration", "consistency",
                                          "drill", "report", "hash-inputs", "seal", "review"))
    args = parser.parse_args()
    if digest(DEFAULT_REGISTRY) != DEFAULT_HASH:
        raise ValueError("Default registry identity check failed")
    if args.phase == "review":
        from tools.chip2_pancake_delivery import deliver_review

        deliver_review(OUTPUT, REVIEW_OUTPUT)
        return
    if (OUTPUT / "manifest.json").exists():
        raise ValueError("Output is already sealed")
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "overlays").mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(OUTPUT / "matplotlib_runtime")
    factor, uncertainty = scale()
    if args.phase == "generation":
        from tools.chip2_pancake_generation import run_generation
        run_generation(OUTPUT, factor)
    elif args.phase == "observation":
        from tools.chip2_pancake_observation import run_observation
        run_observation(OUTPUT, factor)
    elif args.phase == "calibration":
        from tools.chip2_pancake_calibration import run_calibration
        run_calibration(OUTPUT, factor, uncertainty)
    elif args.phase == "consistency":
        from tools.chip2_pancake_calibration import run_geometry_consistency
        run_geometry_consistency(OUTPUT, factor)
    elif args.phase == "drill":
        from tools.chip2_pancake_drill import run_drill
        run_drill(OUTPUT)
    elif args.phase == "report":
        from tools.chip2_pancake_delivery import deliver
        deliver(OUTPUT)
    elif args.phase == "hash-inputs":
        from tools.chip2_pancake_delivery import stage_inputs
        stage_inputs(OUTPUT)
    else:
        from tools.chip2_pancake_delivery import seal_package
        seal_package(OUTPUT)


if __name__ == "__main__":
    main()
