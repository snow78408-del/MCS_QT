"""Install a locally validated, source-bound default recognition bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.default_recognition import bundle_sources, register_default_bundle


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    metadata, sources = bundle_sources(args.bundle)
    if args.verify_only:
        print("Verified", len(sources), "source files;", metadata["parameters"])
    else:
        print("Installed default recognition:", register_default_bundle(args.bundle))


if __name__ == "__main__":
    main()
