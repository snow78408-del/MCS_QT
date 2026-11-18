"""Install a locally validated, source-bound default recognition bundle."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.default_recognition import bundle_sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument('--assessment', type=Path, help='Passing independent optical assessment for publication')
    args = parser.parse_args()
    metadata, sources = bundle_sources(args.bundle)
    if args.verify_only:
        print("Verified", len(sources), "source files;", metadata["parameters"])
    else:
        if args.assessment is None:
            parser.error('Installation requires --assessment; use recognition_workflow.py assess/publish')
        from backend.vision.recognition_release import publish
        print("Installed default recognition:", publish(args.bundle, args.assessment))


if __name__ == "__main__":
    main()
