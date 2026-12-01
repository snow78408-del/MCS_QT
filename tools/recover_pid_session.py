"""Recover a PID journal into a new SQLite replay file without accessing devices."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.orchestrator.pid_database import recover_pid_journal


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(recover_pid_journal(args.journal, args.output)))


if __name__ == "__main__":
    main()
