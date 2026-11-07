"""Archive the current source, including uncommitted work, without accessing devices."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


SOURCE_DIRS = {"backend", "frontend", "tests", "tools", "docs", ".github"}
SOURCE_SUFFIXES = {".py", ".md", ".toml", ".txt", ".lock", ".yml", ".yaml", ".json", ".html", ".qss", ".svg", ".ui", ".qrc", ".ico"}
ROOT_FILES = {"run.py", "README.md", "AGENTS.md", "pyproject.toml", "requirements.txt", "requirements.lock", ".gitignore"}


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(root), *args])


def source_paths(root: Path) -> list[str]:
    # Git's ignore rules exclude local settings, caches, media and virtual environments.
    names = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard").decode("utf-8").split("\0")
    selected = []
    for name in sorted(set(names) - {""}):
        path = Path(name)
        fixture = name.startswith("tests/fixtures/") and path.suffix in {".png", ".jpg", ".csv"}
        if name not in ROOT_FILES and not fixture and not (path.parts[0] in SOURCE_DIRS and path.suffix in SOURCE_SUFFIXES):
            continue
        full = root / path
        if full.is_symlink() or not full.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Source path escapes checkout: {name}")
        if full.is_file():
            selected.append(name)
    return selected


def create_snapshot(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    if output.is_relative_to(root):
        raise ValueError("Write the baseline outside the source checkout")
    paths = source_paths(root)
    if not paths:
        raise ValueError("No source files found")
    status_before = git(root, "status", "--porcelain=v1", "-z")
    revision = git(root, "rev-parse", "HEAD").decode().strip()
    payloads = {name: (root / name).read_bytes() for name in paths}
    hashes = {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}
    # Detect concurrent edits instead of labelling a mixed capture as a baseline.
    if (paths != source_paths(root) or status_before != git(root, "status", "--porcelain=v1", "-z")
            or revision != git(root, "rev-parse", "HEAD").decode().strip()
            or any(hashlib.sha256((root / name).read_bytes()).hexdigest() != value for name, value in hashes.items())):
        raise RuntimeError("Source changed during capture; retry after edits finish")
    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_head": revision,
        "dirty": bool(status_before),
        "git_status": status_before.decode("utf-8").split("\0"),
        "python": platform.python_version(),
        "platform": platform.system(),
        "packages": sorted({(d.metadata['Name'], d.version) for d in importlib.metadata.distributions() if d.metadata['Name']}),
        "files": hashes,
        "scope": "Source only; excludes experimental data, local configuration, SDKs and model weights. Not a hardware acceptance record.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x", compression=ZIP_DEFLATED) as archive:
        for name, data in payloads.items():
            archive.writestr("source/" + name, data)
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
    verify_snapshot(output)
    return manifest


def verify_snapshot(path: Path) -> dict:
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        names = archive.namelist()
        expected = {"manifest.json", *("source/" + name for name in manifest["files"])}
        if len(names) != len(set(names)) or set(names) != expected:
            raise ValueError("Unexpected or duplicate archive entries")
        for name, digest in manifest["files"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name or ":" in name:
                raise ValueError("Unsafe source path")
            if hashlib.sha256(archive.read("source/" + name)).hexdigest() != digest:
                raise ValueError(f"Hash mismatch: {name}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "verify"])
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    if sys.prefix == sys.base_prefix:
        parser.error("Use the project .venv Python")
    manifest = (create_snapshot(Path(__file__).resolve().parents[1], args.archive)
                if args.action == "create" else verify_snapshot(args.archive))
    print(json.dumps({"files": len(manifest["files"]), "git_head": manifest["git_head"], "dirty": manifest["dirty"]}))


if __name__ == "__main__":
    main()
