from __future__ import annotations

import json
import subprocess
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools.release_baseline import create_snapshot, verify_snapshot


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", str(root)], check=True, capture_output=True)
    (root / "run.py").write_text("print('committed')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(root), "add", "run.py"], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Test", "-c",
                    "user.email=test@example.invalid", "commit", "-m", "fixture"], check=True, capture_output=True)
    return root


def test_dirty_snapshot_restores_actual_source_and_excludes_runtime_data(checkout: Path, tmp_path: Path) -> None:
    (checkout / "run.py").write_text("print('edited')\n", encoding="utf-8")
    (checkout / "tools").mkdir()
    (checkout / "tools" / "new.py").write_text("VALUE = 42\n", encoding="utf-8")
    (checkout / "data").mkdir()
    (checkout / "data" / "private.json").write_text('{"device": "private"}', encoding="utf-8")
    (checkout / ".env").write_text("SECRET=private", encoding="utf-8")
    fixture = checkout / "tests/fixtures/reference.png"
    fixture.parent.mkdir(parents=True)
    fixture.write_bytes(b"image fixture")
    archive = tmp_path / "baseline.zip"
    manifest = create_snapshot(checkout, archive)
    assert manifest["dirty"]
    assert set(manifest["files"]) == {"run.py", "tools/new.py", "tests/fixtures/reference.png"}
    with ZipFile(archive) as source:
        source.extractall(tmp_path / "restored")
    assert (tmp_path / "restored/source/run.py").read_bytes() == (checkout / "run.py").read_bytes()
    assert (tmp_path / "restored/source/tools/new.py").read_text() == "VALUE = 42\n"
    assert (tmp_path / "restored/source/tests/fixtures/reference.png").read_bytes() == fixture.read_bytes()
    with pytest.raises(FileExistsError):
        create_snapshot(checkout, archive)


def test_verification_rejects_changed_payload(checkout: Path, tmp_path: Path) -> None:
    archive, corrupt = tmp_path / "baseline.zip", tmp_path / "corrupt.zip"
    create_snapshot(checkout, archive)
    with ZipFile(archive) as source, ZipFile(corrupt, "w") as target:
        for name in source.namelist():
            target.writestr(name, b"tampered" if name == "source/run.py" else source.read(name))
    with pytest.raises(ValueError, match="Hash mismatch"):
        verify_snapshot(corrupt)


def test_archive_cannot_be_written_into_checkout(checkout: Path) -> None:
    with pytest.raises(ValueError, match="outside"):
        create_snapshot(checkout, checkout / "baseline.zip")


def test_verification_rejects_path_escape(tmp_path: Path) -> None:
    path = tmp_path / "unsafe.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps({"files": {"../outside.py": "bad"}}))
        archive.writestr("source/../outside.py", "bad")
    with pytest.raises(ValueError, match="Unsafe"):
        verify_snapshot(path)
