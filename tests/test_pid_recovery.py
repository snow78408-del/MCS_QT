from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import threading
from unittest.mock import Mock

import pytest

from backend.orchestrator.config import OrchestratorConfig
from backend.orchestrator.pid_database import PIDFlowSample, PIDSessionRecorder, load_pid_replay, recover_pid_journal
from backend.orchestrator.pid_recovery import PIDRecoveryJournal, read_recovery_journal
from test_pid_database import _sample


STAMP = 1_700_000_000.


def test_optional_journal_recovers_through_existing_replay_schema(tmp_path):
    recorder = PIDSessionRecorder(recovery_directory=tmp_path / "journals")
    session_id = recorder.begin_session({"chip_id": "synthetic-test-chip"})
    recorder.record_sample(**_sample(STAMP, 50., 20.))
    recorder.record_sample(**_sample(STAMP + 10., 51., 20.))
    recorder.finish_session()
    recorder.close_recovery()
    status = recorder.status()
    assert not status["saved"] and status["has_unsaved_data"]
    assert status["recovery"]["written_samples"] == 2
    assert not status["recovery"]["pending"]
    assert not status["recovery"]["error"]

    output = tmp_path / "recovered.sqlite"
    recover_pid_journal(status["recovery"]["path"], output)
    replay = load_pid_replay(output)
    assert replay.session_id == session_id
    assert [row.timestamp for row in replay.samples] == [STAMP, STAMP + 10.]
    assert replay.metadata["chip_id"] == "synthetic-test-chip"
    assert replay.metadata["recovery_complete"]
    assert replay.samples[1].q1_flow_ul_min == pytest.approx(50.9)


def test_recovery_is_disabled_by_default():
    assert not OrchestratorConfig().pid_recovery_enabled
    assert OrchestratorConfig(10000).default_control_interval_ms == 10000
    recorder = PIDSessionRecorder()
    recorder.begin_session()
    recorder.record_sample(**_sample(STAMP, 50., 20.))
    assert recorder.status()["recovery"] is None
    recorder.close_recovery()


def test_process_crash_preserves_flushed_sample_without_finish_record(tmp_path):
    script = """
import os
import json
from pathlib import Path
import sys
import time
from backend.orchestrator.pid_database import PIDSessionRecorder
recorder = PIDSessionRecorder(recovery_directory=Path(sys.argv[1]))
recorder.begin_session({'synthetic_test_only': True})
recorder.record_sample(**json.loads(sys.argv[2]))
deadline = time.monotonic() + 5
while recorder.status()['recovery']['written_samples'] != 1:
    if time.monotonic() > deadline:
        raise TimeoutError('journal did not flush')
    time.sleep(0.01)
os._exit(0)
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path), json.dumps(_sample(STAMP, 50., 20.))],
                   check=True, cwd=Path(__file__).resolve().parents[1], timeout=15.)
    journal = next(tmp_path.glob("*.jsonl"))
    recover_pid_journal(journal, tmp_path / "recovered.sqlite")
    replay = load_pid_replay(tmp_path / "recovered.sqlite")
    assert len(replay.samples) == 1
    assert not replay.metadata["recovery_complete"]


def test_write_failure_is_reported_and_keeps_manual_export_available(tmp_path):
    directory = tmp_path / "occupied"
    directory.write_text("file occupies directory path")
    recorder = PIDSessionRecorder(recovery_directory=directory)
    recorder.begin_session()
    recorder.record_sample(**_sample(STAMP, 50., 20.))
    recorder.finish_session()
    with pytest.raises(OSError):
        recorder.close_recovery()
    assert recorder.status()["recovery"]["error"]
    assert recorder.status()["has_unsaved_data"]
    recorder.save_to_sqlite(tmp_path / "manual.sqlite")
    assert len(load_pid_replay(tmp_path / "manual.sqlite").samples) == 1


def test_bounded_queue_reports_drops_without_blocking_producer(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = PIDRecoveryJournal._write

    def delayed(writer):
        entered.set()
        assert release.wait(5.)
        original(writer)

    monkeypatch.setattr(PIDRecoveryJournal, "_write", delayed)
    writer = PIDRecoveryJournal(tmp_path, "synthetic-session", STAMP, {}, queue_size=1)
    try:
        assert entered.wait(2.)
        for index in range(1, 4):
            writer.append(asdict(PIDFlowSample(sequence_no=index, **_sample(STAMP + index, 50., 20.))))
        assert writer.status()["dropped_samples"] == 2
        writer.finish(STAMP + 10.)
        with pytest.raises(TimeoutError):
            writer.wait(0.)
    finally:
        writer.finish(STAMP + 10.)
        release.set()
        writer.wait(3.)
    recover_pid_journal(writer.path, tmp_path / "partial.sqlite")
    replay = load_pid_replay(tmp_path / "partial.sqlite")
    assert len(replay.samples) == 1
    assert not replay.metadata["recovery_complete"]
    assert replay.metadata["recovery_dropped_samples"] == 2


def _journal(path, samples=None):
    header = dict(schema="pid-recovery-v1", event="begin", session_id="synthetic-session",
                  started_at=STAMP - 10., metadata={})
    rows = samples or [asdict(PIDFlowSample(sequence_no=1, **_sample(STAMP, 50., 20.)))]
    events = [header] + [dict(event="sample", sample=row) for row in rows]
    path.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    return path


def test_crash_tail_is_preserved_as_incomplete_metadata(tmp_path):
    path = _journal(tmp_path / "partial.jsonl")
    with path.open("ab") as stream:
        stream.write(b'{"event":"sample","reason":"\xe4')
    recover_pid_journal(path, tmp_path / "recovered.sqlite")
    replay = load_pid_replay(tmp_path / "recovered.sqlite")
    assert len(replay.samples) == 1
    assert replay.metadata["recovery_incomplete_tail"]
    assert not replay.metadata["recovery_complete"]


def test_complete_corrupted_record_is_rejected(tmp_path):
    path = _journal(tmp_path / "broken.jsonl")
    with path.open("ab") as stream:
        stream.write(b"invalid json\n")
    with pytest.raises(ValueError):
        recover_pid_journal(path, tmp_path / "output.sqlite")
    assert not (tmp_path / "output.sqlite").exists()


def test_duplicate_sample_sequence_is_rejected(tmp_path):
    row = asdict(PIDFlowSample(sequence_no=1, **_sample(STAMP, 50., 20.)))
    path = _journal(tmp_path / "duplicate.jsonl", [row, row])
    with pytest.raises(ValueError):
        read_recovery_journal(path)


def test_recovery_preserves_existing_output(tmp_path):
    path = _journal(tmp_path / "source.jsonl")
    output = tmp_path / "existing.sqlite"
    output.write_bytes(b"keep existing data")
    with pytest.raises(FileExistsError):
        recover_pid_journal(path, output)
    assert output.read_bytes() == b"keep existing data"


def test_multiple_sessions_keep_independent_journals(tmp_path):
    recorder = PIDSessionRecorder(recovery_directory=tmp_path)
    session_ids = []
    for index in range(2):
        session_ids.append(recorder.begin_session())
        recorder.record_sample(**_sample(STAMP + index, 50., 20.))
        recorder.finish_session()
        recorder.discard()
    recorder.close_recovery()
    assert set(path.stem for path in tmp_path.glob("*.jsonl")) == set(session_ids)
    assert all(len(read_recovery_journal(path)["samples"]) == 1 for path in tmp_path.glob("*.jsonl"))


@pytest.mark.parametrize("size", [0, -1, True])
def test_recovery_queue_requires_bounded_capacity(tmp_path, size):
    with pytest.raises(ValueError):
        PIDRecoveryJournal(tmp_path, "synthetic", STAMP, {}, queue_size=size)


@pytest.mark.parametrize("identity", ["../outside", "a/b", "a\\b", "C:outside", ""])
def test_journal_identity_cannot_escape_recovery_directory(tmp_path, identity):
    with pytest.raises(ValueError):
        PIDRecoveryJournal(tmp_path, identity, STAMP, {})


def test_nonfinite_journal_numbers_are_rejected(tmp_path):
    path = _journal(tmp_path / "nonfinite.jsonl")
    with path.open("a", encoding="utf-8") as stream:
        stream.write('{"event":"sample","sample":{"sequence_no":2,"timestamp":NaN}}\n')
    with pytest.raises(ValueError, match="非有限"):
        read_recovery_journal(path)


def test_failed_sqlite_export_removes_only_new_output(tmp_path, monkeypatch):
    path = _journal(tmp_path / "source.jsonl")
    monkeypatch.setattr(PIDSessionRecorder, "save_to_sqlite", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        recover_pid_journal(path, tmp_path / "output.sqlite")
    assert not (tmp_path / "output.sqlite").exists()
    assert path.is_file()
