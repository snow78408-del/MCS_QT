"""Optional bounded PID journals written independently of the control thread."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import re
import threading


class PIDRecoveryJournal:
    def __init__(self, directory: Path, session_id: str, started_at: float, metadata: dict,
                 queue_size: int = 1024) -> None:
        if type(queue_size) is not int or queue_size < 1:
            raise ValueError("PID恢复队列容量必须为正整数")
        if not isinstance(session_id, str) or re.fullmatch(r"[A-Za-z0-9_-]+", session_id) is None:
            raise ValueError("PID恢复会话编号无效")
        self.path = directory / f"{session_id}.jsonl"
        self._header = dict(schema="pid-recovery-v1", event="begin", session_id=session_id,
                            started_at=started_at, metadata=metadata)
        self._queue: queue.Queue[dict] = queue.Queue(maxsize=queue_size)
        self._lock = threading.Lock()
        self._finished = threading.Event()
        self._stopped_at: float | None = None
        self._written = 0
        self._submitted = 0
        self._dropped = 0
        self._error = ""
        self._thread = threading.Thread(target=self._write, name="pid-recovery", daemon=True)
        self._thread.start()

    def append(self, sample: dict) -> None:
        with self._lock:
            if self._error or self._finished.is_set():
                self._dropped += 1
                return
            try:
                self._queue.put_nowait(dict(event="sample", sample=sample))
                self._submitted += 1
            except queue.Full:
                self._dropped += 1

    def finish(self, stopped_at: float | None) -> None:
        with self._lock:
            self._stopped_at = stopped_at
            self._finished.set()

    def wait(self, timeout: float) -> None:
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            raise TimeoutError("PID恢复日志仍在写入")

    def status(self) -> dict:
        with self._lock:
            return dict(path=str(self.path), written_samples=self._written, dropped_samples=self._dropped,
                        error=self._error, pending=self._thread.is_alive())

    @staticmethod
    def _write_event(stream, event: dict) -> None:
        stream.write(json.dumps(event, ensure_ascii=False, default=str, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())

    def _write(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("x", encoding="utf-8", newline="\n") as stream:
                self._write_event(stream, self._header)
                while not self._finished.is_set() or not self._queue.empty():
                    try:
                        event = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    self._write_event(stream, event)
                    with self._lock:
                        self._written += 1
                with self._lock:
                    footer = dict(event="finish", stopped_at=self._stopped_at, dropped_samples=self._dropped)
                self._write_event(stream, footer)
        except (OSError, ValueError, TypeError) as exc:
            with self._lock:
                self._error = str(exc)
                self._dropped += self._submitted - self._written


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"PID恢复日志包含非有限数值 {value}")


def read_recovery_journal(path: Path) -> dict:
    header = None
    samples = []
    footer = None
    incomplete_tail = False
    previous_sequence = 0
    with path.open("rb") as stream:
        for line in stream:
            # A crash can leave the final UTF-8 codepoint or JSON record partial.
            if not line.endswith(b"\n"):
                incomplete_tail = True
                break
            event = json.loads(line, parse_constant=_reject_nonfinite)
            if not isinstance(event, dict) or footer is not None:
                raise ValueError("PID恢复日志结构损坏")
            if header is None:
                if event.get("schema") != "pid-recovery-v1" or event.get("event") != "begin":
                    raise ValueError("PID恢复日志缺少会话头")
                if not isinstance(event.get("session_id"), str) or not event["session_id"] or not isinstance(event.get("metadata"), dict):
                    raise ValueError("PID恢复日志会话头无效")
                header = event
            elif event.get("event") == "sample":
                sample = event.get("sample")
                if not isinstance(sample, dict):
                    raise ValueError("PID恢复日志缺少采样字段")
                sequence = sample.get("sequence_no")
                if type(sequence) is not int or sequence <= previous_sequence:
                    raise ValueError("PID恢复日志采样顺序损坏")
                samples.append(sample)
                previous_sequence = sequence
            elif event.get("event") == "finish":
                dropped = event.get("dropped_samples")
                if type(dropped) is not int or dropped < 0 or "stopped_at" not in event:
                    raise ValueError("PID恢复日志结束记录无效")
                footer = event
            else:
                raise ValueError("PID恢复日志包含未知记录")
    if header is None or not samples:
        raise ValueError("PID恢复日志没有可恢复的完整采样")
    return dict(header=header, samples=samples, footer=footer, incomplete_tail=incomplete_tail)
