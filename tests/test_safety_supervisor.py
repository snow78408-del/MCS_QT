from __future__ import annotations

import threading

from backend.orchestrator.safety import SafetyState, SafetySupervisor


def test_pause_invalidates_token_and_independent_thread_verifies_stop() -> None:
    stopped = threading.Event()

    def stop_pump() -> bool:
        stopped.set()
        return True

    supervisor = SafetySupervisor(stop_pump, retry_interval_s=0.01)
    try:
        token = supervisor.begin_session()
        supervisor.arm(token, heartbeat_timeout_s=10.0)
        assert supervisor.permits(token)

        supervisor.pause()

        assert not supervisor.permits(token)
        assert stopped.wait(1.0)
        snapshot = supervisor.snapshot()
        assert snapshot.state == SafetyState.PAUSED_LOCKED
        assert snapshot.stop_verified
    finally:
        supervisor.shutdown()


def test_latched_fault_requires_verified_stop_before_reset() -> None:
    supervisor = SafetySupervisor(lambda: False, retry_interval_s=1.0)
    try:
        token = supervisor.begin_session()
        supervisor.arm(token, heartbeat_timeout_s=10.0)
        supervisor.trip("test fault")
        assert supervisor.snapshot().state == SafetyState.FAULT_LATCHED
        try:
            supervisor.reset_latch()
        except RuntimeError as exc:
            assert "verified" in str(exc)
        else:  # pragma: no cover - regression assertion
            raise AssertionError("unverified fault latch was reset")
    finally:
        supervisor.shutdown()


def test_three_failed_stop_attempts_keep_fault_latched_until_verified() -> None:
    fourth_attempt = threading.Event()
    allow_confirmation = threading.Event()
    verified = threading.Event()
    attempts = []

    def stop_pump() -> bool:
        attempts.append(len(attempts) + 1)
        if len(attempts) == 1:
            raise OSError("simulated serial disconnect")
        if len(attempts) <= 3:
            return False
        fourth_attempt.set()
        return allow_confirmation.wait(2.0)

    def log(message: str) -> None:
        if message == "[SAFETY][STOP][VERIFIED]":
            verified.set()

    supervisor = SafetySupervisor(stop_pump, retry_interval_s=0.01, logger=log)
    try:
        token = supervisor.begin_session()
        supervisor.arm(token, heartbeat_timeout_s=10.0)
        supervisor.trip("device failure")
        assert fourth_attempt.wait(2.0)
        assert not supervisor.permits(token)
        assert supervisor.snapshot().state == SafetyState.FAULT_LATCHED
        assert not supervisor.snapshot().stop_verified
        allow_confirmation.set()
        assert verified.wait(2.0)
        assert supervisor.snapshot().stop_verified
        assert supervisor.snapshot().state == SafetyState.FAULT_LATCHED
        assert not supervisor.permits(token)
        supervisor.reset_latch()
        assert supervisor.snapshot().state == SafetyState.DISARMED
        assert not supervisor.permits(token)
    finally:
        allow_confirmation.set()
        supervisor.shutdown()
