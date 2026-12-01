from __future__ import annotations

import pytest

from backend.orchestrator.mpc_target import LIVE_MINIMUM_HOLD_FRACTION, MPCTargetTracker, TargetTrackingSettings


def period(end, mean=72.5, **values):
    return dict(
        window_start=end - 10.0,
        window_end=float(end),
        source_start=end - 9.99,
        source_end=end - 0.01,
        mean_um=mean,
        cv_percent=2.0,
        invalid_fraction=0.0,
        valid_frames=100,
        max_source_gap_s=0.1,
        complete=True,
        q1=60.0,
        q2=22.0,
        **values,
    )


def qualified_tracker(baseline=75.0, settings=None):
    tracker = MPCTargetTracker(72.5, baseline, 0.0, settings)
    tracker.record_transaction("verified-one", 0.0, (60.0, 22.0), (62.0, 22.0))
    for end in range(10, 61, 10):
        tracker.observe(period(end), now=float(end))
    return tracker


def test_active_arrival_needs_a_measured_error_and_verified_actuation():
    tracker = qualified_tracker()
    assert tracker.phase == "holding" and tracker.active_arrival_proven
    for end in range(70, 181, 10):
        result = tracker.observe(period(end), now=float(end))
    assert result["phase"] == "succeeded" and result["last_hold"]["expected_windows"] == 12
    assert result["last_hold"]["within_windows"] == 12
    assert not qualified_tracker(72.5).active_arrival_proven
    without_action = MPCTargetTracker(72.5, 75.0, 0.0)
    for end in range(10, 61, 10):
        without_action.observe(period(end), now=float(end))
    assert not without_action.active_arrival_proven


def test_missing_hold_slots_remain_in_the_denominator():
    tracker = qualified_tracker()
    for end in range(70, 181, 10):
        item = period(end)
        if end in (80, 90, 100):
            item["mean_um"] = None
        tracker.observe(item, now=float(end))
    assert tracker.phase != "succeeded"
    assert tracker.last_hold["coverage"] == 0.75 and tracker.failed_holds == 1


def test_one_rejected_slot_can_meet_original_ninety_percent_hold():
    tracker = qualified_tracker()
    for end in range(70, 181, 10):
        item = period(end)
        if end == 80:
            item["measurement_valid"] = False
        tracker.observe(item, now=float(end))
    assert tracker.phase == "succeeded" and tracker.last_hold["band_fraction"] == pytest.approx(11 / 12)


@pytest.mark.parametrize('out_of_band, expected_phase', [(1, 'succeeded'), (2, 'tracking')])
def test_live_mpc_hold_requires_ten_valid_in_band_windows(out_of_band, expected_phase):
    tracker = qualified_tracker(settings=TargetTrackingSettings(minimum_hold_fraction=LIVE_MINIMUM_HOLD_FRACTION))
    for end in range(70, 181, 10):
        item = period(end, mean=70.0 if 80 <= end < 80 + 10 * out_of_band else 72.5)
        if end == 70:
            item['measurement_valid'] = False
        tracker.observe(item, now=float(end))
    assert tracker.phase == expected_phase
    assert tracker.last_hold['valid_windows'] == 11
    assert tracker.last_hold['within_windows'] == 11 - out_of_band
    assert tracker.last_hold['expected_windows'] == 12


@pytest.mark.parametrize(
    "change",
    [
        dict(mean_um=69.0),
        dict(cv_percent=11.0),
        dict(invalid_fraction=0.2),
        dict(max_source_gap_s=1.0),
        dict(complete=False),
        dict(source_end=1.0),
    ],
)
def test_invalid_or_off_target_evidence_cannot_qualify(change):
    tracker = MPCTargetTracker(72.5, 75.0, 0.0)
    for end in range(10, 121, 10):
        item = period(end)
        item.update(change)
        tracker.observe(item, now=float(end))
    assert tracker.phase == "tracking" and tracker.first_qualified_at is None


def test_timeout_without_new_measurements_cannot_report_success():
    tracker = MPCTargetTracker(72.5, 75.0, 0.0)
    assert tracker.advance(300.0)["phase"] == "timed_out"
    tracker = qualified_tracker()
    assert tracker.advance(420.0)["phase"] == "timed_out"


def test_missing_last_hold_period_is_scored_at_the_elapsed_hold_boundary():
    tracker = qualified_tracker()
    for end in range(70, 171, 10):
        tracker.observe(period(end), now=float(end))
    outcome = tracker.advance(180.0)
    assert outcome["phase"] == "succeeded"
    assert outcome["last_hold"]["valid_windows"] == 11
    assert outcome["last_hold"]["expected_windows"] == 12


def test_repeated_and_future_windows_are_rejected_without_advancing_state():
    tracker = MPCTargetTracker(72.5, 75.0, 0.0)
    tracker.observe(period(10), now=10.0)
    with pytest.raises(ValueError, match="clock"):
        tracker.observe(period(10), now=10.0)
    with pytest.raises(ValueError, match="clock"):
        tracker.observe(period(30), now=20.0)
    assert tracker.last_end == 10.0


@pytest.mark.parametrize("settings", [dict(hold_s=125.0), dict(minimum_hold_fraction=0.8), dict(tolerance_um=True)])
def test_tracking_contract_rejects_invalid_thresholds(settings):
    with pytest.raises(ValueError):
        TargetTrackingSettings(**settings)
