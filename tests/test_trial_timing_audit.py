from __future__ import annotations

import json

import pytest

from tools.audit_trial_timing import hold_metrics, main, read_rows, reproduce_periods, segment, transaction_profiles


def row(stamp: float, value: float, *, valid: bool = True, epoch: int = 1) -> dict:
    return dict(capture_monotonic=stamp, completed_monotonic=stamp + 2,
                hardware_frame_id=int(stamp * 1000), conditional_diameters_um=[value],
                valid=valid, geometry_valid=True, epoch=epoch)


def test_period_reproduction_uses_capture_validity_and_epoch():
    rows = [row(.1, 70), row(9.9, 74), row(2, 200, valid=False), row(3, 300, epoch=2), row(10.1, 90)]
    p = dict(epoch=1, index=0, window_start=0., window_end=10., mean_um=72., valid_frames=2)
    result = reproduce_periods(rows, [p])[0]
    assert result['mean_um'] == 72
    assert result['mean_error_um'] == 0
    assert result['valid_frames'] == 2


def test_frame_equal_weighting_does_not_become_droplet_weighting():
    a, b = row(1, 60), row(2, 90)
    b['conditional_diameters_um'] = [90] * 4
    assert segment([a, b], 0, 10)['mean_um'] == 75


def test_transaction_peak_is_during_dispatch_and_tail_is_not_steady():
    rows = [row(9., 71), row(14., 88), row(16., 69), row(24., 70), row(35., 71)]
    solves = [dict(transaction_committed=True, transaction_started_monotonic=10.,
                   transaction_completed_monotonic=15., verified_flows_ul_min=[51., 20.]),
              dict(transaction_committed=True, transaction_started_monotonic=30.,
                   transaction_completed_monotonic=35., verified_flows_ul_min=[52., 20.])]
    manifest = [dict(host_monotonic_s=14.1, image='frames/peak.png')]
    tx = transaction_profiles(rows, solves, manifest)[0]
    assert tx['before']['peak_um'] == 71
    assert tx['during']['peak_capture_monotonic'] == 14
    assert tx['during']['peak_um'] == 88
    assert tx['nearest_peak_raw_frame']['image'] == 'frames/peak.png'
    assert tx['curve'][0]['overlaps_next_transaction'] is False
    assert tx['curve'][1]['overlaps_next_transaction'] is True
    assert tx['curve'][0]['complete'] is False
    assert tx['observed_after_completion_s'] == 15
    assert tx['steady_gain_identified'] is False


def test_complete_window_needs_source_coverage_and_no_large_gap():
    contiguous = [row(i / 10, 70) for i in range(100)]
    assert segment(contiguous, 0, 10)['complete'] is True
    assert segment(contiguous[:30], 0, 10)['complete'] is False
    assert segment([r for r in contiguous if not 4 <= r['capture_monotonic'] < 6], 0, 10)['complete'] is False


def test_hold_uses_observed_windows_and_reports_missing_coverage():
    periods = [dict(window_start=120 + i * 10, window_end=130 + i * 10,
                    complete=True, mean_um=72.5 if i == 0 else 70., invalid_fraction=0.) for i in range(9)]
    summary = dict(result=dict(qualified_s=120., elapsed_s=240., target_um=72.5), periods=periods)
    result = hold_metrics(summary, dict(started_monotonic=0.))
    assert result['valid_complete_period_count'] == 9
    assert result['coverage_fraction'] == .75
    assert result['band_fraction'] == pytest.approx(1 / 9)
    assert result['fixed_twelve_window_test'] is False


def test_duplicate_camera_identity_is_rejected(tmp_path):
    path = tmp_path / 'rows.ndjson'
    item = json.dumps(row(1., 70.))
    path.write_text(item + '\n' + item + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='duplicate camera identity'):
        read_rows(path)


@pytest.mark.parametrize('destination', ['session', 'session/analysis', '.'])
def test_cli_rejects_output_overlapping_source_before_reading(tmp_path, monkeypatch, destination):
    session = tmp_path / 'session'
    session.mkdir()
    monkeypatch.setattr('sys.argv', ['audit', '--session', str(session), '--output', str(tmp_path / destination)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert list(session.iterdir()) == []


def test_cli_does_not_overwrite_existing_audit(tmp_path, monkeypatch):
    output = tmp_path / 'audit'
    output.mkdir()
    marker = output / 'audit.json'
    marker.write_text('existing audit', encoding='utf-8')
    monkeypatch.setattr('sys.argv', ['audit', '--session', str(tmp_path / 'session'), '--output', str(output)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert marker.read_text(encoding='utf-8') == 'existing audit'
