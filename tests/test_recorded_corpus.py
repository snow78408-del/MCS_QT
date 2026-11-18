from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pytest

from backend.pid_control.model_library.corpus_review import ReviewPolicy, aggregate_windows, consensus_intervals
from backend.pid_control.model_library.session_corpus import audit_session, committed_inputs, confined_path, selected_frames
from backend.pid_control.model_library.session_corpus import resolve_plan, sha256


def test_fixed_survey_source_identity_resolves_only_hash_verified_plan(tmp_path):
    session = tmp_path / "survey"
    session.mkdir()
    plan = tmp_path / "plan.json"
    write(plan, dict(session_id="survey", apparatus=dict(chip_id="candidate")))
    write(session / "source_identity.json", {str(plan): sha256(plan)})
    assert resolve_plan(session)[0]["session_id"] == "survey"
    write(plan, dict(session_id="changed", apparatus={}))
    assert resolve_plan(session)[0] is None


def test_fixed_survey_uses_stage_readback_with_committed_command(tmp_path):
    path = session_fixture(tmp_path)
    audit = audit_session(path)
    audit["segments"].append(dict(label="Q1_60", observation_started_monotonic=120.,
        q1_ul_min=60., q2_ul_min=20., actual_q1=59.88, actual_q2=20.))
    with (path / "commands.ndjson").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(command_id="survey_transition", request=dict(q1=60., q2=20.),
            sent_monotonic=115., readback_monotonic=119., ok=True)) + "\n")
    inputs = committed_inputs(path, audit)
    assert inputs["history"][-1]["flow"] == [59.88, 20.]
    assert inputs["history"][-1]["at_s"] == 120.
    audit["segments"][-1]["actual_q1"] = 70.
    with pytest.raises(ValueError, match="actual readbacks"):
        committed_inputs(path, audit)


def test_node_quality_exclusion_masks_only_overlapping_windows():
    rows = [dict(capture_monotonic=float(t), geometry_valid=True, mean_length_px=50.)
            for t in np.arange(100., 130., .1)]
    inputs = dict(history=[dict(at_s=100., flow=[50., 20.])], interruptions=[],
                  excluded_intervals=[dict(start=110., end=120.)])
    windows = aggregate_windows(rows, 100., 130., inputs, ReviewPolicy())
    assert [w["qualified_candidate_signal"] for w in windows] == [True, False, True]
    assert "operator_node_quality_exclusion" in windows[1]["reasons"]


def test_verified_read_only_run_checks_do_not_erase_valid_response_windows(tmp_path):
    path = session_fixture(tmp_path)
    with (path/'commands.ndjson').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(command_id='online-run-state', request=dict(channels=[1,2]),
            sent_monotonic=105., readback_monotonic=105.2, ok=True, detail='ok'))+'\n')
    inputs = committed_inputs(path, audit_session(path))
    rows = [dict(capture_monotonic=float(t),geometry_valid=True,mean_length_px=50.)
            for t in np.arange(100.,130.,.1)]
    windows = aggregate_windows(rows,100.,130.,inputs,ReviewPolicy())
    assert all(w['qualified_candidate_signal'] for w in windows)
    assert len(inputs['verified_read_only_running_checks']) == 1


@pytest.mark.parametrize('command',[
    dict(command_id='online-run-state',request=dict(channels=[1,2]),ok=False,detail='read failed'),
    dict(command_id='unknown-query',request=dict(channels=[1,2]),ok=True,detail='ok'),
    dict(command_id='online-run-state',request=dict(channels=[1,2],target_ul_min=60),ok=True,detail='ok'),
])
def test_failed_or_unrecognised_commands_still_interrupt_measurement_windows(tmp_path, command):
    path = session_fixture(tmp_path)
    with (path/'commands.ndjson').open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(dict(command,sent_monotonic=105.,readback_monotonic=105.2))+'\n')
    inputs = committed_inputs(path, audit_session(path))
    rows=[dict(capture_monotonic=float(t),geometry_valid=True,mean_length_px=50.)
          for t in np.arange(100.,120.,.1)]
    windows=aggregate_windows(rows,100.,120.,inputs,ReviewPolicy())
    assert not windows[0]['qualified_candidate_signal']
    assert 'pump_transaction_overlaps_window' in windows[0]['reasons']
    assert not inputs['verified_read_only_running_checks']


def write(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def session_fixture(tmp_path):
    path = tmp_path / "session"
    path.mkdir()
    records = []
    for i in range(12):
        image = path / f"f{i}.png"
        image.write_bytes(b"synthetic-fixture")
        records.append(dict(host_monotonic_s=100. + i * .05, hardware_frame_id=i, image=image.name,
                            raw_shape=[32, 100], phase="sample", bytes=image.stat().st_size))
    (path / "frame_manifest.ndjson").write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    write(path / "session_summary.json", dict(completed=True, segments=[dict(observation_started_monotonic=100.,
          observation_finished_monotonic=110., q1_ul_min=50., q2_ul_min=20., label="baseline")]))
    write(path / "session_plan.json", dict(session_id="session", apparatus=dict(chip_id="alias")))
    commands = [dict(command_id=f"wsp-ch{i}", request=dict(channel=i, target_ul_min=q),
                     sent_monotonic=95. + i, readback_monotonic=96. + i, ok=True) for i, q in ((1, 50.), (2, 20.))]
    (path / "commands.ndjson").write_text("".join(json.dumps(r) + "\n" for r in commands), encoding="utf-8")
    return path


def test_inventory_counts_actual_sources_and_does_not_authorize_normal_training(tmp_path):
    path = session_fixture(tmp_path)
    audit = audit_session(path)
    assert audit["raw_frame_entries"] == 12 and audit["missing_raw_images"] == 0
    assert not audit["normal_training_eligible"] and not audit["control_authorized"]
    (path / "f1.png").unlink()
    (path / "f2.png").write_bytes(b"changed")
    changed = audit_session(path)
    assert changed["missing_raw_images"] == changed["changed_raw_sizes"] == 1


def test_source_paths_cannot_escape_recorded_session(tmp_path):
    with pytest.raises(ValueError, match="escapes"):
        confined_path(tmp_path, "../outside.png")


def test_deterministic_sampling_uses_capture_clock_and_rejects_regression(tmp_path):
    path = session_fixture(tmp_path)
    frames = selected_frames(path, 5)
    assert len(frames) == 3
    assert len({int((r["host_monotonic_s"] - 100.) * 5 + 1e-6) for r in frames}) == len(frames)
    with (path / "frame_manifest.ndjson").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(dict(frames[0])) + "\n")
    assert audit_session(path)["nonmonotonic_or_duplicate_clocks"] == 1
    with pytest.raises(ValueError, match="capture order"):
        selected_frames(path)


def test_explicit_training_exclusion_is_retained(tmp_path):
    path = session_fixture(tmp_path)
    write(path / "operator_annotation.json", dict(exclude_from_model_training=True))
    assert audit_session(path)["explicitly_excluded_from_model_training"]


def test_verified_transaction_flow_is_not_the_transaction_budget_rate(tmp_path):
    path = session_fixture(tmp_path)
    audit = audit_session(path)
    audit["segments"].append(dict(label="mpc_transaction", observation_started_monotonic=105.,
                                  q1_ul_min=70., q2_ul_min=25., rate_kind="transaction_budget_upper_not_physical_flow"))
    write(path / "mpc_solves.json", dict(solves=[dict(transaction_committed=True,
          transaction_started_monotonic=105., transaction_completed_monotonic=108., verified_flows_ul_min=[55., 22.])]))
    inputs = committed_inputs(path, audit)
    assert [r["flow"] for r in inputs["history"]] == [[50., 20.], [55., 22.]]
    assert inputs["history"][-1]["at_s"] == 108. and not inputs["physical_flow_measured"]


def test_consensus_requires_unique_matching_and_length_agreement():
    policy = ReviewPolicy()
    assert len(consensus_intervals([(10., 70.)], [(11., 71.)], policy)) == 1
    assert consensus_intervals([(10., 70.)], [(10., 45.)], policy) == []
    assert consensus_intervals([(10., 70.)], [(11., 71.), (12., 72.)], policy) == []


def test_windows_preserve_missingness_and_do_not_use_partial_or_transaction_bins():
    rows = [dict(capture_monotonic=float(t), geometry_valid=True, mean_length_px=50.) for t in np.arange(100., 130., .1)]
    inputs = dict(history=[dict(at_s=100., flow=[50., 20.])], interruptions=[dict(start=112., end=114.)])
    windows = aggregate_windows(rows, 100., 130., inputs, ReviewPolicy())
    assert windows[0]["qualified_candidate_signal"]
    assert not windows[1]["qualified_candidate_signal"] and "pump_transaction_overlaps_window" in windows[1]["reasons"]
    assert windows[0]["available_at_monotonic"] == 110.
    rows = [r for r in rows if r["capture_monotonic"] < 120. or r["capture_monotonic"] > 125.]
    assert not aggregate_windows(rows, 100., 130., inputs, ReviewPolicy())[2]["qualified_candidate_signal"]


def test_invalid_policy_rejected():
    with pytest.raises(ValueError):
        ReviewPolicy(sample_hz=1000)
    with pytest.raises(ValueError):
        ReviewPolicy(sample_hz=5)
    assert asdict(ReviewPolicy())["minimum_valid_fraction"] == .8


def test_encoded_initial_setting_and_nominal_stage_are_not_conflicting_inputs(tmp_path):
    path = session_fixture(tmp_path)
    commands = [json.loads(line) for line in (path / "commands.ndjson").read_text(encoding="utf-8").splitlines()]
    commands[0]["request"]["target_ul_min"] = 49.9
    (path / "commands.ndjson").write_text("".join(json.dumps(r) + "\n" for r in commands), encoding="utf-8")
    inputs = committed_inputs(path, audit_session(path))
    assert len(inputs["history"]) == 1
    assert inputs["history"][0]["flow"] == [49.9, 20.]
    assert inputs["history"][0]["nominal_flow"] == [50., 20.]
