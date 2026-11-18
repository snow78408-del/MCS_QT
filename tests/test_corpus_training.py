from __future__ import annotations

from dataclasses import asdict, replace
import json

import cv2
import numpy as np
import pytest

from backend.pid_control.model_library.corpus_review import ReviewPolicy
from backend.pid_control.model_library.corpus_training import (
    derive_measurement_views, evaluate_recorded_sequences, evaluate_static_points, historical_sequences,
    reviewed_sequences,
)
from backend.pid_control.model_library.daily_identity import DailyChipPolicy, build_daily_grouping
from backend.pid_control.model_library.geometry_recovery import prepare_recovery, propose_optical_walls
from backend.pid_control.model_library.session_corpus import sha256
from backend.pid_control.model_library.storage import ModelLibrary
from test_model_library import experiment
from test_recorded_corpus import session_fixture
from test_trajectory_learning import sequence
from tools.prepare_recorded_corpus import main


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def intake_fixture(tmp_path):
    intake = tmp_path / "intake"
    review = intake / "review"
    review.mkdir(parents=True)
    frames = []
    for time in np.arange(100., 220., .1):
        frames.append(dict(capture_monotonic=float(time), geometry_valid=True, consensus=[dict(interval=[10., 70.])],
                           verified=[[10., 70.]], capsule=[[10., 70.]]))
    (review / "frames.ndjson").write_text("".join(json.dumps(r) + "\n" for r in frames), encoding="utf-8")
    windows = [dict(end_s=(i+1)*10., start_monotonic=100.+10*i, end_monotonic=110.+10*i,
                   qualified_candidate_signal=True, mean_length_px=60.) for i in range(12)]
    source = tmp_path / "metadata.json"
    write(source, dict(source="synthetic unit fixture"))
    data = dict(session=str(tmp_path / "captured-session"), session_key="test", measurement_domain="test-consensus",
        inputs=dict(initial_observation_start=100., history=[dict(at_s=100., flow=[50., 20.], kind="acknowledged_initial_setting")], interruptions=[]),
        windows=windows, frames=len(frames), statuses={}, annotations={}, excluded_from_normal_training=False,
        source_sha256={str(source):sha256(source)}, frames_sha256=sha256(review / "frames.ndjson"), policy=asdict(ReviewPolicy()))
    write(review / "review.json", data)
    audit = dict(session=data["session"], session_key="test", source_sha256=data["source_sha256"],
                 operator_campaign=dict(pump_status="verified_post_replacement", chip_group="operator-confirmed-day:20261110"),
                 explicitly_excluded_from_model_training=False)
    inventory = dict(sessions=[audit], reviews=[dict(session_key="test", output=str(review), completed=True)],session_count=1)
    write(intake / "inventory.json", inventory)
    write(intake / "completion.json", dict(completed=True))
    return intake


def test_historical_box_centres_are_available_only_at_window_end():
    records=[experiment("sample",session="20261101/block",chip=None)]
    grouping=build_daily_grouping(records,DailyChipPolicy("unit test operator evidence","2026-11-11"))
    seq=historical_sequences(records,grouping)[0]
    assert seq.end_times_s[0] == records[0].times_s[0] + 5.
    assert seq.chip_group == "operator-day:20261101"
    assert seq.pump_status == "verified_post_replacement"


def test_optical_views_reuse_sources_without_multiplying_independent_sessions(tmp_path):
    intake=intake_fixture(tmp_path)
    derived=derive_measurement_views(intake,tmp_path/"views")
    sequences,rejected=reviewed_sequences(derived)
    assert len(sequences)==3 and not rejected
    assert len({s.source_session for s in sequences})==1
    assert len({s.measurement_domain for s in sequences})==3
    assert {s.chip_group for s in sequences}=={"operator-confirmed-day:20261110"}
    assert all(s.quality_scope=="reviewed_optical_candidate" and s.baseline_end_s==30. for s in sequences)


def test_explicit_exclusion_and_missing_early_reference_are_not_relaxed(tmp_path):
    intake=intake_fixture(tmp_path)
    path=intake/"review/review.json"
    data=json.loads(path.read_text(encoding="utf-8"))
    data["excluded_from_normal_training"]=True
    write(path,data)
    sequences,rejected=reviewed_sequences(intake)
    assert not sequences and rejected[0]["reason"]=="operator_training_exclusion"
    data["excluded_from_normal_training"]=False
    for w in data["windows"][:6]:
        w["qualified_candidate_signal"]=False
    write(path,data)
    assert reviewed_sequences(intake)[1][0]["reason"]=="no_three_contiguous_early_reference_windows"


def test_prediction_groups_never_train_on_heldout_chip():
    rows=[sequence(f"chip{i}",f"curve{i}-{j}",(55.+j*5,20.+j)) for i in range(2) for j in range(2)]
    result=evaluate_recorded_sequences(rows,neural_iterations=1)
    assert result["predictions"]
    assert all(r["chip_group"] not in r["training_groups"] for r in result["predictions"])
    assert result["synthetic_samples"]==0 and not result["control_authorized"]
    assert all(r["method"]=="neural_bayesian_private" for r in result["rejected"])


def test_single_chip_static_points_use_whole_capture_holdout_and_keep_rank_one():
    points=[dict(stage_id=f"s{i}",group_id="one-chip",source_session=f"run{i}",flow=[50.+10*i,20.],
                 window="tail",qualified_candidate_signal=True,candidate_length_width_ratio=2.+.2*i,
                 measurement_domain="test") for i in range(4)]
    result=evaluate_static_points(points)
    assert len(result["rows"])==4
    assert all(r["split_mode"]=="within_chip_whole_capture" and r["input_rank"]==1 for r in result["rows"])
    assert all(r["source_session"] not in r["training_sessions"] for r in result["rows"])
    assert sum(r["input_supported"] for r in result["rows"])==2


def wall_images():
    image=np.full((100,320),120,np.uint8)
    image[19:22,:]=20
    image[79:82,:]=20
    walls=[dict(x1=.1,x2=.9,y1=.28,y2=.28),dict(x1=.1,x2=.9,y1=.72,y2=.72)]
    return image,walls


def test_wall_proposal_is_optical_and_preserves_source_images():
    image,walls=wall_images()
    before=image.copy()
    corrected,evidence=propose_optical_walls([image]*20,walls)
    assert corrected and abs(corrected[0]["y1"]-.2)<.03 and abs(corrected[1]["y1"]-.8)<.03
    np.testing.assert_array_equal(image,before)
    assert not evidence["physical_inner_walls_certified"] and not evidence["operator_wall_acceptance"]


def test_recovery_calibration_uses_only_frames_before_observation(tmp_path):
    session=tmp_path/"source"
    session.mkdir()
    image,walls=wall_images()
    write(session/"registered_geometry.json",dict(walls=walls))
    rows=[]
    for i in range(20):
        path=session/f"f{i}.png"
        cv2.imwrite(str(path),image)
        rows.append(dict(image=path.name,host_monotonic_s=90.+i*.2,hardware_frame_id=i,phase="precommand"))
    (session/"frame_manifest.ndjson").write_text("".join(json.dumps(r)+"\n" for r in rows),encoding="utf-8")
    audit=dict(segments=[dict(label="S40",observation_started_monotonic=100.)],explicitly_excluded_from_model_training=False)
    result=prepare_recovery(session,audit,tmp_path/"recovery")
    assert result["all_calibration_precedes_observation"] and not result["control_authorized"]


def test_metadata_cli_is_reusable_only_with_unchanged_source_hashes(tmp_path):
    root=tmp_path/"root"
    root.mkdir()
    source=session_fixture(root)
    evidence=tmp_path/"evidence.json"
    write(evidence,dict(schema="operator-corpus-evidence-v1",operator_statement="synthetic fixture evidence",
        reported_on="2026-11-11",campaigns=[dict(directory=source.name,pump_status="verified_post_replacement",chip_group="unit-chip")]))
    first=tmp_path/"first"
    args=["--root",str(root),"--evidence",str(evidence),"--metadata-only","--workers","1"]
    assert main(args+["--output",str(first)])==0
    assert main(args+["--output",str(tmp_path/"second"),"--audits-from",str(first)])==0
    write(source/"session_summary.json",dict(completed=False))
    with pytest.raises(ValueError,match="metadata changed"):
        main(args+["--output",str(tmp_path/"changed"),"--audits-from",str(first)])


def test_library_summary_distinguishes_sequence_views_from_independent_sources(tmp_path):
    library=ModelLibrary(tmp_path/"library.sqlite3")
    first=sequence()
    library.archive(dict(kind="recorded_session_dataset",audit=dict(session="source")))
    library.archive(dict(kind="recorded_training_sequence",sequence=asdict(first)))
    library.archive(dict(kind="recorded_training_sequence",sequence=asdict(replace(first,sequence_id="view2",measurement_domain="other"))))
    summary=library.summary()
    assert summary["recorded_source_sessions"]==1 and summary["recorded_training_sequence_views"]==2
    assert summary["recorded_training_source_sessions"]==1 and summary["shared_records"]==0
