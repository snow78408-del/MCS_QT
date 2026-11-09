from __future__ import annotations

import pytest

from tools.full_vision_report import METHODS, manual_sample_envelopes, score_batches, score_review
from tools.full_vision_replay import read, sha, write


def test_manual_single_object_is_preserved_without_repeat_qualification():
    sources = [dict(id="good", q1=40), dict(id="unknown", q1=40)]
    answers = [dict(id="good", review_complete=True, frame_status="annotated", objects=[
        dict(kind="complete", interval=[10., 60.]), dict(kind="truncated", interval=[70., 99.])]),
        dict(id="unknown", review_complete=True, frame_status="uncertain", objects=[])]
    result = manual_sample_envelopes([("manual", sources, answers)], [dict(q1=40, nominal_axial_um_per_px=1.)])[0]
    assert result["annotated_objects"] == 1
    assert result["conditional_sample_extrema_um"][0] == result["conditional_sample_extrema_um"][1]
    assert not result["repeated_boundary_verified"]


def test_scoring_requires_the_exact_original_and_keeps_false_negatives(tmp_path):
    original = tmp_path/"original.png"; original.write_bytes(b"frozen-original")
    sources = [dict(id="a", q1=40, image=str(original), image_sha256=sha(original))]
    answers = [dict(id="a", review_complete=True, frame_status="annotated",
                    objects=[dict(kind="complete", interval=[10., 40.])])]
    batches = [("reused", sources, answers)]
    replayed = dict(frame_index=3, **{m:[] for m in METHODS}); replayed["rules"] = [[10., 40.]]
    result = score_batches(batches, {(40, original.name):replayed})
    assert result["reused"]["methods"]["rules"]["tp"] == 1
    assert result["reused"]["methods"]["verified"]["fn"] == 1
    assert result["reused"]["methods"]["verified"]["length_mae_px"] is None
    with pytest.raises(ValueError, match="absent"):
        score_batches(batches, {})
    original.write_bytes(b"changed-original")
    with pytest.raises(ValueError, match="hash"):
        score_batches(batches, {(40, original.name):replayed})


def test_new_review_scoring_rejects_pending_and_tampered_packages(tmp_path):
    replay = tmp_path/"replay"; package = replay/"review"; package.mkdir(parents=True)
    write(replay/"freeze.json", dict(schema="test-replay"))
    original = tmp_path/"raw.png"; original.write_bytes(b"original")
    source = dict(q1=40, image=str(original), image_sha256=sha(original),
        predictions={m:[] for m in METHODS}, selection_reasons=["fixed_time_15s"])
    source["predictions"]["rules"] = [[10., 40.]]
    write(package/"key_keep_closed.json", [dict(id="F001", source=source)])
    public = dict(schema="strip-endpoint-review-v1", package_id="frozen-test", coordinate_system="registered_axial_strip_px",
        reviewer=None, human_review_complete=False, images=[dict(id="F001", width=100, height=30,
            objects=[], frame_status="pending", review_complete=False, note="")])
    write(package/"blank_answers.json", public)
    write(package/"freeze.json", dict(assets={n:sha(package/n) for n in ("key_keep_closed.json", "blank_answers.json")},
        replay_freeze_sha256=sha(replay/"freeze.json")))
    with pytest.raises(ValueError, match="incomplete"):
        score_review(replay, package/"blank_answers.json", tmp_path/"pending")
    assert not (tmp_path/"pending").exists()
    public.update(reviewer="human", human_review_complete=True)
    public["images"][0].update(objects=[dict(kind="complete", interval=[10., 40.])],
                               frame_status="annotated", review_complete=True)
    answers = tmp_path/"answers.json"; write(answers, public)
    score_review(replay, answers, tmp_path/"score")
    scored = read(tmp_path/"score/score.json")
    assert scored["strata"]["fixed_time"]["rules"]["tp"] == 1
    assert scored["methods"]["verified"]["fn"] == 1
    assert scored["models_retrained"] is False
    write(package/"key_keep_closed.json", [])
    with pytest.raises(ValueError, match="changed"):
        score_review(replay, answers, tmp_path/"tampered")
