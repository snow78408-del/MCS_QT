from __future__ import annotations

from argparse import Namespace
import json

import pytest

from tools.complete_vision_evidence import score
from tools.endpoint_precision_review import sha, write
from tools.offline_completion_report import synthetic_workflow


def test_whole_synthetic_route_blocks_unqualified_models_and_recovers_without_restart():
    result = synthetic_workflow()
    assert result["synthetic_only"] and not result["actual_device_acceptance"]
    assert result["missing_model"]["stage"] == "identification_required"
    assert result["unvalidated_model"]["stage"] == "identification_required"
    assert result["final_error_um"] < .5
    assert result["recovery"]["mismatch"]["next_action"] == "prepare_bo"
    assert result["recovery"]["fault"]["next_action"] == "stop_and_verify"
    assert all(not r["automatic_restart"] for r in result["recovery"].values())


def test_new_frozen_review_scores_all_methods_without_training_and_refuses_mutation(tmp_path):
    package = tmp_path/"package"; package.mkdir()
    raw = tmp_path/"raw.png"; raw.write_bytes(b"unchanged source evidence")
    public = dict(schema="strip-endpoint-review-v1", package_id="fixture", coordinate_system="registered_axial_strip_px",
        images=[dict(id="R001", width=100, height=30, objects=[], frame_status="pending", review_complete=False)])
    write(package/"blank_answers.json", public)
    source = dict(image=str(raw), image_sha256=sha(raw), q1=50, predictions=dict(baseline=[[10, 40]],
        conservative=[[12, 38]], context=[[11, 39]], fused=[[12, 38]]))
    write(package/"key_keep_closed.json", [dict(id="R001", source=source)])
    write(package/"freeze.json", dict(frozen_sha256={str(package/"key_keep_closed.json"):sha(package/"key_keep_closed.json")}))
    answers = dict(public, reviewer="human", human_review_complete=True, images=[dict(id="R001", width=100, height=30,
        frame_status="annotated", review_complete=True, objects=[dict(kind="complete", interval=[10,40])])])
    write(tmp_path/"answers.json", answers)
    args = Namespace(package=package, answers=tmp_path/"answers.json", output=tmp_path/"scored")
    score(args)
    result = json.loads((args.output/"results.json").read_text(encoding="utf-8"))
    assert {r["method"] for r in result["summary"]} == {"baseline", "conservative", "context", "fused"}
    assert not result["fitted_during_score"] and not result["control_authorized"]
    write(package/"key_keep_closed.json", [])
    args.output = tmp_path/"should_not_exist"
    with pytest.raises(ValueError, match="Frozen"):
        score(args)
    assert not args.output.exists()
