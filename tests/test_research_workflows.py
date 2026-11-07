from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools.research_common import load_image, read_json, sha256, write_json
from tools.research_visual import build_report, farthest_first, patch_distance, unit_rows
from tools.research_forecast import predict_models, roll_narx, run, validate_dataset
from tools.research_sam import export_review, validate_clip, validate_prompts


def pair(group="train", gain=-.3):
    return dict(uid=group, group=group, date="20260101", pre=np.full(30, 80.), base=80.,
                post=80*np.exp(gain*np.log(1.25)*(1-np.exp(-np.arange(5, 300, 10)/60))),
                q0=np.array([70., 20.]), q1=np.array([70., 25.]))


def test_feature_selection_prefers_diversity_and_rejects_invalid_features():
    x = np.array([[1., 0], [1., 0], [0., 1], [-1., 0]])
    assert farthest_first(x, 3) == [0, 3, 2]
    assert farthest_first(x, 1, np.array([0, 0, 4., 0])) == [2]
    np.testing.assert_allclose(patch_distance(x, x[[0, 2, 3]]), 0, atol=1e-7)
    with pytest.raises(ValueError):
        unit_rows(np.array([[np.nan, 0]]))
    with pytest.raises(ValueError):
        unit_rows(np.zeros((1, 2)))


def test_forecast_is_recursive_and_never_receives_held_outcome():
    train, held = pair(), pair("held")
    calls = []
    def spy(pre, q0, q1):
        calls.append((pre.copy(), q0.copy(), q1.copy()))
        return np.full(30, 78.)
    before, meta, failures = predict_models(held["pre"], held["q0"], held["q1"], [train], spy)
    held["post"][:] = 1e9
    after, _, _ = predict_models(held["pre"], held["q0"], held["q1"], [train], spy)
    assert not failures and "narx" in meta
    for name in before:
        np.testing.assert_array_equal(before[name], after[name])
    assert len(calls) == 2 and calls[0][0].shape == (30,)
    assert not np.allclose(before["narx"], held["post"])


def test_missing_tail_not_silently_imputed_and_failed_model_retained():
    held = pair("held"); held["pre"][-1] = np.nan
    predictions, _, failures = predict_models(held["pre"], held["q0"], held["q1"], [pair()])
    assert set(failures) == {"arx", "narx"}
    assert "arx" not in predictions
    with pytest.raises(ValueError, match="Divergent"):
        roll_narx(np.full(30, 80.), held["q0"], held["q1"],
                  dict(coefficients=[0, 0, 1e8], nonlinear=False))


def test_forecast_rejects_compressed_or_nonpositive_time_bins():
    bins = [dict(t=t, value=80.) for t in range(5, 300, 10)]
    data = dict(stages=[dict(uid="a", bins=dict(main=bins))])
    validate_dataset(data)
    bins[4]["t"] = 44
    with pytest.raises(ValueError, match="10-second"):
        validate_dataset(data)
    bins[4]["t"] = 45; bins[3]["value"] = 0
    with pytest.raises(ValueError, match="positive"):
        validate_dataset(data)


def image_record(tmp_path: Path, name="image"):
    path = tmp_path / (name+".png")
    cv2.imwrite(str(path), np.arange(400, dtype=np.uint8).reshape(20, 20))
    return dict(id=name, image=str(path), sha256=sha256(path), group="day/block", time_s=0.)


def test_source_and_prompt_identity_guard(tmp_path):
    record = image_record(tmp_path)
    frames = validate_clip(dict(frames=[record]))
    prompts = dict(clip_sha256="bound", objects=[dict(object_id=1, frame_index=0,
                    points=[[5., 6.]], labels=[1], source="human_clicks")])
    validate_prompts(prompts, frames, "bound")
    prompts["objects"][0]["box"] = [2, 3, 15, 17]
    validate_prompts(prompts, frames, "bound")
    prompts["objects"][0]["box"] = [2, 3, 25, 17]
    with pytest.raises(ValueError, match="box"):
        validate_prompts(prompts, frames, "bound")
    prompts["objects"][0].pop("box")
    with pytest.raises(ValueError, match="another clip"):
        validate_prompts(prompts, frames, "changed")
    prompts["objects"][0]["points"] = [[21, 3]]
    with pytest.raises(ValueError, match="coordinates"):
        validate_prompts(prompts, frames, "bound")
    Path(record["image"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash"):
        load_image(record)


def test_clip_rejects_cross_group_or_duplicate_and_bad_time(tmp_path):
    record = image_record(tmp_path)
    other = deepcopy(record); other["group"] = "other"
    with pytest.raises(ValueError, match="groups"):
        validate_clip(dict(frames=[record, other]))
    other["group"] = record["group"]
    with pytest.raises(ValueError, match="timestamps"):
        validate_clip(dict(frames=[record, other]))
    other["time_s"] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        validate_clip(dict(frames=[record, other]))


def test_unreviewed_predictions_never_become_training_labels(tmp_path):
    source = image_record(tmp_path)
    mask = tmp_path / "mask.png"
    cv2.imwrite(str(mask), np.ones((20, 20), np.uint8)*255)
    row = dict(id="one", source=source, mask="mask.png", mask_sha256=sha256(mask), width=20, height=20,
               status="unreviewed", kind=None, polygon=None)
    package = tmp_path / "proposals.json"; answers = tmp_path / "answers.json"
    write_json(package, dict(entries=[row]))
    response = dict(package_id=sha256(package), reviewer="tester", entries=[row])
    write_json(answers, response)
    with pytest.raises(ValueError, match="No human-accepted"):
        export_review(package, answers, tmp_path/"unreviewed")
    row.update(status="accepted", kind="complete_droplet", polygon=[[2, 2], [8, 2], [8, 8], [2, 8]])
    write_json(answers, response)
    result = export_review(package, answers, tmp_path/"accepted")
    assert result["objects"][0]["corrected"]
    assert result["unlabeled_pixels_are_negative"] is False
    assert not result["control_authorized"]
    assert cv2.imread(str(tmp_path/"accepted/one.png"), 0).sum() < 400*255
    assert not result["objects"][0]["pixel_supervision_allowed"]
    row.update(kind="wall", label_precision="coarse_region")
    write_json(answers, response)
    coarse = export_review(package, answers, tmp_path/"coarse")
    obj = coarse["objects"][0]
    assert coarse["schema"] == "reviewed-annotations-v2"
    assert obj["annotation_use"] == "search_region_only"
    assert not obj["pixel_supervision_allowed"] and "mask" not in obj
    assert (tmp_path/"coarse"/obj["region_mask"]).exists()
    mask.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mask changed"):
        export_review(package, answers, tmp_path/"tampered")


@pytest.mark.parametrize("same_hash", [False, True])
def test_visual_reference_leakage_rejected_before_loading_model(tmp_path, same_hash):
    a = image_record(tmp_path, "a"); b = deepcopy(a)
    a["role"] = "reference"; b.update(id="b", role="candidate")
    if same_hash:
        b["group"] = "other"
    else:
        b["sha256"] = "another hash"
    path = tmp_path/"manifest.json"; write_json(path, dict(records=[a, b]))
    with pytest.raises(ValueError, match="leakage"):
        build_report(path, tmp_path/"no_model", tmp_path/"no_output", 1)
    assert not (tmp_path/"no_output").exists()


def test_benchmark_uses_only_earlier_dates_and_seals_predictions(tmp_path):
    stages = []
    for date, block in (("20260101", "train"), ("20260102", "test")):
        p = pair(block)
        for index, values in enumerate((p["pre"], p["post"])):
            stages.append(dict(date=date, block=block, uid=f"{block}/{index}", q1=70., q2=20.+5*index,
                bins=dict(main=[dict(t=float(t), value=float(v)) for t, v in zip(np.arange(5, 300, 10), values)])))
    path = tmp_path/"dataset.json"; write_json(path, dict(stages=stages))
    before = run(path, tmp_path/"before")
    assert len(before["records"]) == 1
    row = before["records"][0]
    assert row["training_ids"] == ["train/0->train/1"]
    assert row["prediction_sha256"] == sha256(tmp_path/"before/prediction_000.json")
    assert "actual" not in read_json(tmp_path/"before/prediction_000.json")
    for b in stages[-1]["bins"]["main"]:
        b["value"] = 900.
    write_json(path, dict(stages=stages))
    after = run(path, tmp_path/"after")
    assert row["predictions"] == after["records"][0]["predictions"]


def test_duplicate_or_out_of_bounds_review_cannot_export(tmp_path):
    source = image_record(tmp_path)
    mask = tmp_path/"mask.png"; cv2.imwrite(str(mask), np.ones((20, 20), np.uint8)*255)
    row = dict(id="one", source=source, mask="mask.png", mask_sha256=sha256(mask), width=20, height=20,
               status="accepted", kind="complete_droplet", polygon=[[0, 0], [30, 0], [3, 3]])
    package, answers = tmp_path/"proposals.json", tmp_path/"answers.json"
    write_json(package, dict(entries=[row]))
    response = dict(package_id=sha256(package), reviewer="tester", entries=[row])
    write_json(answers, response)
    with pytest.raises(ValueError, match="outside"):
        export_review(package, answers, tmp_path/"bad")
    response["entries"] = [row, row]; write_json(answers, response)
    with pytest.raises(ValueError, match="match proposals"):
        export_review(package, answers, tmp_path/"duplicate")
