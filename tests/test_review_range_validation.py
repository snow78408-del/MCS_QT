from __future__ import annotations

import pytest

from tools.full_vision_replay import sha
from tools.review_range_validation import merge_reviewed_frames, validate_proposed_band


def test_three_visible_bodies_do_not_automatically_validate_narrow_size_band():
    prediction = [[10., 80.], [110., 180.], [210., 280.]]
    manual = [[10., 64.], [110., 180.], [210., 290.]]
    result = validate_proposed_band(prediction, manual, [0, 1, 2], 1.7)
    assert result["all_three_manually_matched"]
    assert result["manual_band_width_um"] > 2.
    assert not result["repeated_band_supported"]


def test_missing_third_body_cannot_pass_or_reuse_another_manual_body():
    prediction = [[10., 80.], [110., 180.], [210., 280.]]
    good = validate_proposed_band(prediction, prediction, [0, 1, 2], 1.)
    assert good["repeated_band_supported"]
    missing = validate_proposed_band(prediction, prediction[:2], [0, 1, 2], 1.)
    assert not missing["repeated_band_supported"]
    assert not missing["all_three_manually_matched"]
    with pytest.raises(ValueError):
        validate_proposed_band(prediction, prediction, [0, 0, 1], 1.)


def test_new_completed_annotation_overrides_same_original_without_double_count(tmp_path):
    raw = tmp_path/"raw.png"; raw.write_bytes(b"one-original")
    source = dict(id="a", q1=50, image=str(raw), image_sha256=sha(raw), t=1.)
    old = dict(id="a", review_complete=True, frame_status="annotated",
               objects=[dict(kind="complete", interval=[10., 40.])])
    new = dict(old, objects=[dict(kind="complete", interval=[10., 50.])])
    frames, replacements = merge_reviewed_frames([("old", [source], [old]), ("new", [source], [new])], {50:1.})
    assert len(frames) == 1 and frames[0]["intervals"] == [[10., 50.]]
    assert replacements[0]["endpoints_changed"]
    # An unfinished revision must not replace a completed earlier annotation.
    pending = dict(new, review_complete=False, frame_status="pending")
    frames, replacements = merge_reviewed_frames([("old", [source], [old]), ("draft", [source], [pending])], {50:1.})
    assert frames[0]["batch"] == "old" and not replacements
