from __future__ import annotations

import pytest

from tools.audit_reviewed_recognition import compare,aggregate


def test_recall_does_not_hide_missing_complete_bodies_or_extra_predictions():
    result=compare([[10.,50.],[120.,140.]],[[10.,50.],[60.,100.]],200)
    assert result['matched']==1 and result['missed']==1 and result['extra']==1
    assert aggregate([result])['recall']==.5


def test_size_bias_is_scored_separately_from_detection_recall():
    result=compare([[20.,80.]],[[10.,90.]],200)
    summary=aggregate([result])
    assert summary['recall']==1 and summary['mean_signed_relative_length_error']==-.25
    assert summary['undersized_more_than_10_percent']==1
    assert summary['measurement_precision'] == 0
    assert summary['measurement_recall'] == 0


def test_measurement_precision_counts_wrong_sizes_and_false_positives():
    summary = aggregate([compare([[10.,90.],[115.,185.],[210.,250.]],
                                  [[10.,90.],[100.,200.]],300)])
    assert summary['matched'] == 2 and summary['extra'] == 1
    assert summary['measurement_precision'] == pytest.approx(1/3)
    assert summary['measurement_recall'] == .5


def test_reference_overlapping_exclusion_cannot_masquerade_as_a_detector_miss():
    with pytest.raises(ValueError,match='scoring scope'):
        compare([],[[30.,80.]],200,excluded=[[70,100]])


def test_endpoint_overshoot_into_uncertain_region_keeps_match_and_size_error():
    result=compare([[10.,60.]],[[10.,50.]],200,excluded=[[55.,100.]])
    assert result['matched']==1 and not result['missed']
    assert result['matches'][0]['signed_relative_length_error']==.25


@pytest.mark.parametrize('pair',[[-1.,40.],[0.,40.],[10.,199.]])
def test_incomplete_reference_is_not_a_valid_size_truth(pair):
    with pytest.raises(ValueError,match='complete'):
        compare([], [pair],200)


def test_replay_gallery_supports_mixed_channel_widths(tmp_path, monkeypatch):
    import hashlib
    import json

    import cv2
    import numpy as np

    from tools import audit_reviewed_recognition as audit

    class ReviewedModel:
        metadata = {"training_image_sha256": []}

        def predict(self, view, *, ignored_ranges):
            return {"intervals": [[20., 60.]]}

    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(audit, "load_reviewed_bundle", lambda path: (
        ReviewedModel(), {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}
    ))
    records = []
    for index, width in enumerate((540, 523)):
        source = tmp_path / f"frame_{index}.png"
        assert cv2.imwrite(str(source), np.zeros((80, 600), np.uint8))
        walls = [dict(x1=10/600, x2=(10+width)/600, y1=y/80, y2=y/80) for y in (20, 60)]
        records.append(dict(source=str(source), source_sha256=audit.sha(source),
                            walls=walls, q1=40, target_s=index, references=[[20., 60.]]))
    manifest = tmp_path / "references.json"
    manifest.write_text(json.dumps(records), encoding="utf-8")
    output = tmp_path / "audit"

    assert audit.run(manifest, bundle, output)["matched"] == 2
    assert cv2.imread(str(output / "overlay_0.png")).shape == (488, 1060, 3)
    assert (output / "completion.json").is_file()


def test_numpy_original_is_supported_and_failed_decode_is_explicit(tmp_path):
    import numpy as np
    from tools.audit_reviewed_recognition import load_original
    image=np.arange(600,dtype=np.uint8).reshape(20,30)
    source=tmp_path/'original.npy'
    np.save(source,image)
    np.testing.assert_array_equal(load_original(source),image)
    bad=tmp_path/'bad.png'
    bad.write_bytes(b'not an image')
    with pytest.raises(ValueError,match='grayscale original'):
        load_original(bad)
