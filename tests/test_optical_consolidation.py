import gzip
import json
from types import SimpleNamespace
from pathlib import Path

import cv2
import numpy as np
import pytest

from tools import consolidate_optical_replay as tool


@pytest.mark.parametrize("reviewed_geometry", [False, True])
def test_recheck_does_not_revive_original_geometry_exclusions(tmp_path, monkeypatch, reviewed_geometry):
    class Model:
        cnn = SimpleNamespace(device="cpu")
        classifier = SimpleNamespace(encoder=SimpleNamespace(device="cpu"))

        def new_session(self):
            return self

        def predict(self, view):
            return dict(intervals=[[10.0, 50.0]], model_calls=dict(cnn=1, endpoint=1, dino_crops=2))

    monkeypatch.setattr(tool, "load_reviewed_bundle", lambda path: (Model(), {}))
    parent = tmp_path / "parent"
    parent.mkdir()
    rows = []
    facts = {}
    for index, valid in enumerate((False, True)):
        source = tmp_path / f"{index}.png"
        cv2.imwrite(str(source), np.zeros((100, 100), np.uint8))
        row = dict(
            stage_id="stage",
            source=str(source),
            source_sha256=tool.sha(source),
            status="recognition_unresolved",
            registered_time_s=index * 10.0,
            phase="Q50",
            session="capture",
            session_offset_s=index * 10.0,
            flow=[50.0, 20.0],
            length_ratios=[],
            source_disposition=[],
            walls=[dict(x1=0.1, x2=0.9, y1=y, y2=y) for y in (0.2, 0.6)],
        )
        rows.append(row)
        facts[("stage", str(source))] = dict(geometry_ok=valid)
    path = parent / "frames.ndjson.gz"
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        stream.write("".join(json.dumps(r) + "\n" for r in rows))
    output = tmp_path / "output"
    output.mkdir()
    item = dict(day="20261113", phases=1, frames_source=str(path), frames_sha256=tool.sha(path), model_sources={})
    replacement = dict(bundle="dummy", domain_status="candidate")
    revised_walls = [dict(x1=0.1, x2=0.9, y1=y, y2=y) for y in (0.15, 0.65)]
    if reviewed_geometry:
        reference = Path(rows[1]["source"])
        manifest = tmp_path / "references.json"
        manifest.write_text(
            json.dumps([dict(source=str(reference), source_sha256=tool.sha(reference), walls=revised_walls)])
        )
        replacement["geometry_by_stage"] = dict(
            stage=dict(
                walls=revised_walls,
                source_shape=[100, 100],
                reference_image=str(reference),
                reference_sha256=tool.sha(reference),
                reference_manifest=str(manifest),
                reference_manifest_sha256=tool.sha(manifest),
                session="capture",
                review_basis="test reviewed geometry",
            )
        )
    result = tool.process_day(item, facts, replacement, str(output))
    assert result["counts"]["new_actual_cnn_calls"] == 1
    assert result["new_inference_devices"] == {"dummy": dict(cnn="cpu", dino="cpu")}
    with gzip.open(result["frames_source"], "rt", encoding="utf-8") as stream:
        a, b = [json.loads(line) for line in stream]
    assert "original_frame_geometry_unresolved" in a["source_disposition"]
    assert a["status"] == "recognition_unresolved" and not a["offline_node_candidate"]
    assert b["offline_node_candidate"] and b["status"] == "reviewed_optical_candidates"
    if reviewed_geometry:
        assert b["parent_walls"] == rows[1]["walls"] and b["walls"] == revised_walls
        assert b["geometry"]["source"] == "reviewed_model_reference_geometry"
        assert result["counts"]["new_reviewed_geometry_bindings"] == 1


@pytest.mark.parametrize("session,shape", [("other", [100, 100]), ("capture", [101, 100])])
def test_reviewed_geometry_rejects_changed_context_before_mutating_row(session, shape):
    row = dict(session=session, walls=[])
    with pytest.raises(ValueError, match="registered session and source dimensions"):
        tool.apply_geometry_binding(row, dict(session="capture", source_shape=[100, 100]), shape)
    assert row == dict(session=session, walls=[])


def test_reviewed_geometry_rejects_changed_reference_source(tmp_path):
    source = tmp_path / "reference.png"
    cv2.imwrite(str(source), np.zeros((100, 100), np.uint8))
    manifest = tmp_path / "references.json"
    manifest.write_text("[]")
    binding = dict(
        reference_image=str(source),
        reference_sha256=tool.sha(source),
        reference_manifest=str(manifest),
        reference_manifest_sha256=tool.sha(manifest),
    )
    source.write_bytes(b"changed")
    with pytest.raises(ValueError, match="reference changed"):
        tool.geometry_reference_sources({"stage": binding})
