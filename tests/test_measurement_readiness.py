from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import pytest

from backend.pid_control.model_library.models import digest
from backend.vision.measurement_readiness import readiness_errors, survey_binding
from tools.run_fixed_q2_survey import CaptureLifecycleError, FixedQ2SurveySession


def make_evidence(tmp_path):
    reference = tmp_path / "reference.png"
    reference.write_bytes(b"synthetic test reference")
    plan = dict(
        flow_direction="right_to_left",
        capture_intent="measurement_survey",
        geometry_reference_image=str(reference),
        reference_walls=[dict(x1=0.1, x2=0.9, y1=0.4, y2=0.4), dict(x1=0.1, x2=0.9, y1=0.5, y2=0.5)],
        apparatus=dict(camera_unique_id="mock"),
        capture_plan=dict(requested_exposure_us=3.0, requested_fps=100.0, requested_gain=0.0),
        identification_stages=[dict(q1_ul_min=q, q2_ul_min=20.0) for q in (90.0, 100.0)],
    )
    sources = {}
    for i in range(13):
        p = tmp_path / f"synthetic_{i}.bin"
        p.write_bytes(f"synthetic readiness fixture {i}".encode())
        sources[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    names = list(sources)
    evidence = dict(
        schema="survey-measurement-readiness-v1",
        binding_sha256=digest(survey_binding(plan)),
        source_sha256=sources,
        model_source=names[11],
        blur_evidence_source=names[12],
        training_image_sha256=[sources[names[0]]],
        validation_image_sha256=[sources[p] for p in names[1:11]],
        walls_reviewed=True,
        droplet_phase_reviewed=True,
        endpoints_reviewed=True,
        complete_reference_objects=30,
        motion_bound_kind="measured_exposure_comparison",
        metrics=dict(
            endpoint_p90_px=1.0,
            length_relative_p90=0.02,
            precision=1.0,
            recall=0.98,
            valid_frame_fraction=0.95,
            motion_blur_upper_px=1.5,
        ),
        validated_flow_points=[[90.0, 20.0], [100.0, 20.0]],
    )
    p = tmp_path / "evidence.json"

    def save():
        p.write_text(json.dumps(evidence), encoding="utf-8")
        plan.update(
            measurement_readiness_file=str(p), measurement_readiness_sha256=hashlib.sha256(p.read_bytes()).hexdigest()
        )

    save()
    return plan, evidence, save


def test_only_one_explicit_raw_diagnostic_can_run_without_acceptance():
    plan = dict(flow_direction="right_to_left", capture_intent="raw_diagnostic", identification_stages=[{}])
    assert readiness_errors(plan) == []
    plan["identification_stages"].append({})
    assert readiness_errors(plan)
    plan["identification_stages"] = [{}]
    plan.pop("flow_direction")
    assert readiness_errors(plan)


def test_source_bound_validation_accepts_and_imaging_change_invalidates(tmp_path):
    plan, _, _ = make_evidence(tmp_path)
    assert not readiness_errors(plan)
    for key in ("requested_exposure_us", "requested_fps", "requested_gain"):
        modified = deepcopy(plan)
        modified["capture_plan"][key] += 1
        assert any("binding changed" in e for e in readiness_errors(modified))


@pytest.mark.parametrize(
    "change", ["bad_error", "overlap", "theoretical_blur", "missing_flow", "source_mutated", "boolean_metric"]
)
def test_claims_cannot_bypass_measured_quality_or_source_integrity(tmp_path, change):
    plan, evidence, save = make_evidence(tmp_path)
    if change == "bad_error":
        evidence["metrics"]["endpoint_p90_px"] = 8.6
    elif change == "overlap":
        evidence["validation_image_sha256"][0] = evidence["training_image_sha256"][0]
    elif change == "theoretical_blur":
        evidence["motion_bound_kind"] = "Q_over_area_budget"
    elif change == "missing_flow":
        evidence["validated_flow_points"].pop()
    elif change == "boolean_metric":
        evidence["metrics"]["precision"] = True
    else:
        from pathlib import Path

        Path(evidence["model_source"]).write_bytes(b"mutated")
    save()
    assert readiness_errors(plan)


def test_direct_session_start_rejects_unvalidated_multi_node_before_pump(monkeypatch):
    session = object.__new__(FixedQ2SurveySession)
    session.plan = dict(flow_direction="right_to_left", identification_stages=[{}, {}])
    monkeypatch.setattr(
        "tools.run_fixed_q2_survey.ResponseSession._start_infusion", lambda self: pytest.fail("pump was touched")
    )
    with pytest.raises(CaptureLifecycleError, match="readiness"):
        session._start_infusion()
    monkeypatch.setattr(
        "tools.run_fixed_q2_survey.ResponseSession.run", lambda self: pytest.fail("hardware lifecycle was touched")
    )
    with pytest.raises(CaptureLifecycleError, match="readiness"):
        session.run()
