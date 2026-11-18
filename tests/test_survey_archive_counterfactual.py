from __future__ import annotations

from copy import deepcopy
import hashlib

import pytest

from backend.pid_control.model_library import ChipContext, ModelLibrary
from backend.pid_control.model_library.survey_archive import archive_reviewed_survey
from backend.pid_control.survey_counterfactual import ConditionalSurveyPath
from backend.vision.endpoint_review_policy import interval_review_status


def test_near_edge_complete_reference_remains_reviewable_and_occlusion_remains_excluded():
    assert interval_review_status([449.0, 505.0], 520) == "reviewable_candidate"
    assert interval_review_status([0.0, 50.0], 520) == "image_truncated"
    assert interval_review_status([480.0, 519.0], 520) == "image_truncated"
    assert interval_review_status([200.0, 270.0], 520, [[220.0, 250.0]]) == "explicit_uncertain_or_occluded_region"


def test_archive_preserves_unqualified_data_without_creating_response_or_models(tmp_path):
    library = ModelLibrary(tmp_path / "shared.sqlite3")
    key = library.create_private(ChipContext("test-chip", "unreviewed", dict(fluid="unknown")))
    source = tmp_path / "source.json"
    source.write_text("{}")
    manifest = dict(
        schema="reviewed-survey-evidence-v1",
        measurement_accepted=False,
        training_eligible=False,
        control_authorized=False,
        pump_status="verified_post_replacement",
        flow_direction="right_to_left",
        sources=[dict(path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest())],
        sessions=[dict(session="source-session")],
        reference_annotations=dict(walls=4, endpoints=18),
    )
    uid = archive_reviewed_survey(library, context_key=key, manifest=manifest)
    assert uid == archive_reviewed_survey(library, context_key=key, manifest=manifest)
    assert not library.experiments() and not library.models()
    assert library.summary()["reviewed_survey_source_sessions"] == 1
    archive = next(a for a in library.archives() if a["archive_id"] == uid)
    assert not archive["training_permissions"]["diameter_response_models"]
    bad = deepcopy(manifest)
    bad["measurement_accepted"] = True
    with pytest.raises(ValueError):
        archive_reviewed_survey(library, context_key=key, manifest=bad)
    source.write_text("changed")
    with pytest.raises(ValueError, match="source"):
        archive_reviewed_survey(library, context_key=key, manifest=manifest)


def test_conditional_branch_inverse_band_and_no_actual_user_range_claim():
    path = ConditionalSurveyPath((90.0, 100.0, 110.0), (71.0, 74.0, 77.0), 20.0, "conditional-fixture")
    assert path.suggest(75.0, current_q1=100.0)["suggested_q1_ul_min"] == pytest.approx(103.3333333)
    assert path.suggest_band(74.0, 76.0, current_q1=100.0)["target_um"] == 75.0
    assert path.range_report()["verified_user_selectable_range_um"] is None
    with pytest.raises(ValueError):
        path.suggest(80.0, current_q1=100.0)
    boundary_band = path.suggest_band(70.5, 71.5, current_q1=100.0)
    assert boundary_band["target_um"] == 71.0
    assert boundary_band["suggested_q1_ul_min"] == 90.0
    with pytest.raises(ValueError):
        path.suggest_band(69.0, 70.0, current_q1=100.0)
    with pytest.raises(ValueError):
        path.diameter(100.0, 21.0)


def test_nonmonotone_path_selects_nearest_bracket_without_erasing_branch():
    path = ConditionalSurveyPath((40.0, 60.0, 80.0), (72.0, 70.0, 74.0), 20.0, "conditional-fixture")
    assert path.suggest(71.0, current_q1=75.0)["nearest_bracketing_nodes_q1"] == [60.0, 80.0]
    assert path.suggest(71.0, current_q1=45.0)["nearest_bracketing_nodes_q1"] == [40.0, 60.0]


def test_existing_controller_runs_inside_conditional_scalar_path_without_devices():
    from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter
    from tools.survey_repair_study import simulate

    path = ConditionalSurveyPath((90.0, 100.0, 110.0), (71.0, 74.0, 77.0), 20.0, "synthetic-counterfactual-fixture")
    points = [
        dict(
            q1=q,
            width_um=50.0,
            depth_um=50.0,
            conditional_axial_length_um=plug_length_px_from_equivalent_diameter(d, 50.0, 50.0),
        )
        for q, d in zip(path.q1, path.diameters_um)
    ]
    scenario = dict(name="fixture", tau_s=20.0, delay_s=5.0, gain=1.0, bias_um=0.0, noise_um=0.05)
    result = simulate(path, points, scenario, 90.0, 75.0, 1)
    assert result["actual_device_operations"] == 0
    assert result["transactions"] > 0
    assert 90 <= result["final_q1"] <= 110
    assert max(result["commanded_volume_upper_ul"]) <= 1000.0
    assert result["elapsed_with_stop_reserve_s"] <= 480.0
    assert not result["real_control_success_rate_measured"]
