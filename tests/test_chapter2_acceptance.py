from __future__ import annotations

import pytest

from tools.run_chapter2_acceptance import check_inputs, check_tracks, feedback_guard, FINAL_ARM, qualification


def test_reference_bank_cannot_reuse_a_scored_original_even_in_pilot() -> None:
    row = dict(chip_group="new_chip", flow_direction="right_to_left", source_sha256="same")
    protocol = dict(schema="chapter2-three-chip-acceptance-v1", source_hashes={}, code_hashes={},
                    development_manifests={})
    manifest = dict(chips=[dict(chip_id="new_chip", flow_direction="right_to_left",
                                startup=[row], frames=[row])])
    with pytest.raises(ValueError, match="sources must all be distinct"):
        check_inputs(protocol, manifest, True)


def test_worst_chip_feedback_failure_cannot_be_hidden_by_other_chips() -> None:
    control = dict(clean_length_frames=2, contaminated_frames=0, unknown_feedback_frames=0)
    better = dict(clean_length_frames=4, contaminated_frames=0, unknown_feedback_frames=0)
    reduced = dict(clean_length_frames=1, contaminated_frames=0, unknown_feedback_frames=0)
    summary = {
        str(i): dict(
            baseline=control, candidate=candidate, cnn_only_change=candidate,
            candidate_total_feedback_guard=guard,
            fixed_endpoint_comparison={
                "raw": dict(count=8, length_rel_p95=.2),
                "installed_mlp": dict(count=8, length_rel_p95=.1),
            },
            candidate_entries={"yolo": dict(matched=5, extra=0), "cnn": dict(matched=3, extra=1)},
            dino_fixed_pool={
                FINAL_ARM: candidate, "physics_hold_gray": control,
                "physics_open_gray": dict(contaminated_frames=1),
            },
        )
        for i, (candidate, guard) in enumerate(((better, True), (reduced, False)))
    }
    outcomes = qualification(summary)
    assert outcomes["localization"] and outcomes["endpoint"]
    assert not outcomes["whole_chain"] and not outcomes["cnn"]


@pytest.mark.parametrize("change", [dict(measurement_recall=.7), dict(strict_clean_frames=4),
                                     dict(zero_reference_submitted_frames=1), dict(bad_or_unknown_frames=3)])
def test_strict_feedback_checks_recall_clean_frames_and_scoped_errors(change):
    baseline = dict(measurement_recall=.8, strict_clean_frames=5, zero_reference_submitted_frames=0,
                    bad_or_unknown_frames=2)
    assert feedback_guard(baseline, baseline)
    assert not feedback_guard(dict(baseline, **change), baseline)


def test_dual_track_checks_operator_references_and_nonadjacent_pressure():
    controls = dict(minimum_routine_per_stratum=1, minimum_pressure_frames=2)
    routine = [dict(track="routine", stratum=stratum, operator_exact=True)
               for stratum in ("routine", "low_contrast_or_wall_contact")]
    pressure = [dict(track="pressure", stratum="hard_phase", source=f"clip/frame_hw{i}.png") for i in (10, 12)]
    check_tracks(routine + pressure, controls)
    with pytest.raises(ValueError, match="nonadjacent"):
        check_tracks(routine + [pressure[0], dict(pressure[1], source="clip/frame_hw11.png")], controls)
    with pytest.raises(ValueError, match="operator-blind"):
        check_tracks([dict(routine[0], operator_exact=False), routine[1], *pressure], controls)
