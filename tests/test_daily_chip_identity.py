from __future__ import annotations

from dataclasses import asdict, replace
import copy
import json

import pytest

from backend.pid_control.model_library.daily_identity import (
    DailyChipPolicy, build_daily_grouping, evaluate_daily_groups, validate_daily_grouping,
)
from backend.pid_control.model_library.storage import ModelLibrary
from test_model_library import experiment
from tools.manage_model_library import main


POLICY = DailyChipPolicy("Operator reports that a different chip was generally used each day", "2026-11-11")


def records():
    return [experiment(f"{day}-{i}", after=q, session=f"{day}/session-{i}", chip=None)
            for day in ("20261008", "20261013", "20261016")
            for i, q in enumerate(((65., 22.), (60., 24.), (55., 21.)))]


def test_operator_day_groups_are_provisional_and_raw_records_unchanged():
    rows = records()
    before = [asdict(r) for r in rows]
    grouping = build_daily_grouping(rows, POLICY)
    assert grouping["summary"]["candidate_chip_groups"] == 3
    assert grouping["summary"]["daily_assumption_curves"] == 9
    assert grouping["summary"]["explicitly_registered_chips"] == 0
    assert not grouping["physical_identity_verified"]
    assert [asdict(r) for r in rows] == before and all(r.chip_id is None for r in rows)


def test_registered_chip_used_across_days_is_not_split():
    rows = [replace(r, chip_id="reused-chip") for r in records()]
    grouping = build_daily_grouping(rows, POLICY)
    assert grouping["summary"]["candidate_chip_groups"] == 1
    assert grouping["explicit_cross_day_groups"] == ["registered:reused-chip"]
    assert len(grouping["groups"][0]["days"]) == 3


def test_one_registered_identity_can_anchor_daily_association_without_verifying_unknowns():
    rows = records()
    rows[0] = replace(rows[0], chip_id="registered1")
    grouping = build_daily_grouping(rows, POLICY)
    associated = [a for a in grouping["assignments"] if a["day"] == "20261008"]
    assert {a["group_id"] for a in associated} == {"registered:registered1"}
    assert sum(a["physical_chip_id_explicit"] for a in associated) == 1
    assert not grouping["all_dates_guaranteed_different_chips"]


def test_multiple_chips_same_day_leave_unlabelled_curves_ambiguous():
    rows = records()[:3]
    rows[0], rows[1] = replace(rows[0], chip_id="first"), replace(rows[1], chip_id="second")
    grouping = build_daily_grouping(rows, POLICY)
    assert grouping["summary"]["candidate_chip_groups"] == 2
    assert grouping["excluded"] == [dict(record_id=rows[2].record_id, reason="multiple_registered_chips_on_day")]


def test_explicit_record_exception_can_split_a_day_or_merge_days():
    rows = records()
    policy = replace(POLICY, record_overrides={rows[0].record_id: "operator-exception:shared-chip",
                                             rows[3].record_id: "operator-exception:shared-chip"})
    grouping = build_daily_grouping(rows, policy)
    shared = next(g for g in grouping["groups"] if g["group_id"] == "operator-exception:shared-chip")
    assert len(shared["days"]) == 2 and shared["contains_daily_assumption"]
    assert grouping["summary"]["candidate_chip_groups"] == 4


def test_override_cannot_overwrite_registered_identity_or_unknown_source():
    rows = records()
    rows[0] = replace(rows[0], chip_id="registered")
    with pytest.raises(ValueError, match="overwrite"):
        build_daily_grouping(rows, replace(POLICY, record_overrides={rows[0].record_id: "different"}))
    with pytest.raises(ValueError, match="unknown source"):
        build_daily_grouping(rows, replace(POLICY, record_overrides={"not-present": "group"}))


@pytest.mark.parametrize("session", ["no-date", "20260230/session", "20261101", "prefix-20261101/session"])
def test_missing_or_invalid_date_not_inferred_from_filename(session):
    row = replace(records()[0], session_id=session, source="20261101_in_filename.json")
    grouping = build_daily_grouping([row], POLICY)
    assert grouping["summary"]["candidate_chip_groups"] == 0
    assert grouping["excluded"][0]["reason"] == "missing_or_invalid_session_day"


@pytest.mark.parametrize("change", [dict(pump_status="unknown"), dict(pump_status="pre_replacement"),
                                    dict(role="validation"), dict(quality_accepted=False)])
def test_daily_grouping_never_grants_training_admission(change):
    grouping = build_daily_grouping([replace(records()[0], **change)], POLICY)
    assert grouping["summary"]["admitted_adaptation_curves"] == 0
    assert grouping["summary"]["candidate_chip_groups"] == 0


def test_grouping_is_order_invariant_and_stale_or_tampered_views_rejected():
    rows = records()
    grouping = build_daily_grouping(rows, POLICY)
    assert grouping == build_daily_grouping(list(reversed(rows)), POLICY)
    validate_daily_grouping(rows, grouping)
    with pytest.raises(ValueError, match="stale"):
        validate_daily_grouping([replace(rows[0], chip_id="new"), *rows[1:]], grouping)
    changed = copy.deepcopy(grouping)
    changed["assignments"][0]["group_id"] = "tampered"
    with pytest.raises(ValueError, match="version"):
        validate_daily_grouping(rows, changed)


def test_whole_group_holdout_keeps_all_same_day_curves_out_of_training():
    rows = records()
    grouping = build_daily_grouping(rows, POLICY)
    result = evaluate_daily_groups(rows, grouping)
    assert result["rows"] and result["conditional_on_daily_grouping"]
    assert not result["cross_chip_transfer_verified"] and result["retrospective"]
    by_id = {a["record_id"]: a["group_id"] for a in grouping["assignments"]}
    for row in result["rows"]:
        assert row["group_id"] not in row["training_groups"]
        assert all(by_id[uid] != row["group_id"] for uid in row["training_ids"])


def test_cli_archives_policy_idempotently_without_rewriting_records_or_models(tmp_path, capsys):
    library = ModelLibrary(tmp_path / "source.sqlite3")
    rows = records()
    library.add_experiments(rows)
    before = library.experiments()
    args = ["--database", str(library.path), "group-daily-chips", "--evidence", POLICY.evidence,
            "--reported-on", POLICY.reported_on, "--output", str(tmp_path / "report.json")]
    assert main(args) == 0
    capsys.readouterr()
    assert library.experiments() == before and library.models() == []
    summary = library.summary()
    assert summary["known_historical_chips"] == 0
    assert summary["operator_daily_groupings"][0]["candidate_chip_groups"] == 3
    assert summary["archives"] == 1
    with pytest.raises(FileExistsError):
        main(args)
    args[-1] = str(tmp_path / "same-policy.json")
    assert main(args) == 0
    assert library.summary()["archives"] == 1
    payload = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert payload["grouping"]["policy"]["evidence"] == POLICY.evidence


def test_stale_daily_grouping_is_not_presented_as_current_summary(tmp_path):
    library = ModelLibrary(tmp_path / "library.sqlite3")
    library.add_experiments(records())
    library.archive(build_daily_grouping(library.experiments(), POLICY))
    library.add_experiments([experiment("extra", session="20261030/extra", chip=None)])
    assert library.summary()["operator_daily_groupings"] == []
