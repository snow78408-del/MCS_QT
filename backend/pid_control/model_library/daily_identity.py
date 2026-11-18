"""Operator-reported daily chip grouping, separate from registered physical IDs."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import date
import math
import re

import numpy as np

from .learning import fit_model, predict_lengths
from .models import ResponseExperiment, canonical, digest


@dataclass(frozen=True)
class DailyChipPolicy:
    evidence: str
    reported_on: str
    record_overrides: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.evidence, str) or not self.evidence.strip():
            raise ValueError("operator evidence for daily grouping required")
        date.fromisoformat(self.reported_on)
        if any(not isinstance(k, str) or not k.strip() or not isinstance(v, str) or not v.strip()
               for k, v in self.record_overrides.items()):
            raise ValueError("explicit record-to-group exception labels required")
        object.__setattr__(self, "record_overrides", dict(self.record_overrides))


def records_fingerprint(records: list[ResponseExperiment]) -> str:
    if len({r.record_id for r in records}) != len(records):
        raise ValueError("duplicate source record identities")
    return digest([asdict(r) for r in sorted(records, key=lambda r: r.record_id)])


def session_day(session_id: str) -> str | None:
    if not isinstance(session_id, str) or not re.fullmatch(r"\d{8}/.+", session_id):
        return None
    try:
        date.fromisoformat(f"{session_id[:4]}-{session_id[4:6]}-{session_id[6:8]}")
    except ValueError:
        return None
    return session_id[:8]


def build_daily_grouping(records: list[ResponseExperiment], policy: DailyChipPolicy) -> dict:
    fingerprint = records_fingerprint(records)
    if set(policy.record_overrides) - {r.record_id for r in records}:
        raise ValueError("daily exception refers to unknown source records")
    admitted = [r for r in records if r.eligible and r.role == "adaptation"]
    by_day = defaultdict(list)
    for record in admitted:
        day = session_day(record.session_id)
        if day:
            by_day[day].append(record)
    known_by_day = {day: {r.chip_id for r in rows if r.chip_id} for day, rows in by_day.items()}
    assignments, excluded = [], []
    for record in sorted(records, key=lambda r: r.record_id):
        if not record.eligible or record.role != "adaptation":
            excluded.append(dict(record_id=record.record_id, reason="ineligible_or_nonadaptation"))
            continue
        day = session_day(record.session_id)
        override = policy.record_overrides.get(record.record_id)
        if record.chip_id:
            group, basis = f"registered:{record.chip_id}", "registered_chip_id"
            if override is not None and override != group:
                raise ValueError("daily exceptions cannot overwrite a registered chip identity")
        elif override is not None:
            group, basis = override, "operator_record_exception"
        elif day is None:
            excluded.append(dict(record_id=record.record_id, reason="missing_or_invalid_session_day"))
            continue
        elif len(known_by_day[day]) > 1:
            excluded.append(dict(record_id=record.record_id, reason="multiple_registered_chips_on_day"))
            continue
        elif known_by_day[day]:
            group = "registered:" + next(iter(known_by_day[day]))
            basis = "operator_daily_association_with_registered_chip"
        else:
            group, basis = f"operator-day:{day}", "operator_daily_default"
        assignments.append(dict(record_id=record.record_id, session_id=record.session_id, day=day,
                                group_id=group, original_chip_id=record.chip_id, basis=basis,
                                physical_chip_id_explicit=record.chip_id is not None))
    groups = []
    for group_id in sorted({a["group_id"] for a in assignments}):
        rows = [a for a in assignments if a["group_id"] == group_id]
        groups.append(dict(group_id=group_id, record_ids=[a["record_id"] for a in rows], records=len(rows),
                           days=sorted({a["day"] for a in rows if a["day"]}),
                           bases=sorted({a["basis"] for a in rows}),
                           contains_daily_assumption=any(a["basis"] != "registered_chip_id" for a in rows)))
    explicit_cross_day = [g for g in groups if g["group_id"].startswith("registered:") and len(g["days"]) > 1]
    payload = dict(schema="operator-daily-chip-grouping-v1", kind="operator_daily_chip_grouping",
        policy=asdict(policy), source_records_sha256=fingerprint, assignments=assignments, groups=groups,
        excluded=excluded, summary=dict(admitted_adaptation_curves=len(admitted), dated_experiment_days=len(by_day),
            candidate_chip_groups=len(groups), assigned_curves=len(assignments),
            explicitly_registered_chips=len({r.chip_id for r in admitted if r.chip_id}),
            original_missing_chip_id_curves=sum(not r.chip_id for r in admitted),
            daily_assumption_curves=sum(a["basis"] != "registered_chip_id" for a in assignments)),
        explicit_cross_day_groups=[g["group_id"] for g in explicit_cross_day],
        all_dates_guaranteed_different_chips=False, physical_identity_verified=False,
        raw_records_changed=False, control_authorized=False)
    payload["version"] = digest(payload)
    return payload


def validate_daily_grouping(records: list[ResponseExperiment], grouping: dict) -> None:
    if (grouping.get("schema") != "operator-daily-chip-grouping-v1"
            or grouping.get("source_records_sha256") != records_fingerprint(records)):
        raise ValueError("stale daily grouping or incompatible source records")
    expected = build_daily_grouping(records, DailyChipPolicy(**grouping["policy"]))
    # Archive IDs are storage metadata, never part of the immutable payload.
    actual = {k: v for k, v in grouping.items() if k != "archive_id"}
    if actual != expected:
        raise ValueError("daily grouping assignments/version do not match operator policy")


def evaluate_daily_groups(records: list[ResponseExperiment], grouping: dict) -> dict:
    validate_daily_grouping(records, grouping)
    by_id = {r.record_id: r for r in records}
    assignment = {a["record_id"]: a["group_id"] for a in grouping["assignments"]}
    cohorts = defaultdict(list)
    for uid in assignment:
        record = by_id[uid]
        cohorts[canonical([record.measurement_domain, record.conditions])].append(record)
    rows, rejected = [], []
    for members in cohorts.values():
        for held_out in sorted({assignment[r.record_id] for r in members}):
            training = [r for r in members if assignment[r.record_id] != held_out]
            testing = [r for r in members if assignment[r.record_id] == held_out]
            training_groups = sorted({assignment[r.record_id] for r in training})
            for quadratic in (False, True):
                form = "quadratic" if quadratic else "linear"
                try:
                    model = fit_model(training, quadratic=quadratic, family=f"daily-group-heldout/{form}")
                except ValueError as error:
                    rejected.extend(dict(record_id=r.record_id, group_id=held_out, form=form, reason=str(error)) for r in testing)
                    continue
                for record in testing:
                    try:
                        prediction = predict_lengths(model, record)
                        observation = np.asarray([np.nan if v is None else v for v in record.lengths_px])
                        valid = np.isfinite(observation)
                        errors = np.log(prediction[valid] / observation[valid])
                        baseline = np.log(record.baseline_length_px / observation[valid])
                        rows.append(dict(record_id=record.record_id, group_id=held_out, form=form,
                            training_groups=training_groups, training_ids=list(model.training_ids),
                            log_mse=float(np.mean(errors ** 2)), persistence_log_mse=float(np.mean(baseline ** 2))))
                    except (ValueError, OverflowError) as error:
                        rejected.append(dict(record_id=record.record_id, group_id=held_out, form=form, reason=str(error)))
    common = {r["record_id"] for r in rows if r["form"] == "linear"} & {r["record_id"] for r in rows if r["form"] == "quadratic"}
    summary = {}
    for form in ("linear", "quadratic"):
        selected = [r for r in rows if r["form"] == form and r["record_id"] in common]
        groups = defaultdict(list)
        for row in selected:
            groups[row["group_id"]].append(row)
        summary[form] = dict(common_records=len(selected), scored_groups=len(groups),
            group_equal_log_rmse=math.sqrt(float(np.mean([np.mean([r["log_mse"] for r in values]) for values in groups.values()]))) if groups else None,
            persistence_log_rmse=math.sqrt(float(np.mean([np.mean([r["persistence_log_mse"] for r in values]) for values in groups.values()]))) if groups else None)
    return dict(schema="daily-chip-group-heldout-v1", grouping_version=grouping["version"],
                identity_basis="operator_reported_daily_default_with_explicit_id_exceptions",
                rows=rows, rejected=rejected, summary=summary, common_supported_records=sorted(common),
                conditional_on_daily_grouping=True, retrospective=True, cross_chip_transfer_verified=False,
                physical_chip_identity_verified=False, formal_control_authorized=False,
                note="Whole candidate chip groups held out within measurement/condition cohorts. "
                     "Daily groups follow operator history and remain revisable; this is not a chronological forward test.")
