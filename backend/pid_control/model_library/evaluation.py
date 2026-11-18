"""Report actual forward-date coverage and errors without borrowing held-out labels."""
from __future__ import annotations

from collections import defaultdict
import math
import re

import numpy as np

from .learning import fit_model, predict_lengths
from .models import ResponseExperiment, canonical


def evaluate_forward_dates(records: list[ResponseExperiment]) -> dict:
    records = [r for r in records if r.eligible and r.role == "adaptation"]
    if any(not re.fullmatch(r"\d{8}/.+", r.session_id) for r in records):
        raise ValueError("forward-date evaluation requires explicit YYYYMMDD/session identifiers")
    rows, rejected = [], []
    cohorts: dict[str, list] = defaultdict(list)
    for record in records:
        cohorts[canonical([record.measurement_domain, record.conditions])].append(record)
    for members in cohorts.values():
        for date in sorted({r.session_id[:8] for r in members}):
            train = [r for r in members if r.session_id[:8] < date]
            test = [r for r in members if r.session_id[:8] == date]
            for quadratic in (False, True):
                form = "quadratic" if quadratic else "linear"
                try:
                    model = fit_model(train, quadratic=quadratic, family=f"forward-check/{form}")
                except ValueError as exc:
                    rejected.extend(dict(record_id=r.record_id, form=form, reason=str(exc)) for r in test)
                    continue
                for record in test:
                    try:
                        predicted = predict_lengths(model, record)
                        observed = np.asarray([np.nan if v is None else v for v in record.lengths_px])
                        valid = np.isfinite(observed)
                        errors = np.log(predicted[valid] / observed[valid])
                        baseline = np.log(record.baseline_length_px / observed[valid])
                        rows.append(dict(record_id=record.record_id, session_id=record.session_id,
                                         date=date, form=form, log_mse=float(np.mean(errors ** 2)),
                                         persistence_log_mse=float(np.mean(baseline ** 2)),
                                         points=int(valid.sum()), training_ids=list(model.training_ids),
                                         training_dates=sorted({r.session_id[:8] for r in train})))
                    except (ValueError, OverflowError) as exc:
                        rejected.append(dict(record_id=record.record_id, form=form, reason=str(exc)))
    common = {r["record_id"] for r in rows if r["form"] == "linear"} & {
        r["record_id"] for r in rows if r["form"] == "quadratic"}
    scores = {}
    for form in ("linear", "quadratic"):
        selected = [r for r in rows if r["form"] == form and r["record_id"] in common]
        sessions: dict[str, list] = defaultdict(list)
        for row in selected:
            sessions[row["session_id"]].append(row)
        if not sessions:
            scores[form] = dict(records=0, sessions=0, log_rmse=None, persistence_log_rmse=None)
            continue
        scores[form] = dict(records=len(selected), sessions=len(sessions),
                            log_rmse=math.sqrt(float(np.mean([np.mean([r["log_mse"] for r in group])
                                                              for group in sessions.values()]))),
                            persistence_log_rmse=math.sqrt(float(np.mean([
                                np.mean([r["persistence_log_mse"] for r in group]) for group in sessions.values()]))))
    known = sorted({r.chip_id for r in records if r.chip_id})
    return dict(schema="response-library-forward-date-check-v1", available_records=len(records),
                common_supported_records=sorted(common), summary=scores, rows=rows, rejected=rejected,
                known_chip_ids=known, cross_chip_transfer_verified=False,
                private_adaptation_evaluated=False, real_closed_loop_verified=False,
                note="Retrospective earlier-date model fits, common-supported response blocks only. "
                     "Rejected blocks remain in the report; unknown chip IDs cannot establish cross-chip separation.")
