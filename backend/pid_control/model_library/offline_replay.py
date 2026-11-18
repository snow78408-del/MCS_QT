"""Earlier-date, predict-before-observe replay on actual archived input paths."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
import math
import re

import numpy as np

from ..historical_adapter import flow_features
from .learning import fit_model
from .models import ResponseExperiment, canonical, digest
from .online_learning import CausalStepLearner, LearningSettings


def forecast_step(record: ResponseExperiment, model, *, settings: LearningSettings | None = None,
                  horizons_s: tuple[int, ...] = (10, 30, 60)) -> tuple[list[dict], list[dict]]:
    """Only regular ten-second historical bins; representative times are not availability times."""
    if (not record.eligible or not model.supports_change(record.q_before, record.q_after)
            or record.measurement_domain != model.measurement_domain or record.conditions != model.conditions):
        raise ValueError("admitted response in the model's condition and input support required")
    if not np.allclose(record.times_s, 5. + 10. * np.arange(len(record.times_s)), atol=1e-8, rtol=0.):
        raise ValueError("explicit ten-second bin centers at5,15,... required for historical replay")
    if not horizons_s or any(type(h) is not int or h <= 0 or h % 10 for h in horizons_s):
        raise ValueError("positive ten-second-multiple horizons required")
    delta = flow_features(record.q_after, model.quadratic) - flow_features(record.q_before, model.quadratic)
    learner = CausalStepLearner(model.coefficients, delta, tau_s=model.tau_s, delay_s=model.delay_s,
                                times_s=record.times_s, settings=settings)
    rows = []
    for origin in range(-1, len(record.times_s) - 1):
        if origin >= 0:
            value = record.lengths_px[origin]
            learner.observe_slot(origin, None if value is None else math.log(value / record.baseline_length_px))
        for horizon in horizons_s:
            target = origin + horizon // 10
            if target >= len(record.times_s):
                continue
            prediction = learner.forecast(target)
            rows.append(dict(record_id=record.record_id, session_id=record.session_id,
                             origin_s=float((origin + 1) * 10), available_through_slot=origin,
                             target_slot=target, horizon_s=horizon,
                             target_window_s=[float(target * 10), float((target + 1) * 10)],
                             target_representative_time_s=float(record.times_s[target]),
                             predicted_log_ratios=prediction["means"],
                             declared_variances=prediction["variances"],
                             regime_mode=learner.regime_mode))
    return rows, learner.events


def _summarize(rows: list[dict]) -> dict:
    grouped: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        truth = row["observed_log_ratio"]
        if truth is None:
            continue
        for method, prediction in row["predicted_log_ratios"].items():
            grouped[(row["form"], row["horizon_s"], method)][row["session_id"]].append((prediction - truth, row))
    summary = {}
    for (form, horizon, method), sessions in grouped.items():
        mse = float(np.mean([np.mean([error ** 2 for error, _ in values]) for values in sessions.values()]))
        mae = float(np.mean([np.mean([abs(error) for error, _ in values]) for values in sessions.values()]))
        band = []
        for values in sessions.values():
            hits = [abs(error) <= 1.6448536269514722 * math.sqrt(row["declared_variances"][method])
                    for error, row in values if method in row["declared_variances"]]
            if hits:
                band.append(float(np.mean(hits)))
        summary[f"{form}/{horizon}/{method}"] = dict(
            log_rmse=math.sqrt(mse), log_mae=mae, sessions=len(sessions),
            curves=len({row["record_id"] for values in sessions.values() for _, row in values}),
            forecasts=sum(len(values) for values in sessions.values()),
            nominal_90pct_band_empirical_coverage=float(np.mean(band)) if band else None,
            confidence_calibrated=False,
        )
    return summary


def evaluate_causal_replay(records: list[ResponseExperiment], *, settings: LearningSettings | None = None) -> dict:
    settings = settings or LearningSettings()
    eligible = [r for r in records if r.eligible and r.role == "adaptation"]
    if len({r.record_id for r in eligible}) != len(eligible):
        raise ValueError("unique replay source identities required")
    if any(not re.fullmatch(r"\d{8}/.+", r.session_id) for r in eligible):
        raise ValueError("replay requires explicit YYYYMMDD/session groups")
    cohorts: dict[str, list] = defaultdict(list)
    for record in eligible:
        cohorts[canonical([record.measurement_domain, record.conditions])].append(record)
    rows, exclusions, events, folds = [], [], [], []
    supported: dict[str, set] = dict(linear=set(), quadratic=set())
    for members in cohorts.values():
        for date in sorted({r.session_id[:8] for r in members}):
            train = [r for r in members if r.session_id[:8] < date]
            test = [r for r in members if r.session_id[:8] == date]
            for quadratic in (False, True):
                form = "quadratic" if quadratic else "linear"
                try:
                    model = fit_model(train, quadratic=quadratic, family=f"causal-replay/{form}")
                except ValueError as exc:
                    exclusions.extend(dict(record_id=r.record_id, form=form, reason=str(exc)) for r in test)
                    continue
                folds.append(dict(form=form, evaluation_date=date, training_ids=list(model.training_ids),
                                  training_dates=sorted({r.session_id[:8] for r in train}), model=asdict(model)))
                for record in test:
                    try:
                        forecasts, alarms = forecast_step(record, model, settings=settings)
                    except (ValueError, OverflowError) as exc:
                        exclusions.append(dict(record_id=record.record_id, form=form, reason=str(exc)))
                        continue
                    supported[form].add(record.record_id)
                    # Scoring is separate from forecast generation; no future
                    # label, missing mask or held-out score enters the learner.
                    for row in forecasts:
                        value = record.lengths_px[row["target_slot"]]
                        rows.append(dict(row, form=form,
                                         observed_log_ratio=None if value is None else math.log(value / record.baseline_length_px)))
                    events.extend(dict(event, record_id=record.record_id, form=form) for event in alarms)
    common = supported["linear"] & supported["quadratic"]
    common_rows = [r for r in rows if r["record_id"] in common]
    return dict(schema="offline-causal-library-replay-v1", settings=asdict(settings),
                source_hashes={r.record_id: digest(asdict(r)) for r in records},
                available_curves=len(eligible), supported_by_form={k: sorted(v) for k, v in supported.items()},
                common_supported_curves=sorted(common), summary_common_support=_summarize(common_rows),
                summary_each_form_support=_summarize(rows), folds=folds, forecasts=rows,
                exclusions=exclusions, change_events=events,
                task="isolated-step future-bin prediction with causal prefix adaptation",
                historical_statistic="candidate ten-second length bin; no independent droplet truth",
                live_controller_evaluated=False, cross_chip_transfer_verified=False,
                control_counterfactual=False, hardware_requested=False, control_authorized=False,
                note="Fixed declared priors; retrospective development data. Within-step updates do not identify "
                     "two independent actuator gains. Empirical bands are not calibrated confidence intervals.")
