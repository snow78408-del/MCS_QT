"""Small-data model selection, local calibration and non-executing probe hints."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math

import numpy as np
from scipy.optimize import minimize_scalar

from ..historical_adapter import MeasurementAnchor, flow_features
from .models import ChipContext, ResponseExperiment, ResponseModel, digest


@dataclass(frozen=True)
class MatchPolicy:
    # Engineering thresholds in log length, NOT confidence probabilities.
    maximum_log_rmse: float = .03
    minimum_score_gap: float = .1
    calibration_regularization: float = .0001
    minimum_scale: float = .25
    maximum_scale: float = 4.
    validation_baseline_ratio: float = .95

    def __post_init__(self) -> None:
        if (not all(math.isfinite(v) and v > 0 for v in asdict(self).values())
                or self.minimum_score_gap >= 1 or self.validation_baseline_ratio >= 1
                or not self.minimum_scale < 1 < self.maximum_scale):
            raise ValueError("finite positive model matching thresholds required")


def _arrays(record: ResponseExperiment) -> tuple[np.ndarray, np.ndarray]:
    observed = np.asarray([np.nan if v is None else v for v in record.lengths_px])
    valid = np.isfinite(observed)
    return np.asarray(record.times_s)[valid], observed[valid]


def fit_model(records: list[ResponseExperiment], *, quadratic: bool, family: str,
              parent_version: str | None = None) -> ResponseModel:
    """Equal experiment weights; fixed lag/delay grid and ridge, no validation rows."""
    if (not records or any(not r.eligible or r.role != "adaptation" for r in records)
            or len({r.record_id for r in records}) != len(records)):
        raise ValueError("unique admitted adaptation experiments required")
    first = records[0]
    if any(r.conditions != first.conditions or r.measurement_domain != first.measurement_domain for r in records):
        raise ValueError("fit each measurement/condition cohort separately")
    vectors = np.asarray([flow_features(r.q_after, quadratic) - flow_features(r.q_before, quadratic)
                          for r in records])
    if np.linalg.norm(vectors) < 1e-10:
        raise ValueError("constant-flow records cannot identify flow gains")
    best = None
    for tau in (10., 30., 90., 240.):
        for delay in (0., 15., 30.):
            xs, ys, ws = [], [], []
            for record, delta in zip(records, vectors):
                times, observed = _arrays(record)
                k = -np.expm1(-np.maximum(times - delay, 0.) / tau)
                xs.append(k[:, None] * delta)
                ys.append(np.log(observed / record.baseline_length_px))
                ws.extend([1. / len(observed)] * len(observed))
            x, y, w = np.vstack(xs), np.concatenate(ys), np.asarray(ws)
            coef = np.linalg.solve(x.T @ (w[:, None] * x) + .001 * np.eye(x.shape[1]), x.T @ (w * y))
            loss = float(np.average((x @ coef - y) ** 2, weights=w))
            if best is None or loss < best[0]:
                best = loss, coef, tau, delay
    _, coefficients, tau, delay = best
    points = np.unique(np.asarray([q for r in records for q in (r.q_before, r.q_after)]), axis=0)
    return ResponseModel(
        family, first.measurement_domain, dict(first.conditions), quadratic, tuple(coefficients), tau, delay,
        tuple(map(tuple, points)), tuple(r.record_id for r in records),
        tuple(sorted({r.session_id for r in records})), tuple(sorted({r.chip_id for r in records if r.chip_id})),
        tuple(tuple(np.asarray(r.q_after) - r.q_before) for r in records), parent_version,
    )


def predict_lengths(model: ResponseModel, record: ResponseExperiment, *, scale: float = 1.,
                    geometry: tuple[float, float, float] | None = None) -> np.ndarray:
    if not model.supports_change(record.q_before, record.q_after):
        raise ValueError("response outside model support or unexcited training direction")
    times = np.asarray(record.times_s)
    k = -np.expm1(-np.maximum(times - model.delay_s, 0.) / model.tau_s)
    delta = flow_features(record.q_after, model.quadratic) - flow_features(record.q_before, model.quadratic)
    effect = float(delta @ np.asarray(model.coefficients)) * scale
    if not math.isfinite(effect) or abs(effect) > 20:
        raise ValueError("unbounded extrapolated length response")
    if geometry is None:
        return record.baseline_length_px * np.exp(k * effect)
    # Match exactly the experimental MPC's diameter-space FOPDT dynamics.
    # Geometry is explicitly supplied by this private context, never by history.
    anchor = MeasurementAnchor(*record.q_before, record.baseline_length_px, *geometry,
                               model.measurement_domain, record.source)
    start = anchor.diameter(record.baseline_length_px)
    steady = anchor.diameter(record.baseline_length_px * math.exp(effect))
    return np.asarray([anchor.length_for_target(float(d)) for d in start + (steady - start) * k])


def _loss(model, records, scale, geometry) -> float:
    if not records:
        return 0.
    errors = []
    for record in records:
        prediction = predict_lengths(model, record, scale=scale, geometry=geometry)
        observed = np.asarray([np.nan if v is None else v for v in record.lengths_px])
        valid = np.isfinite(observed)
        errors.append(float(np.mean(np.log(prediction[valid] / observed[valid]) ** 2)))
    return float(np.mean(errors))


def _calibrate(model, records, policy, geometry) -> float:
    if not records:
        return 1.

    def objective(scale):
        try:
            return _loss(model, records, scale, geometry) + policy.calibration_regularization * (scale - 1.) ** 2
        except (ValueError, OverflowError):
            return 1e100

    result = minimize_scalar(objective, bounds=(policy.minimum_scale, policy.maximum_scale), method="bounded")
    if not result.success or not math.isfinite(result.fun) or result.fun >= 1e99:
        raise ValueError("private gain calibration failed")
    return float(result.x)


def match_models(models: list[ResponseModel], context: ChipContext, records: list[ResponseExperiment],
                 policy: MatchPolicy | None = None) -> dict:
    """Rank using adaptation sessions only; evaluate the winner on untouched sessions."""
    policy = policy or MatchPolicy()
    if len({r.record_id for r in records}) != len(records):
        raise ValueError("duplicate private experiment identities")
    if any(r.chip_id != context.chip_id or r.measurement_domain != context.measurement_domain
           or r.conditions != context.conditions for r in records):
        raise ValueError("private chip/domain/conditions mismatch")
    adaptation = [r for r in records if r.eligible and r.role == "adaptation"]
    validation = [r for r in records if r.eligible and r.role == "validation"]
    if {r.session_id for r in adaptation} & {r.session_id for r in validation}:
        raise ValueError("adaptation and validation must use separate complete sessions")
    rankings, rejected = [], []
    private_ids = {r.record_id for r in records}
    private_sessions = {r.session_id for r in records}
    versions = {m.version: m for m in models}

    def lineage(model, visiting=None):
        visiting = set() if visiting is None else visiting
        if model.version in visiting:
            raise ValueError("cyclic_model_lineage")
        ids, sessions, chips = set(model.training_ids), set(model.training_sessions), set(model.training_chips)
        if model.parent_version:
            if model.parent_version not in versions:
                raise ValueError("missing_parent_lineage")
            inherited = lineage(versions[model.parent_version], visiting | {model.version})
            ids.update(inherited[0])
            sessions.update(inherited[1])
            chips.update(inherited[2])
        return ids, sessions, chips

    for model in models:
        reason = None
        try:
            training_ids, training_sessions, training_chips = lineage(model)
        except ValueError as exc:
            rejected.append(dict(version=model.version, family=model.family, reason=str(exc)))
            continue
        if model.measurement_domain != context.measurement_domain or model.conditions != context.conditions:
            reason = "measurement_or_conditions_mismatch"
        elif private_ids.intersection(training_ids) or private_sessions.intersection(training_sessions):
            reason = "private_data_in_shared_training"
        elif not adaptation:
            reason = "no_adaptation_experiments"
        elif not all(model.supports_change(r.q_before, r.q_after) for r in adaptation):
            reason = "incomplete_common_support_or_unexcited_direction"
        if reason:
            rejected.append(dict(version=model.version, family=model.family, reason=reason))
            continue
        try:
            # Leave a complete session out of local calibration. Long recordings
            # and adjacent bins cannot vote as independent experiments.
            folds = []
            for session in sorted({r.session_id for r in adaptation}):
                train = [r for r in adaptation if r.session_id != session]
                test = [r for r in adaptation if r.session_id == session]
                scale = _calibrate(model, train, policy, context.geometry)
                folds.append(dict(session_id=session, log_mse=_loss(model, test, scale, context.geometry),
                                  calibration_ids=[r.record_id for r in train], scale=scale))
            score = math.sqrt(float(np.mean([f["log_mse"] for f in folds])))
            scale = _calibrate(model, adaptation, policy, context.geometry)
            rankings.append(dict(version=model.version, family=model.family, log_rmse=score, scale=scale,
                                 folds=folds, training_contains_target_chip=context.chip_id in training_chips))
        except (ValueError, OverflowError) as exc:
            rejected.append(dict(version=model.version, family=model.family, reason=str(exc)))
    rankings.sort(key=lambda r: (r["log_rmse"], r["version"]))
    enough = len({r.session_id for r in adaptation}) >= 2
    status = "unmatched"
    if not enough:
        status = "insufficient_data"
    elif rankings and rankings[0]["log_rmse"] <= policy.maximum_log_rmse:
        gap = (rankings[1]["log_rmse"] - rankings[0]["log_rmse"]) if len(rankings) > 1 else math.inf
        threshold = policy.minimum_score_gap * max(rankings[0]["log_rmse"], .001)
        status = "matched" if gap > threshold else "ambiguous"
    selected = rankings[0] if status == "matched" else None
    validation_result = dict(passed=False, reason="no_independent_validation", records=0)
    if selected is not None and validation:
        model = next(m for m in models if m.version == selected["version"])
        try:
            loss = _loss(model, validation, selected["scale"], context.geometry)
            baseline = float(np.mean([np.mean(np.log(_arrays(r)[1] / r.baseline_length_px) ** 2)
                                      for r in validation]))
            passed = (math.sqrt(loss) <= policy.maximum_log_rmse
                      and loss < policy.validation_baseline_ratio ** 2 * baseline)
            validation_result = dict(passed=bool(passed), reason="heldout_check" if passed else "heldout_failure",
                                     records=len(validation), log_rmse=math.sqrt(loss),
                                     persistence_log_rmse=math.sqrt(baseline))
        except (ValueError, OverflowError) as exc:
            validation_result = dict(passed=False, records=len(validation), reason=str(exc))
    report = dict(
        schema="chip-model-match-v1", context=asdict(context), policy=asdict(policy), status=status,
        ranking=rankings, rejected=rejected, selected=selected, validation=validation_result,
        adaptation_ids=[r.record_id for r in adaptation], validation_ids=[r.record_id for r in validation],
        record_hashes={r.record_id: digest(asdict(r)) for r in records},
        excluded=[dict(record_id=r.record_id, reason=r.admission_evidence) for r in records if not r.eligible],
        prediction_space="conditional_diameter_fopdt" if context.geometry else "historical_log_length_fopdt",
        confidence_calibrated=False, physical_transfer_validated=False, control_authorized=False,
    )
    return report


def adapted_model(model: ResponseModel, scale: float) -> ResponseModel:
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("positive finite local gain scale required")
    return replace(model, coefficients=tuple(np.asarray(model.coefficients) * scale), parent_version=model.version)


def suggest_probes(models: list[ResponseModel], report: dict, before: tuple[float, float],
                   nodes: list[tuple[float, float]], *, elapsed_s: float = 60.) -> list[dict]:
    """Rank caller-supplied nodes inside common support; never sends a command."""
    if len(nodes) > 256 or not math.isfinite(elapsed_s) or elapsed_s <= 0:
        raise ValueError("at most 256 finite-horizon probe nodes required")
    ranked = {r["version"]: r for r in report["ranking"][:3]}
    experts = [(m, ranked[m.version]["scale"]) for m in models if m.version in ranked]
    if not experts and report["status"] == "insufficient_data":
        context = report["context"]
        eligible = {r["version"] for r in report["rejected"] if r["reason"] == "no_adaptation_experiments"}
        experts = [(m, 1.) for m in models if m.measurement_domain == context["measurement_domain"]
                   and m.conditions == context["conditions"] and m.version in eligible][:3]
    result = []
    for node in nodes:
        if not experts or not all(m.supports_change(before, node) for m, _ in experts):
            continue
        effects = []
        for model, scale in experts:
            delta = flow_features(node, model.quadratic) - flow_features(before, model.quadratic)
            k = -math.expm1(-max(elapsed_s - model.delay_s, 0.) / model.tau_s)
            effects.append(float(k * delta @ np.asarray(model.coefficients) * scale))
        result.append(dict(q1=float(node[0]), q2=float(node[1]), elapsed_s=elapsed_s,
                           expert_log_length_changes=effects, disagreement=float(np.ptp(effects)),
                           prediction_space="historical_log_length_probe_heuristic",
                           direction_disagreement=min(effects) < 0 < max(effects),
                           experiment_constraints_checked=False, execute=False))
    return sorted(result, key=lambda r: r["disagreement"], reverse=True)
