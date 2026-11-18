"""Chip-balanced shared dynamic priors specialized by independent private data.

Uses the existing stable block models and Gaussian parameter update. Models
retain several dynamic hypotheses; adaptation selects one rather than averaging
opposite response directions. Predictions and MPC proposals never perform I/O.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from dataclasses import replace
import math
from pathlib import Path
import hashlib

import numpy as np

from .controlled_dynamics import DynamicsSpec, _basis
from .models import digest, valid_flows
from .neural_prior import GaussianBelief
from .recorded_experts import FlowCoverage
from .trajectory_learning import RecordedSequence

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(5)


def verify_sequence_sources(sequences: list[RecordedSequence]) -> dict[str, str]:
    sources = {}
    for s in sequences:
        for name, expected in s.source_sha256.items():
            if name in sources and sources[name] != expected:
                raise ValueError("conflicting source versions")
            sources[name] = expected
    for name, expected in sources.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"recorded source changed: {name}")
    return sources


def verify_model_version(model: dict, schema: str) -> None:
    payload = {k: v for k, v in model.items() if k != "version"}
    if (model.get("schema") != schema or model.get("version") != digest(payload)
            or model.get("control_authorized") is not False):
        raise ValueError("model schema/version changed")


def trajectory_features(sequence: RecordedSequence, end_s: float, spec: DynamicsSpec,
                        *, known_through_s: float) -> np.ndarray:
    """Average the next ten-second output window using only declared inputs.

    Baseline is a measured reference window. Earlier input effects are carried
    forward, including returns to the initial flow, rather than reset per step.
    """
    if (not math.isfinite(end_s) or end_s < 10 or not math.isfinite(known_through_s)
            or sequence.baseline_end_s > known_through_s):
        raise ValueError("completed window and known baseline/input cutoff required")
    def raw(at_s):
        stamps = at_s - 5 + 5 * _NODES
        values = np.zeros((5, 5 if spec.quadratic and spec.placement == "hammerstein" else 2))
        previous = np.zeros(2)
        for event in sequence.inputs:
            if event["at_s"] > known_through_s:
                break
            current = np.log(np.asarray(event["flow"]) / sequence.initial_flow)
            age = np.maximum(stamps - event["at_s"] - spec.delay_s, 0.) / spec.tau_s
            response = -np.expm1(-age) if spec.order == 1 else 1 - (1 + age) * np.exp(-age)
            delta = (_basis(current, spec.quadratic) - _basis(previous, spec.quadratic)
                     if spec.placement == "hammerstein" else current - previous)
            values += response[:, None] * delta
            previous = current
        if spec.placement == "wiener":
            values = _basis(values, spec.quadratic)
        return values.T @ _WEIGHTS / 2
    return raw(end_s) - raw(sequence.baseline_end_s)


def _arrays(sequence, spec, through=math.inf):
    positions = [i for i, t in enumerate(sequence.end_times_s)
                 if t > sequence.baseline_end_s and t <= through and sequence.lengths_px[i] is not None]
    return (np.asarray([trajectory_features(sequence, sequence.end_times_s[i], spec,
                                            known_through_s=sequence.end_times_s[i]) for i in positions]),
            np.asarray([math.log(sequence.lengths_px[i] / sequence.baseline_px) for i in positions]))


def _cohort(sequences):
    if (not sequences or len({s.sequence_id for s in sequences}) != len(sequences)
            or len({s.source_session for s in sequences}) != len(sequences)
            or len({(s.measurement_domain, s.quality_scope) for s in sequences}) != 1):
        raise ValueError("unique source captures in one admitted measurement/quality cohort required")
    # Distinct sample records cannot be used to conceal a duplicated capture.
    owners = {}
    for s in sequences:
        for source, sha in s.source_sha256.items():
            if source in owners and owners[source] != sha:
                raise ValueError("conflicting source versions")
            owners[source] = sha


def _fit(sequences, spec, noise=.03):
    size = 5 if spec.quadratic else 2
    counts = Counter(s.chip_group for s in sequences)
    precision, natural = np.eye(size), np.zeros(size)
    chip_stats = {chip: [np.eye(size), np.zeros(size)] for chip in counts}
    for s in sequences:
        x, y = _arrays(s, spec)
        if len(y) < 4:
            raise ValueError("four completed valid windows per capture required")
        weight = 1 / (len(y) * counts[s.chip_group] * noise**2)
        p, n = x.T @ x * weight, x.T @ y * weight
        precision += p
        natural += n
        chip_stats[s.chip_group][0] += p
        chip_stats[s.chip_group][1] += n
    covariance = np.linalg.inv(precision)
    means = np.array([np.linalg.solve(p, n) for p, n in chip_stats.values()])
    between = np.cov(means, rowvar=False) if len(means) > 1 else np.zeros((size, size))
    return dict(spec=asdict(spec), mean=(covariance @ natural).tolist(),
                covariance=(covariance + between + np.eye(size) * .05**2).tolist(), noise_variance=noise**2)


def train_shared_framework(sequences: list[RecordedSequence], specs: list[DynamicsSpec] | None = None) -> dict:
    """Select dynamics by whole-chip leave-out, then fit shared parameter priors."""
    _cohort(sequences)
    chips = sorted({s.chip_group for s in sequences})
    if len(chips) < 3:
        raise ValueError("at least three shared chips required for whole-chip selection")
    specs = specs or [DynamicsSpec(tau_s=tau, delay_s=delay, quadratic=quad)
                      for quad in (False, True) for tau in (10., 30., 90.) for delay in (0., 10.)]
    if not 1 <= len(specs) <= 36 or len({digest(asdict(s)) for s in specs}) != len(specs):
        raise ValueError("one to 36 distinct dynamics hypotheses required")
    models = []
    for spec in specs:
        errors = []
        for chip in chips:
            fit = _fit([s for s in sequences if s.chip_group != chip], spec)
            loss = []
            for s in sequences:
                if s.chip_group == chip:
                    x, y = _arrays(s, spec)
                    loss.append(float(np.mean((x @ fit["mean"] - y)**2)))
            errors.append(float(np.mean(loss)))
        models.append(dict(**_fit(sequences, spec), whole_chip_log_rmse=math.sqrt(float(np.mean(errors)))))
    models.sort(key=lambda m: m["whole_chip_log_rmse"])
    payload = dict(schema="shared-chip-dynamic-framework-v1", models=models,
                   artifact_role="model_generator", requires_private_data=True, direct_mpc_supported=False,
                   training_chips=chips, training_sessions=[s.source_session for s in sequences],
                   training_ids=[s.sequence_id for s in sequences],
                   source_versions={s.sequence_id: s.version for s in sequences},
                   measurement_domain=sequences[0].measurement_domain, quality_scope=sequences[0].quality_scope,
                   support_flows=np.unique([q for s in sequences for q in
                                            [s.initial_flow, *[e["flow"] for e in s.inputs]]], axis=0).tolist(),
                   selection="whole_chip_leave_out", equal_chip_and_capture_weight=True,
                   physical_size_validated=False, control_authorized=False)
    return dict(**payload, version=digest(payload))


def specialize_chip(shared: dict, calibration: list[RecordedSequence], *, through_s: float = 300.) -> dict:
    """Prequential scoring and posterior fitting; no future/query labels used."""
    _cohort(calibration)
    verify_model_version(shared, "shared-chip-dynamic-framework-v1")
    if (not math.isfinite(through_s) or through_s < 30 or through_s > 3600
            or len({s.chip_group for s in calibration}) != 1
            or calibration[0].chip_group in shared["training_chips"]
            or any(s.source_session in shared["training_sessions"] or s.sequence_id in shared["training_ids"]
                   or (s.measurement_domain, s.quality_scope) != (shared["measurement_domain"], shared["quality_scope"])
                   for s in calibration)):
        raise ValueError("disjoint new chip calibration in the shared measurement domain required")
    candidates = []
    for prior in shared["models"]:
        belief = GaussianBelief(prior["mean"], prior["covariance"], prior["noise_variance"])
        errors = []
        for s in calibration:
            x, y = _arrays(s, DynamicsSpec(**prior["spec"]), through_s)
            if len(y) < 3:
                raise ValueError("three observed private windows per capture required")
            # Freeze the whole capture's score before updating its posterior.
            mean, variance = belief.predict(x)
            variance += belief.noise_variance * len(y)
            errors.append(float(np.mean((mean-y)**2 / variance + np.log(variance))))
            for xx, yy in zip(x, y):
                belief.observe(xx, float(yy), weight=1/len(y))
        candidates.append(dict(spec=prior["spec"], **belief.evidence,
                               adaptation_score=float(np.mean(errors)), shared_log_rmse=prior["whole_chip_log_rmse"]))
    candidates.sort(key=lambda m: (m["adaptation_score"], m["shared_log_rmse"]))
    directions = [np.log(np.asarray(e["flow"])/s.initial_flow).tolist()
                  for s in calibration for e in s.inputs if e["at_s"] <= through_s]
    payload = dict(schema="specialized-chip-dynamic-model-v1", parent_version=shared["version"],
                   artifact_role="chip_specific_model",
                   chip_id=calibration[0].chip_group, measurement_domain=shared["measurement_domain"],
                   quality_scope=shared["quality_scope"], candidates=candidates, selected_index=0,
                   adaptation_ids=[s.sequence_id for s in calibration],
                   adaptation_sessions=[s.source_session for s in calibration],
                   source_versions={s.sequence_id: s.version for s in calibration}, observed_through_s=through_s,
                   shared_training_chips=shared["training_chips"], shared_training_sessions=shared["training_sessions"],
                   shared_support_flows=shared["support_flows"],
                   private_support_flows=np.unique([q for s in calibration for q in [s.initial_flow,
                       *[e["flow"] for e in s.inputs if e["at_s"] <= through_s]]], axis=0).tolist(),
                   excited_directions=directions, dynamics_selection="private_observed_capture_preupdate_score",
                   validation=None, physical_size_validated=False, control_authorized=False)
    return dict(**payload, version=digest(payload))


def _check_query(model, query):
    verify_model_version(model, "specialized-chip-dynamic-model-v1")
    if not model.get("adaptation_ids") or not model.get("adaptation_sessions"):
        raise ValueError("private data differentiation required before chip prediction/control")
    if (query.chip_group != model["chip_id"] or query.source_session in model["adaptation_sessions"]
            or query.source_session in model["shared_training_sessions"]
            or query.sequence_id in model["adaptation_ids"]
            or (query.measurement_domain, query.quality_scope) != (model["measurement_domain"], model["quality_scope"])):
        raise ValueError("independent capture of the specialized chip required")


def predict_chip(model: dict, query: RecordedSequence, end_s: float, *, known_through_s: float) -> dict:
    _check_query(model, query)
    chosen = model["candidates"][model["selected_index"]]
    x = trajectory_features(query, end_s, DynamicsSpec(**chosen["spec"]), known_through_s=known_through_s)
    mean = float(x @ chosen["mean"])
    variance = float(x @ np.asarray(chosen["covariance"]) @ x + chosen["noise_variance"])
    points = [query.initial_flow, *[e["flow"] for e in query.inputs if e["at_s"] <= min(known_through_s, end_s)]]
    support = all(FlowCoverage(model["private_support_flows"]).supports(q) and
                  FlowCoverage(model["shared_support_flows"]).supports(q) for q in points)
    directions = np.asarray(model["excited_directions"])
    for q in points:
        delta = np.log(np.asarray(q)/query.initial_flow)
        residual = delta - delta @ np.linalg.pinv(directions) @ directions if directions.size else delta
        support = support and np.linalg.norm(residual) < 1e-7
    return dict(prediction_log_ratio=mean, predicted_length_px=query.baseline_px * math.exp(np.clip(mean, -20, 20)),
                predictive_std_log=math.sqrt(max(variance, 0.)), model_supported=bool(support),
                prediction_bounded=abs(mean) <= 20, known_through_s=known_through_s,
                query_outputs_used=0, control_authorized=False)


def validate_chip(model: dict, captures: list[RecordedSequence]) -> dict:
    _cohort(captures)
    rows = []
    for s in captures:
        _check_query(model, s)
        for end, value in zip(s.end_times_s, s.lengths_px):
            if end <= s.baseline_end_s or value is None:
                continue
            p = predict_chip(model, s, end, known_through_s=end)
            truth = math.log(value/s.baseline_px)
            rows.append(dict(session=s.source_session, end_s=end, error=p["prediction_log_ratio"]-truth,
                             baseline_error=-truth, supported=p["model_supported"] and p["prediction_bounded"]))
    if not rows:
        raise ValueError("independent validation has no valid completed windows")
    mse = lambda key: float(np.mean([np.mean([r[key]**2 for r in rows if r["session"] == s.source_session])
                                    for s in captures if any(r["session"] == s.source_session for r in rows)]))
    rmse, baseline = math.sqrt(mse("error")), math.sqrt(mse("baseline_error"))
    return dict(model_version=model["version"], validation_sessions=[s.source_session for s in captures], rows=rows,
                log_rmse=rmse, baseline_log_rmse=baseline,
                passed=all(r["supported"] for r in rows) and rmse < .03 and rmse < .95*baseline,
                selected_model_changed=False, validation_kind="independent_capture_recorded_input_prediction",
                physical_size_validated=False, control_authorized=False)


def propose_mpc(model: dict, validation: dict, history: RecordedSequence, *, now_s: float,
                measured_length_px: float, target_length_px: float, candidates,
                max_step_ul_min: float = 5., horizon_steps: int = 6) -> dict:
    """Constant-action receding-horizon proposal in measured axial-length units.

    Caller supplies an already completed valid measurement; plant transactions
    remain the existing orchestrator's responsibility. Query labels are unused.
    """
    _check_query(model, history)
    if (validation.get("model_version") != model["version"] or validation.get("passed") is not True
            or not all(math.isfinite(v) and v > 0 for v in
                       (now_s, measured_length_px, target_length_px, max_step_ul_min))
            or type(horizon_steps) is not int or not 1 <= horizon_steps <= 30):
        raise ValueError("validated model and finite positive MPC context required")
    if history.source_session in validation["validation_sessions"]:
        raise ValueError("MPC session must be independent of frozen validation")
    committed = tuple(e for e in history.inputs if e["at_s"] <= now_s)
    current = committed[-1]["flow"] if committed else history.initial_flow
    current_query = replace(history, inputs=committed)
    current_prediction = predict_chip(model, current_query, now_s, known_through_s=now_s)
    if not current_prediction["model_supported"] or not current_prediction["prediction_bounded"]:
        raise ValueError("current input history outside identified model support")
    correction = math.log(measured_length_px/current_prediction["predicted_length_px"])
    rows = []
    if not isinstance(candidates, (tuple, list)) or not 1 <= len(candidates) <= 256:
        raise ValueError("bounded explicit action pool required")
    for action in candidates:
        if (not isinstance(action, (tuple, list)) or len(action) != 2
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in action)
                or not valid_flows(action) or max(action) > 5000
                or max(abs(np.asarray(action)-current)) > max_step_ul_min):
            continue
        query = replace(current_query, inputs=committed + (dict(at_s=now_s, flow=list(action), kind="proposed_only"),))
        predictions = [predict_chip(model, query, now_s + 10*i, known_through_s=now_s)
                       for i in range(1, horizon_steps + 1)]
        if not all(p["model_supported"] and p["prediction_bounded"] for p in predictions):
            continue
        errors = [math.log(p["predicted_length_px"]/target_length_px)+correction for p in predictions]
        cost = float(np.mean(np.square(errors)) + .1*np.mean([p["predictive_std_log"]**2 for p in predictions])
                     + .0001*np.sum((np.asarray(action)-current)**2))
        rows.append(dict(flow=list(action), objective=cost,
                         predicted_lengths_px=[p["predicted_length_px"]*math.exp(correction) for p in predictions]))
    selected = min(rows, key=lambda r: r["objective"]) if rows else None
    return dict(schema="specialized-chip-mpc-proposal-v1", model_version=model["version"],
                selected=selected, candidates=rows, measurement_correction_log=correction,
                reason="supported_private_model" if selected else "no_supported_action", horizon_period_s=10.,
                execute=False, control_authorized=False)
