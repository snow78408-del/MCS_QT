"""Convert audited observations into versioned research datasets and group holdouts."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np

from ...vision.rectified_roi import wall_line_quad
from .daily_identity import validate_daily_grouping
from .models import ResponseExperiment, digest
from .session_corpus import read_json, sha256
from .session_corpus import read_ndjson
from .corpus_review import ReviewPolicy, aggregate_windows
from .trajectory_learning import (KernelPrior, NeuralTrajectoryPrior, RecordedSequence, fit_kernel_prior,
                                   fit_neural_trajectory_prior, history_features, replay_sequence)


def historical_sequences(records: list[ResponseExperiment], grouping: dict) -> list[RecordedSequence]:
    validate_daily_grouping(records, grouping)
    groups = {a["record_id"]: a["group_id"] for a in grouping["assignments"]}
    sequences = []
    for record in records:
        if record.record_id not in groups or not record.eligible or record.role != "adaptation":
            continue
        # Stored representative times 5,15,... denote 10-second bin centres.
        # Values become available at 10,20,..., not at the centre timestamp.
        ends = tuple(t + 5. for t in record.times_s)
        domain = record.measurement_domain + "/" + digest(record.conditions)[:12]
        sequences.append(RecordedSequence(record.record_id, groups[record.record_id], record.session_id,
            domain, "registered_candidate", ends, record.lengths_px, record.q_before,
            (dict(at_s=0., flow=list(record.q_after), kind="isolated_recorded_step"),),
            record.baseline_length_px, 0., {record.source: record.source_sha256}))
    return sequences


def reviewed_sequences(intake: Path) -> tuple[list[RecordedSequence], list[dict]]:
    inventory = read_json(intake / "inventory.json")
    if not (intake / "completion.json").is_file():
        raise ValueError("complete source inventory/review required before building training corpus")
    audits = {r["session_key"]: r for r in inventory["sessions"]}
    sequences, rejected = [], []
    for item in inventory["reviews"]:
        audit = audits[item["session_key"]]
        if not item["completed"]:
            rejected.append(dict(session=audit["session"], reason=item["reason"]))
            continue
        review = read_json(Path(item["output"]) / "review.json")
        frame_source = Path(review.get("frames_source", str(Path(item["output"]) / "frames.ndjson")))
        if review["frames_sha256"] != sha256(frame_source):
            raise ValueError("candidate measurement rows changed after review")
        if audit["explicitly_excluded_from_model_training"] or review["excluded_from_normal_training"]:
            rejected.append(dict(session=audit["session"], reason="operator_training_exclusion"))
            continue
        windows = review["windows"]
        baseline = [w for w in windows if w["qualified_candidate_signal"] and w["end_s"] <= 60.][:3]
        if len(baseline) != 3 or baseline[-1]["end_s"] - baseline[0]["end_s"] != 20.:
            rejected.append(dict(session=audit["session"], reason="no_three_contiguous_early_reference_windows"))
            continue
        if sum(w["qualified_candidate_signal"] and w["end_s"] > baseline[-1]["end_s"] for w in windows) < 4:
            rejected.append(dict(session=audit["session"], reason="insufficient_following_consensus_windows"))
            continue
        origin = review["inputs"]["initial_observation_start"]
        history = tuple(dict(at_s=h["at_s"] - origin, flow=h["flow"], kind=h["kind"])
                        for h in review["inputs"]["history"])
        if not history or history[0]["at_s"] > 0:
            rejected.append(dict(session=audit["session"], reason="reference_input_unknown"))
            continue
        source = dict(audit["source_sha256"])
        for name, fingerprint in review.get("source_sha256", {}).items():
            if name in source and source[name] != fingerprint:
                raise ValueError("review and intake source versions disagree")
            source[name] = fingerprint
        source[str(Path(item["output"]) / "review.json")] = sha256(Path(item["output"]) / "review.json")
        campaign = audit["operator_campaign"]
        if campaign["pump_status"] != "verified_post_replacement":
            raise ValueError("operator pump-era evidence missing")
        sequence = RecordedSequence(digest(dict(session=audit["session"], source=source)),
            campaign["chip_group"], audit["session"], review["measurement_domain"],
            "reviewed_optical_candidate" if "optical_method" in review else "optical_consensus_candidate",
            tuple(w["end_s"] for w in windows),
            tuple(w["mean_length_px"] if w["qualified_candidate_signal"] else None for w in windows),
            tuple(history[0]["flow"]), history, float(np.mean([w["mean_length_px"] for w in baseline])),
            baseline[-1]["end_s"], source)
        reference_features = np.mean([history_features(sequence, w["end_s"]) for w in baseline], axis=0)
        sequences.append(replace(sequence, baseline_features=tuple(float(x) for x in reference_features)))
    return sequences, rejected


def derive_measurement_views(intake: Path, output: Path) -> Path:
    """Keep each frozen optical hypothesis separate, with the same quality gates.

    The capsule observer is a particular bright-outline hypothesis, not an
    independent universal validator of the context classifier. Comparing all
    views avoids turning its out-of-domain rejection into a missing-data claim.
    """
    inventory = read_json(intake / "inventory.json")
    output.mkdir(parents=True, exist_ok=False)
    records = []
    for item in inventory["reviews"]:
        if not item["completed"]:
            continue
        original_path = Path(item["output"]) / "review.json"
        review = read_json(original_path)
        frame_path = Path(item["output"]) / "frames.ndjson"
        if sha256(frame_path) != review["frames_sha256"]:
            raise ValueError("recorded optical candidate source changed")
        original_rows = read_ndjson(frame_path)
        for method in ("consensus", "verified", "capsule"):
            rows = []
            for original in original_rows:
                if method == "consensus":
                    pairs = [r["interval"] for r in original.get("consensus", [])]
                else:
                    pairs = original.get(method, [])
                value = float(np.mean([b - a for a, b in pairs])) if pairs and original["geometry_valid"] else None
                rows.append(dict(capture_monotonic=original["capture_monotonic"],
                                 geometry_valid=original["geometry_valid"], mean_length_px=value))
            windows = review["windows"]
            if windows:
                new_windows = aggregate_windows(rows, windows[0]["start_monotonic"], windows[-1]["end_monotonic"],
                                                review["inputs"], ReviewPolicy(**review["policy"]))
            else:
                new_windows = []
            derived = dict(review, windows=new_windows, optical_method=method,
                measurement_domain=f"frozen_{method}_axial_px", training_scope="conditional_optical_signal_only",
                parent_review_sha256=sha256(original_path),
                candidate_signal_windows=sum(w["qualified_candidate_signal"] for w in new_windows))
            directory = output / (item["session_key"] + "_" + method + "_" + item.get("variant", "archived"))
            directory.mkdir()
            # Reuse immutable frame evidence by explicit path; no raw copy or
            # source mutation is needed to define a different measured estimand.
            derived["frames_source"] = str(frame_path)
            (directory / "review.json").write_text(json.dumps(derived, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            records.append(dict(item, output=str(directory), optical_method=method))
    derived_inventory = dict(inventory, reviews=records, parent_inventory_sha256=sha256(intake / "inventory.json"))
    (output / "inventory.json").write_text(json.dumps(derived_inventory, indent=2) + "\n", encoding="utf-8")
    (output / "completion.json").write_text(json.dumps(dict(parent_complete=True, optical_views=len(records))) + "\n", encoding="utf-8")
    return output


def reviewed_static_points(intake: Path, optical_assets: dict) -> list[dict]:
    inventory = read_json(intake / "inventory.json")
    audits = {a["session_key"]: a for a in inventory["sessions"]}
    stage_geometries = read_json(Path(optical_assets["corrected_stages"]))["stages"]
    points = []
    for item in inventory["reviews"]:
        audit = audits[item["session_key"]]
        campaign = audit.get("operator_campaign", {})
        if not item["completed"] or not campaign.get("directory", "").startswith("flow_scan_"):
            continue
        path = Path(item["output"]) / "review.json"
        review = read_json(path)
        for segment in audit["segments"]:
            if segment.get("rate_kind") or segment.get("label") == "mpc_transaction":
                continue
            begin = segment.get("observation_started_monotonic")
            if begin is None:
                continue
            geometry = next((s["geometry"] for s in stage_geometries if Path(s["source_run"]).resolve() == Path(audit["session"]).resolve()
                             and s["label"] == segment.get("label")), None)
            if review.get("recovered_walls"):
                geometry = dict(walls=review["recovered_walls"])
            registered = Path(audit["session"]) / "registered_geometry.json"
            if geometry is None and registered.is_file():
                geometry = read_json(registered)
            quad = wall_line_quad(720, 540, geometry["walls"]) if geometry and "walls" in geometry else None
            channel = quad[2] - 1 if quad else None
            for name, left, right in (("middle", 60., 180.), ("tail", 180., 300.)):
                windows = [w for w in review["windows"] if begin + left <= w["start_monotonic"] + 1e-5
                           and w["end_monotonic"] <= begin + right + 1e-5 and w["qualified_candidate_signal"]]
                value = float(np.median([w["mean_length_px"] for w in windows])) if windows else None
                qualified = (len(windows) >= 10 and channel is not None
                             and not audit["explicitly_excluded_from_model_training"])
                points.append(dict(stage_id=digest([audit["session_key"], segment.get("index"), segment.get("label"), review["measurement_domain"]]),
                    group_id=campaign["chip_group"], source_session=audit["session"],
                    flow=[segment.get("q1_ul_min"), segment.get("q2_ul_min")], window=name,
                    start_s=left, end_s=right, valid_bins=len(windows), candidate_length_px=value,
                    candidate_length_width_ratio=value / channel if value is not None and channel else None,
                    qualified_candidate_signal=qualified, exclusion=None if qualified else "insufficient_reviewed_window_support",
                    measurement_domain=review["measurement_domain"] + "/width-normalized",
                    source=str(path), source_sha256=sha256(path), physical_size_validated=False,
                    static_equilibrium_established=False, control_authorized=False))
    return points


def historical_static_points(dataset: Path) -> list[dict]:
    points = []
    source_hash = sha256(dataset)
    for stage in read_json(dataset)["stages"]:
        geometry = wall_line_quad(720, 540, stage["walls"])
        channel = geometry[2] - 1 if geometry else None
        for name, left, right in (("middle", 6, 18), ("tail", 18, 30)):
            values = [b["value"] for b in stage["bins"]["main"][left:right] if b["value"] is not None]
            qualified = stage.get("exclusion") is None and len(values) >= 10 and channel is not None
            points.append(dict(stage_id=stage["uid"], group_id=f"operator-day:{stage['date']}",
                source_session=f"{stage['date']}/{stage['block']}", flow=[stage["q1"], stage["q2"]],
                window=name, start_s=left * 10, end_s=right * 10, valid_bins=len(values),
                candidate_length_px=float(np.median(values)) if values else None,
                candidate_length_width_ratio=float(np.median(values) / channel) if values and channel else None,
                qualified_candidate_signal=qualified, exclusion=stage.get("exclusion"),
                measurement_domain="historical_registered_ratio/" + str(stage["measurement_intensity_scale"]),
                source=str(dataset), source_sha256=source_hash, physical_size_validated=False,
                static_equilibrium_established=False, control_authorized=False))
    return points


def evaluate_static_points(points: list[dict]) -> dict:
    from scipy.spatial import Delaunay
    rows, rejected = [], []
    for domain in sorted({p["measurement_domain"] for p in points}):
        members = [p for p in points if p["measurement_domain"] == domain and p["qualified_candidate_signal"]]
        split_key = "group_id" if len({p["group_id"] for p in members}) > 1 else "source_session"
        for chip in sorted({p[split_key] for p in members}):
            for window in ("middle", "tail"):
                train = [p for p in members if p[split_key] != chip and p["window"] == window]
                test = [p for p in members if p[split_key] == chip and p["window"] == window]
                if len(train) < 3:
                    rejected.extend(dict(stage_id=p["stage_id"], reason="insufficient_other_chip_points") for p in test)
                    continue
                q = np.asarray([p["flow"] for p in train])
                y = np.log([p["candidate_length_width_ratio"] for p in train])
                x = np.c_[np.ones(len(q)), np.log(q / [60., 22.])]
                coefficients = np.linalg.solve(x.T @ x + np.diag([1e-8, .01, .01]), x.T @ y)
                rank = int(np.linalg.matrix_rank(q - q[0], tol=1e-8))
                hull = Delaunay(q) if rank == 2 and len(np.unique(q, axis=0)) >= 3 else None
                for point in test:
                    current = np.asarray(point["flow"])
                    supported = bool(hull.find_simplex(current) >= 0) if hull is not None else False
                    if rank == 1:
                        direction = np.linalg.svd(q - q.mean(axis=0), full_matrices=False)[2][0]
                        coordinates = (q - q[0]) @ direction
                        coordinate = float((current - q[0]) @ direction)
                        residual = current - q[0] - coordinate * direction
                        supported = bool(np.linalg.norm(residual) < 1e-7 and coordinates.min() - 1e-7 <= coordinate <= coordinates.max() + 1e-7)
                    prediction = float(np.r_[1., np.log(current / [60., 22.])] @ coefficients)
                    target = math.log(point["candidate_length_width_ratio"])
                    rows.append(dict(stage_id=point["stage_id"], group_id=point["group_id"], heldout_key=chip, window=window,
                        measurement_domain=domain, prediction_log_ratio=prediction, observed_log_ratio=target,
                        error=prediction - target, constant_error=float(np.mean(y) - target),
                        split_mode="whole_chip" if split_key == "group_id" else "within_chip_whole_capture",
                        input_supported=supported, input_rank=rank, training_groups=sorted({p["group_id"] for p in train}),
                        source_session=point["source_session"], training_sessions=sorted({p["source_session"] for p in train})))
    return dict(rows=rows, rejected=rejected, physical_size_validated=False, control_authorized=False)


def fit_static_models(points: list[dict]) -> list[dict]:
    models = []
    for domain in sorted({p["measurement_domain"] for p in points}):
        for window in ("middle", "tail"):
            members = [p for p in points if p["measurement_domain"] == domain and p["window"] == window
                       and p["qualified_candidate_signal"]]
            if len(members) < 3:
                continue
            flow = np.asarray([p["flow"] for p in members])
            design = np.c_[np.ones(len(flow)), np.log(flow / [60., 22.])]
            target = np.log([p["candidate_length_width_ratio"] for p in members])
            coefficients = np.linalg.solve(design.T @ design + np.diag([1e-8, .01, .01]), design.T @ target)
            models.append(dict(schema="recorded-static-candidate-v1", coefficients=coefficients.tolist(),
                measurement_domain=domain, window=window, training_stages=sorted({p["stage_id"] for p in members}),
                training_sessions=sorted({p["source_session"] for p in members}), training_groups=sorted({p["group_id"] for p in members}),
                support_flows=np.unique(flow, axis=0).tolist(), input_rank=int(np.linalg.matrix_rank(flow - flow[0], tol=1e-8)),
                output="log_candidate_length_width_ratio", physical_size_validated=False, control_authorized=False))
    return models


def evaluate_recorded_sequences(sequences: list[RecordedSequence], *, neural_iterations: int = 120,
                                progress=None) -> dict:
    if len({s.sequence_id for s in sequences}) != len(sequences):
        raise ValueError("duplicate sequence source identity")
    cohorts = defaultdict(list)
    for sequence in sequences:
        cohorts[(sequence.measurement_domain, sequence.quality_scope)].append(sequence)
    predictions, models, rejected = [], [], []
    for (domain, quality), members in cohorts.items():
        for chip in sorted({s.chip_group for s in members}):
            train = [s for s in members if s.chip_group != chip]
            test = [s for s in members if s.chip_group == chip]
            if not train:
                rejected.append(dict(chip_group=chip, domain=domain, reason="no_other_chip_training_sequences"))
                continue
            flow, restart = fit_kernel_prior(train, restart=False), fit_kernel_prior(train, restart=True)
            models.extend([flow, restart])
            methods = [("persistence", KernelPrior(flow), "persistence"),
                       ("flow_shared", KernelPrior(flow), "shared"),
                       ("restart_shared", KernelPrior(restart), "shared"),
                       ("restart_residual_ema", KernelPrior(restart), "residual_ema"),
                       ("restart_bayesian_private", KernelPrior(restart), "bayesian_private")]
            try:
                neural = fit_neural_trajectory_prior(train, iterations=neural_iterations)
                models.append(neural)
                methods.append(("neural_bayesian_private", NeuralTrajectoryPrior(neural), "bayesian_private"))
            except ValueError as error:
                rejected.append(dict(chip_group=chip, domain=domain, reason=str(error), method="neural_bayesian_private"))
            for sequence in test:
                for label, model, mode in methods:
                    result = replay_sequence(sequence, model, method=mode)
                    for row in result:
                        row.update(model=label, measurement_domain=domain, quality_scope=quality,
                                   training_groups=model.payload["training_chips"])
                    predictions.extend(result)
            if progress:
                progress(dict(stage="whole_chip_holdout", chip_group=chip, domain=domain,
                              training_sequences=len(train), testing_sequences=len(test)))
    summary = {}
    for domain, quality in sorted({(s.measurement_domain, s.quality_scope) for s in sequences}):
        for model in sorted({p["model"] for p in predictions if p["quality_scope"] == quality and p["measurement_domain"] == domain}):
            for horizon in (10., 30., 60.):
                selected = [p for p in predictions if p["quality_scope"] == quality and p["model"] == model
                            and p["measurement_domain"] == domain and p["horizon_s"] == horizon and p["error"] is not None]
                # Common-support comparison is separate; retain all failures.
                by_chip = defaultdict(list)
                by_sequence = defaultdict(list)
                for p in selected:
                    by_sequence[(p["chip_group"], p["sequence_id"])].append(p["error"] ** 2)
                for (chip, _), errors in by_sequence.items():
                    by_chip[chip].append(float(np.mean(errors)))
                summary[f"{domain}/{quality}/{model}/{int(horizon)}"] = dict(
                    chip_equal_log_rmse=math.sqrt(float(np.mean([np.mean(v) for v in by_chip.values()]))) if by_chip else None,
                    scored_chips=len(by_chip), scored_sequences=len(by_sequence), predictions=len(selected),
                    future_command_changed_predictions=sum(p["future_recorded_input_changed"] for p in selected))
    return dict(schema="recorded-whole-chip-causal-prediction-v1", summary=summary, predictions=predictions,
                model_payloads=models, rejected=rejected, source="recorded_experiments_only", synthetic_samples=0,
                physical_size_validated=False, closed_loop_counterfactual_verified=False, control_authorized=False)
