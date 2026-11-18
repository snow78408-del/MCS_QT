"""Read-only image replay, conditional private/MPC study, and typed shared intake."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter, MeasurementAnchor
from backend.pid_control.models import PIDInput
from backend.pid_control.model_library import ModelLibrary
from backend.pid_control.model_library.survey_archive import archive_reviewed_survey
from backend.pid_control.predictive_feedback import PredictiveFeedbackController, ResidualFeedbackSettings
from backend.pid_control.survey_counterfactual import ConditionalSurveyPath, score_hold_windows
from backend.pid_control.survey_dynamics import SurveySimulationProfile
from backend.pid_control.model_observer import ModelObserverSettings, OutputModelObserver
from backend.vision.endpoint_review_policy import interval_review_status
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from tools.review_survey_geometry import read, write, digest


def conditional_points(refs: list[dict], width_um: float, depth_um: float) -> list[dict]:
    if not all(math.isfinite(v) and v > 0 for v in (width_um, depth_um)):
        raise ValueError("explicit positive channel width and depth required")
    groups = {}
    for row in refs:
        matrix = np.linalg.inv(np.asarray(row["source_to_corrected_view"]))
        walls = row["corrected_walls"]
        raw = cv2.imread(row["source"]["image"], 0)
        if raw is None or digest(Path(row["source"]["image"])) != row["source"]["image_sha256"]:
            raise ValueError("reference original missing or changed")
        raw_height, raw_width = raw.shape
        for obj in row["objects"]:
            mapped = obj["transported"]
            if obj["intersects_fixed_artifact"] or not mapped["fully_inside_view"]:
                continue
            pair = mapped["interval_at_midline_px"]
            y = (row["shape"][0] - 1) / 2
            sensor = cv2.perspectiveTransform(np.array([[[pair[0], y], [pair[1], y]]], np.float64), matrix)[0]
            x = float(sensor[:, 0].mean())
            slopes = [(w["y2"] - w["y1"]) * raw_height / ((w["x2"] - w["x1"]) * raw_width) for w in walls]
            ys = [w["y1"] * raw_height + s * (x - w["x1"] * raw_width) for w, s in zip(walls, slopes)]
            width = (ys[1] - ys[0]) / math.sqrt(1 + float(np.mean(slopes)) ** 2)
            length_um = float(np.linalg.norm(sensor[1] - sensor[0])) * width_um / width
            value = equivalent_sphere_diameter_px(length_um, depth_um, width_um, correction=1.0)
            groups.setdefault(row["source"]["q1"], []).append((value, length_um))
    return [
        dict(
            q1=q,
            q2=20.0,
            width_um=width_um,
            depth_um=depth_um,
            reference_objects=len(values),
            assumed_equivalent_diameter_um=float(np.median([v[0] for v in values])),
            conditional_axial_length_um=float(np.median([v[1] for v in values])),
            reference_diameter_min_max_um=[min(v[0] for v in values), max(v[0] for v in values)],
            physical_measurement_accepted=False,
        )
        for q, values in sorted(groups.items())
    ]


def repaired_regression(refs: list[dict], evaluation: dict) -> dict:
    frames = []
    for before in evaluation["private_model_temporal_test"]["frames"]:
        row = next(r for r in refs if r["source"]["image_sha256"] == before["image_sha256"])
        ignored = [o["transported"]["interval_at_midline_px"] for o in row["objects"] if o["intersects_fixed_artifact"]]
        # Reuse the already frozen proposals. This is a development regression,
        # not another independent heldout evaluation or a parameter refit.
        proposed = before["predicted"] + before["ignored_predicted"]
        pred = [p for p in proposed if interval_review_status(p, row["shape"][1], ignored) == "reviewable_candidate"]
        truth = before["truth"]
        cost = np.ones((len(truth), len(pred)))
        for i, (a, b) in enumerate(truth):
            for j, (c, d) in enumerate(pred):
                cost[i, j] = 1 - max(0.0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))
        matches = []
        if cost.size:
            ii, jj = linear_sum_assignment(cost)
            matches = [(int(i), int(j)) for i, j in zip(ii, jj) if cost[i, j] <= 0.5]
        frames.append(
            dict(
                q1=before["q1"],
                tp=len(matches),
                fp=len(pred) - len(matches),
                fn=len(truth) - len(matches),
                endpoint_errors_px=[abs(pred[j][k] - truth[i][k]) for i, j in matches for k in (0, 1)],
            )
        )
    errors = [e for r in frames for e in r["endpoint_errors_px"]]
    return dict(
        role="development_regression_after_review",
        frames=frames,
        tp=sum(r["tp"] for r in frames),
        fp=sum(r["fp"] for r in frames),
        fn=sum(r["fn"] for r in frames),
        endpoint_p90_px=float(np.percentile(errors, 90)),
        new_independent_validation_passed=False,
        measurement_accepted=False,
        control_authorized=False,
    )


class ConditionalPlant:
    def __init__(self, path, scenario, start, seed):
        self.path, self.scenario, self.q = path, scenario, float(start)
        self.now = 0.0
        self.value = self.steady(self.q)
        self.history = [(0.0, self.q)]
        self.random = np.random.default_rng(seed)
        self.delivery = np.zeros(2)

    def steady(self, q):
        base = self.path.diameter(100.0, 20.0)
        return base + (self.path.diameter(float(q), 20.0) - base) * self.scenario["gain"] + self.scenario["bias_um"]

    def advance(self, seconds):
        start = self.now
        values = []
        for _ in range(round(seconds * 2)):
            delayed = self.now - self.scenario["delay_s"]
            command = next((q for t, q in reversed(self.history) if t <= delayed), self.history[0][1])
            self.value += (self.steady(command) - self.value) * (-math.expm1(-0.5 / self.scenario["tau_s"]))
            self.now += 0.5
            self.delivery += np.array([self.q, 20.0]) * 0.5 / 60
            values.append(self.value)
        truth = float(np.mean(values))
        measured = truth + float(self.random.normal(0.0, self.scenario["noise_um"]))
        return start, self.now, measured, truth

    def commit(self, q):
        # Explicit assumed transaction cost; it is not fitted pump timing.
        self.advance(4.0)
        self.q = float(q)
        self.history.append((self.now, self.q))


def simulate(path, points, scenario, start, target, seed, *, relative_zone_fraction=0.8, profile=None):
    profile = profile or SurveySimulationProfile(inner_zone_fraction=relative_zone_fraction)
    baseline = next(p for p in points if p["q1"] == 100.0)
    high = [p for p in points if p["q1"] >= 90.0]
    x = np.log([p["q1"] / 100 for p in high])
    lengths = np.array([p["conditional_axial_length_um"] for p in high])
    slope = float(x @ np.log(lengths / baseline["conditional_axial_length_um"]) / (x @ x))
    domain = "counterfactual_20261112_conditional_axial_um"
    adapter = HistoricalResponseAdapter(
        dict(
            output_unit="candidate_axial_strip_px",
            quadratic=False,
            coefficients=[slope * profile.gain_scale, 0.0],
            tau_s=profile.tau_s,
            delay_s=profile.delay_s,
        ),
        [(90.0, 20.0), (100.0, 20.0), (110.0, 20.0)],
        domain,
    )
    plant = ConditionalPlant(path, scenario, start, seed)
    anchor = MeasurementAnchor(
        start,
        20.0,
        baseline["conditional_axial_length_um"],
        1.0,
        baseline["width_um"],
        baseline["depth_um"],
        domain,
        "counterfactual baseline normalized axial coordinate; not a measured private establishment",
    )
    from dataclasses import replace

    periods = []
    for i in range(6):
        left, right, measured, _ = plant.advance(10.0)
        periods.append(
            dict(
                index=i,
                epoch=1,
                q1=start,
                q2=20.0,
                complete=True,
                mean_um=measured,
                cv_percent=1.0,
                invalid_fraction=0.0,
                valid_frames=100,
                mean_length_px=anchor.length_for_target(measured),
                window_start=left,
                window_end=right,
                source_start=left + 0.01,
                source_end=right - 0.01,
                max_source_gap_s=0.1,
            )
        )
    anchor = replace(anchor, length_px=float(np.mean([p["mean_length_px"] for p in periods])))
    controller = PredictiveFeedbackController(
        PIDConfig(
            q1_min=90.0,
            q1_max=110.0,
            q2_min=20.0,
            q2_max=20.0,
            total_flow_max=130.0,
            max_flow_change_per_cycle=2.0,
            diameter_deadband=0.25,
        ),
        adapter,
        anchor,
        10.0,
        experiment_id="counterfactual-only",
        model_source="today-reference-conditional-local-fit",
        experimental_authorized=True,
        model_feedback=True,
        use_mean_baseline=True,
        error_gears=False,
        target_relative_tolerance=0.5 / target,
        relative_zone_fraction=profile.inner_zone_fraction,
        feedback_settings=ResidualFeedbackSettings(
            horizon=6,
            proportional=0.0,
            integral_per_second=0.0,
            move_weight=profile.move_weight,
            minimum_prediction_horizon_s=max(160.0, 3 * profile.tau_s + profile.delay_s),
        ),
        transaction_penalty_um2=profile.transaction_penalty_um2,
    )
    controller.model_observer = OutputModelObserver(
        ModelObserverSettings(
            transient_tau_s=profile.tau_s,
            mean_noise_floor_um=profile.observer_noise_floor_um,
            bias_walk_std_um_per_10s=profile.observer_bias_walk_um,
            transient_stationary_std_um=profile.observer_transient_std_um,
        )
    )
    controller.initialize_baseline(dict(periods=periods, mean_length_px=anchor.length_px), (start, 20.0))
    logs = []
    transactions = 0
    reason = "duration_limit"
    # Reserve the complete possible transaction plus stop time before each
    # observation; a last command must not silently exceed the time limit.
    while plant.now + 10.0 + 4.0 + 30.0 <= 480.0:
        if plant.delivery[0] + 110.0 * (10.0 + 4.0 + 30.0) / 60 > 1000.0:
            reason = "liquid_budget_with_stop_reserve"
            break
        forecast = controller.predict_model_window(plant.now, plant.now + 10.0)
        left, right, measured, truth = plant.advance(10.0)
        missing = scenario.get("dropout") and 180 <= right <= 200
        row = dict(
            start_s=left,
            end_s=right,
            target_um=target,
            measured_um=None if missing else measured,
            forecast_before_measurement_um=forecast,
            flow_q1=plant.q,
            flow_q2=20.0,
            transaction=False,
        )
        if missing:
            row["status"] = "measurement_missing_hold"
        else:
            cv_proxy, mean_noise = profile.noise_input(measured, scenario["noise_um"])
            row["measurement_noise_est_percent"] = cv_proxy
            row["measurement_mean_noise_um"] = mean_noise
            item = PIDInput(
                target,
                measured,
                plant.q,
                20.0,
                10.0,
                len(logs) + 1,
                True,
                True,
                droplet_count=20,
                measurement_noise_est=cv_proxy,
                integration_dt=10.0,
                measurement_mean_noise_um=mean_noise,
            )
            candidate, command = controller.propose_at(item, window_start=left, window_end=right, decision_at=right)
            row["status"] = command.reason
            row["mean_noise_used_um"] = candidate.last_feedback.get("residual_mean_noise_um")
            if command.suggested_stop:
                reason = "controller_requested_stop"
                logs.append(dict(row, scoring_true_um=truth))
                break
            if not command.freeze_feedback:
                if abs(command.q1 - plant.q) > 0.01:
                    assert 90.0 - 1e-6 <= command.q1 <= 110.0 + 1e-6 and abs(command.q2 - 20.0) < 1e-6
                    assert abs(command.q1 - plant.q) <= 2.0 + 1e-6
                    plant.commit(command.q1)
                    transactions += 1
                    candidate.commit_applied(f"sim-{transactions}", plant.now, (plant.q, 20.0))
                    row["transaction"] = True
                controller = candidate
        # Scoring truth is released after the controller's decision only.
        row["scoring_true_um"] = truth
        logs.append(row)
    tail = [r for r in logs if r["start_s"] >= plant.now - 120.0]
    coverage = sum(r["end_s"] - r["start_s"] for r in tail)
    true_fraction = float(np.mean([abs(r["scoring_true_um"] - target) <= 0.5 for r in tail])) if tail else 0.0
    measured_fraction = (
        float(np.mean([r["measured_um"] is not None and abs(r["measured_um"] - target) <= 0.5 for r in tail]))
        if tail
        else 0.0
    )
    strict_hold = score_hold_windows(logs, plant.now, target)
    return dict(
        scenario=scenario,
        start_q1=start,
        target_um=target,
        requested_band_um=[target - 0.5, target + 0.5],
        initially_outside_band=abs(periods[-1]["mean_um"] - target) > 0.5,
        conditional_success=strict_hold["conditional_success"],
        strict_hold=strict_hold,
        inner_target_zone_fraction=profile.inner_zone_fraction,
        simulation_profile=asdict(profile),
        simulation_version="mean-noise-and-dynamics-v2",
        final_truth_band_fraction=true_fraction,
        final_measured_band_fraction=measured_fraction,
        final_q1=plant.q,
        elapsed_s=plant.now,
        transactions=transactions,
        stop_reason=reason,
        elapsed_with_stop_reserve_s=plant.now + 30.0,
        final120s_sampled_coverage_s=coverage,
        commanded_volume_upper_ul=(plant.delivery + np.array([55.0, 10.0])).tolist(),
        actual_device_operations=0,
        real_control_success_rate_measured=False,
        windows=logs,
    )


def raw_index(raw_root, output):
    sessions = []
    tasks = []
    sources = []
    for directory in sorted(raw_root.glob("group*_live_*")):
        summary_path = directory / "session_summary.json"
        if not summary_path.is_file():
            continue
        summary = read(summary_path)
        complete = bool(summary.get("result_layers", {}).get("run_completed"))
        sessions.append(
            dict(
                session=str(directory),
                run_completed=complete,
                measurement_accepted=False,
                use="raw_trace_and_review_only",
                stop=summary.get("stop"),
            )
        )
        for name in (
            "session_summary.json",
            "frame_manifest.ndjson",
            "registered_geometry.json",
            "source_identity.json",
            "commands.ndjson",
        ):
            path = directory / name
            if path.is_file():
                sources.append(dict(path=str(path), sha256=digest(path)))
        index = directory / "frame_manifest.ndjson"
        if not index.is_file():
            continue
        for line in index.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            path = directory / row["image"]
            exclusion = (
                "incomplete_or_geometry_interrupted_session"
                if not complete
                else (
                    "operator_rejected_old_80"
                    if directory.name == "group2_live_01" and row["phase"] == "Q1_80"
                    else None
                )
            )
            tasks.append(
                (
                    path,
                    dict(
                        session=str(directory),
                        image=row["image"],
                        phase=row["phase"],
                        capture_monotonic=row["host_monotonic_s"],
                        hardware_frame_id=row["hardware_frame_id"],
                        quality_exclusion=exclusion,
                        measurement_accepted=False,
                    ),
                )
            )
    index_path = output / "raw_image_index.ndjson"

    def hashed(task):
        path, row = task
        return dict(row, source_sha256=digest(path), bytes=path.stat().st_size)

    count = total = 0
    with index_path.open("x", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=4) as pool:
        for row in pool.map(hashed, tasks):
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
            total += row["bytes"]
            if count % 5000 == 0:
                print(json.dumps(dict(indexed_frames=count)), flush=True)
    sources.append(dict(path=str(index_path), sha256=digest(index_path)))
    return sessions, sources, count, total


def register_study(args) -> None:
    manifest = read(args.output / "shared_evidence_manifest.json")
    original_manifest_sha = digest(args.output / "shared_evidence_manifest.json")
    extras = [args.analysis_root / p for p in ("operator_evidence.json", "fixed_black_mask_review.json")]
    extras += list(args.analysis_root.glob("group*_fixed_black_mask.png"))
    extras += [args.raw_root / "group2_80_quality_review.json", args.output / "repaired_edge_regression.json"]
    known = {s["path"]: s["sha256"] for s in manifest["sources"]}
    for path in extras:
        value = digest(path)
        if str(path) not in known:
            manifest["sources"].append(dict(path=str(path), sha256=value))
        elif known[str(path)] != value:
            raise ValueError("manifest extension source conflict")
    manifest["original_manifest_sha256"] = original_manifest_sha
    manifest["operator_provenance_included"] = True
    requests = read(args.output / "conditional_private_range.json")
    if requests.get("actual_private_establishment_succeeded") is not False:
        raise ValueError("counterfactual study must preserve actual private qualification")
    library = ModelLibrary(args.database)
    backup = args.output / "shared_before_intake.sqlite3"
    if not backup.exists():
        with sqlite3.connect(library.path) as src, sqlite3.connect(backup) as dst:
            src.backup(dst)
    before = dict(eligible=library.summary()["shared_eligible"], models=len(library.models()))
    uid = archive_reviewed_survey(library, context_key=args.context_key, manifest=manifest)
    refined = args.output / "refined_control_v3"
    if not (refined / "summary.json").is_file():
        raise ValueError("complete refined simulation and strict hold scoring before registration")
    if any(r.get("elapsed_with_stop_reserve_s", float("inf")) > 480.0 for r in read(refined / "summary.json")):
        raise ValueError("simulation time/stop reserve exceeded")
    study = library.archive(
        dict(
            kind="counterfactual_survey_study",
            context_key=args.context_key,
            source_manifest_archive_id=uid,
            range_file=str(args.output / "conditional_private_range.json"),
            range_sha256=digest(args.output / "conditional_private_range.json"),
            simulation_protocol=str(args.output / "simulation_protocol.json"),
            protocol_sha256=digest(args.output / "simulation_protocol.json"),
            baseline_summary_file=str(args.output / "simulation_summary.json"),
            baseline_summary_sha256=digest(args.output / "simulation_summary.json"),
            refined_protocol=str(refined / "protocol.json"),
            refined_protocol_sha256=digest(refined / "protocol.json"),
            summary_file=str(refined / "summary.json"),
            summary_sha256=digest(refined / "summary.json"),
            scoring="time-weighted120s with missing/gap penalties; at least90percent in band",
            actual_measurement_accepted=False,
            training_eligible=False,
            control_authorized=False,
        )
    )
    after = dict(eligible=library.summary()["shared_eligible"], models=len(library.models()))
    if before != after:
        raise RuntimeError("unqualified evidence changed active response/model counts")
    payload = dict(
        database=str(library.path),
        raw_archive_id=uid,
        counterfactual_study_archive_id=study,
        before=before,
        after=after,
        backup=str(backup),
        summary=library.summary(),
    )
    destination = args.output / "shared_registration.json"
    if destination.exists():
        old = read(destination)
        if (old["raw_archive_id"], old["counterfactual_study_archive_id"]) != (uid, study):
            raise ValueError("immutable registration conflict")
    else:
        write(destination, payload)
    print(
        json.dumps(
            dict(
                shared_raw_archive_id=uid,
                shared_counterfactual_archive_id=study,
                active_response_and_models_unchanged=before == after,
            )
        ),
        flush=True,
    )


def run(args):
    if args.register_only:
        register_study(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    refs = read(args.analysis_root / "manual_wall_intake_v1/reprojected_references.json")
    points = conditional_points(refs, args.width_um, args.depth_um)
    high = [p for p in points if p["q1"] >= 90]
    path = ConditionalSurveyPath(
        tuple(p["q1"] for p in high),
        tuple(p["assumed_equivalent_diameter_um"] for p in high),
        20.0,
        str(args.analysis_root / "manual_wall_intake_v1/reprojected_references.json"),
    )
    all_path = ConditionalSurveyPath(
        tuple(p["q1"] for p in points), tuple(p["assumed_equivalent_diameter_um"] for p in points), 20.0, path.source
    )
    regression = repaired_regression(refs, read(args.analysis_root / "corrected_endpoint_model_v1/evaluation.json"))
    write(args.output / "repaired_edge_regression.json", regression)
    width = min(path.diameters_um), max(path.diameters_um)
    targets = [width[0] + f * (width[1] - width[0]) for f in (0.2, 0.5, 0.8)]
    example = float(np.mean(width))
    requests = dict(
        points=points,
        all_scanned_conditional_range=all_path.range_report(),
        preferred_high_flow_branch=path.range_report(),
        conditional_requests=[path.suggest(t, current_q1=100.0) for t in targets],
        example_band=path.suggest_band(example - 0.5, example + 0.5, current_q1=100.0),
        verified_user_selectable_range_um=None,
        actual_private_establishment_succeeded=False,
        assumptions=[
            f"manual boundaries and declared {args.width_um:g}x{args.depth_um:g}um geometry exact",
            "volume correction1 and project plug-volume formula applicable",
            "two reference times represent each180s steady node",
            "continuous local interpolation valid",
            "dynamics, noise and transaction assumptions supplied separately; no measured time constant",
        ],
    )
    write(args.output / "conditional_private_range.json", requests)
    scenarios = [
        dict(name="fast", tau_s=15.0, delay_s=0.0, gain=0.85, bias_um=0.0, noise_um=0.10),
        dict(name="moderate_mismatch", tau_s=45.0, delay_s=10.0, gain=1.15, bias_um=0.3, noise_um=0.15),
        dict(name="slow_dropout", tau_s=90.0, delay_s=20.0, gain=1.0, bias_um=-0.3, noise_um=0.2, dropout=True),
    ]
    write(
        args.output / "simulation_protocol.json",
        dict(
            schema="counterfactual-private-study-v1",
            targets_um=targets,
            starts_q1=[90.0, 110.0],
            fixed_q2=20.0,
            scenarios=scenarios,
            controller="existing PredictiveFeedbackController with model-state feedback",
            max_step_q1_ul_min=2.0,
            tolerance_um=0.5,
            usable_each_ul=1000.0,
            duration_limit_s=480.0,
            hold_window_s=120.0,
            actual_measurement_accepted=False,
            private_establishment_assumed=True,
            real_hardware_used=False,
            reference_source_sha256=digest(Path(path.source)),
            controller_sha256=digest(Path("backend/pid_control/predictive_feedback.py")),
        ),
    )
    summaries = []
    for si, scenario in enumerate(scenarios):
        for start in (90.0, 110.0):
            for ti, target in enumerate(targets):
                result = simulate(path, points, scenario, start, target, 1000 + 100 * si + int(start) + ti)
                name = f"{scenario['name']}_start{int(start)}_target{ti}"
                write(args.output / f"{name}.json", result)
                summaries.append(dict(name=name, **{k: v for k, v in result.items() if k != "windows"}))
        print(json.dumps(dict(scenario=scenario["name"], runs_completed=len(summaries))), flush=True)
    write(args.output / "simulation_summary.json", summaries)
    sessions, sources, count, total = raw_index(args.raw_root, args.output)
    for relative in (
        "manual_wall_intake_v1/human_wall_answers_original.json",
        "manual_wall_intake_v1/human_endpoint_answers_original.json",
        "manual_wall_intake_v1/reprojected_references.json",
        "failure_diagnosis_20261112_v1/diagnosis_zh.md",
        "recognition_quarantine.json",
    ):
        p = args.analysis_root / relative
        sources.append(dict(path=str(p), sha256=digest(p)))
    manifest = dict(
        schema="reviewed-survey-evidence-v1",
        source_campaign=str(args.raw_root),
        sessions=sessions,
        sources=sources,
        pump_status="verified_post_replacement",
        chip_group="candidate_chip_20261112_01",
        chip_serial_verified=False,
        fluid_recipe="unchanged within day; absolute recipe unspecified",
        flow_direction="right_to_left",
        reference_annotations=dict(wall_frames=4, endpoint_frames=18, repeated_presentations=36),
        raw_image_count=count,
        raw_bytes=total,
        measurement_accepted=False,
        training_eligible=False,
        control_authorized=False,
        quality_exclusions=["all incomplete/geometry-interrupted runs", "group2_live_01 Q1_80 operator rejected"],
        operator_observed_high_flow_trend="90->100->110 increasing size; retained as operator-supported qualitative observation",
        qualification="raw evidence and optical annotations admitted; physical diameter response rejected",
    )
    write(args.output / "shared_evidence_manifest.json", manifest)
    if args.register_shared:
        register_study(args)
    print(
        json.dumps(
            dict(
                conditional_points=points,
                high_flow_conditional_span_um=width,
                development_regression=dict(
                    tp=regression["tp"],
                    fp=regression["fp"],
                    fn=regression["fn"],
                    endpoint_p90_px=regression["endpoint_p90_px"],
                ),
                simulations=len(summaries),
                conditional_successes=sum(r["conditional_success"] for r in summaries),
                raw_image_count=count,
                raw_bytes=total,
                output=str(args.output),
            ),
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("analysis-root", "raw-root", "output", "database"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--width-um", type=float, required=True)
    parser.add_argument("--depth-um", type=float, required=True)
    parser.add_argument("--context-key", required=True)
    parser.add_argument("--register-shared", action="store_true")
    parser.add_argument("--register-only", action="store_true")
    run(parser.parse_args())
