"""Replay every inventoried phase with real reviewers and acknowledged input history."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.session_corpus import audit_session, committed_inputs, confined_path
from backend.pid_control.model_library.observed_range import SizeFrame, observed_envelope
from backend.vision.archived_geometry import locate_archived_pair
from backend.vision.model_bundle import load_reviewed_bundle
from backend.vision.review_coordinates import bounded_channel_view, source_channel_length_ratios


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def recorded_flow_at(history: list[dict], stamp: float) -> list[float] | None:
    if not math.isfinite(stamp):
        raise ValueError("Finite capture clock required")
    previous = -math.inf
    for row in history:
        if (
            not math.isfinite(row["at_s"])
            or row["at_s"] < previous
            or len(row["flow"]) != 2
            or any(not math.isfinite(q) or q <= 0 for q in row["flow"])
        ):
            raise ValueError("Ordered acknowledged positive input settings required")
        previous = row["at_s"]
    known = [row for row in history if row["at_s"] <= stamp]
    return list(known[-1]["flow"]) if known else None


def observation_session(path: Path) -> Path | None:
    return next((p for p in path.parents if (p / "frame_manifest.ndjson").is_file()), None)


def run_day(day: str, stages: list[dict], profile: dict, output: str, cached_audits: dict) -> dict:
    cv2.setNumThreads(1)
    import torch

    directory = Path(output) / day
    directory.mkdir(exist_ok=False)
    model, model_sources = load_reviewed_bundle(Path(profile["bundle"]))
    torch.set_num_threads(1)
    reference_fits = read(profile["wall_prior"])["fits"] if profile.get("wall_prior") else None
    evidence = {}
    wanted = {str(Path(f["image"]).resolve()).lower() for s in stages for f in s["frames"]}
    counters, source_dispositions = Counter(), Counter()
    frames_for_range, previews, phase_summaries = [], [], []
    seen, digest_flows, conflicts = {}, {}, set()
    path = directory / "frames.ndjson.gz"
    with gzip.open(path, "xt", encoding="utf-8", compresslevel=1) as stream:
        for stage in stages:
            accepted_pump = stage["pump_status"] in (
                "registered_post_replacement",
                "operator_confirmed_post_replacement",
            )
            disposition = []
            if not accepted_pump:
                disposition.append(stage["pump_status"])
            if stage.get("exclusion"):
                disposition.append("existing_training_exclusion")
            phase_counts = Counter()
            active = model.new_session()
            for fact in stage["frames"]:
                source = Path(fact["image"])
                row = dict(
                    stage_id=stage["uid"],
                    day=day,
                    phase=stage["phase"],
                    source=str(source),
                    registered_time_s=fact["t"],
                    nominal_flow=[stage.get("q1"), stage.get("q2")],
                    source_disposition=list(disposition),
                    physical_size_validated=False,
                    control_authorized=False,
                )
                counters["inventoried_samples"] += 1
                if not accepted_pump:
                    row["status"] = "pump_provenance_excluded"
                elif not source.is_file():
                    row["status"] = "missing_original"
                else:
                    session = observation_session(source)
                    source_key = str(source.resolve()).lower()
                    audit = None
                    inputs = None
                    frame = None
                    if session is not None:
                        key = str(session.resolve()).lower()
                        if key not in evidence:
                            audit = cached_audits.get(key)
                            if audit is None:
                                audit = audit_session(session)
                            for name, expected in audit.get("source_sha256", {}).items():
                                if sha(name) != expected:
                                    raise ValueError("Archived source metadata changed: " + name)
                            inputs = committed_inputs(session, audit)
                            indexed = {}
                            with (session / "frame_manifest.ndjson").open(encoding="utf-8-sig") as manifest:
                                for line in manifest:
                                    if not line.strip():
                                        continue
                                    item = json.loads(line)
                                    image = str(confined_path(session, item["image"])).lower()
                                    if image in wanted:
                                        indexed[image] = item
                            evidence[key] = dict(audit=audit, inputs=inputs, frames=indexed)
                        entry = evidence[key]
                        audit, inputs, frame = entry["audit"], entry["inputs"], entry["frames"].get(source_key)
                        if audit.get("nonmonotonic_or_duplicate_clocks") or audit.get("changed_raw_sizes"):
                            row["source_disposition"].append("source_integrity_unresolved")
                    flow = None
                    stamp = None
                    if inputs is not None and frame is not None:
                        stamp = float(frame["host_monotonic_s"])
                        flow = recorded_flow_at(inputs["history"], stamp)
                        origin = inputs["initial_observation_start"]
                        offset = stamp - origin if origin is not None else None
                        row.update(
                            session=str(session),
                            capture_monotonic=stamp,
                            session_offset_s=offset,
                            hardware_frame_id=frame.get("hardware_frame_id"),
                            flow=flow,
                            flow_evidence="acknowledged_device_setting" if flow else "input_unknown",
                            transaction_overlapping=any(
                                t["start"] <= stamp < t["end"] for t in inputs["interruptions"]
                            ),
                            node_quality_excluded=any(
                                t["start"] <= stamp < t["end"] for t in inputs.get("excluded_intervals", [])
                            ),
                        )
                        if audit["explicitly_excluded_from_model_training"]:
                            row["source_disposition"].append("operator_training_exclusion")
                    elif stage["pump_status"] == "registered_post_replacement" and all(
                        isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in row["nominal_flow"]
                    ):
                        flow = list(row["nominal_flow"])
                        row.update(
                            session=str(source.parent),
                            session_offset_s=float(fact["t"]),
                            flow=flow,
                            flow_evidence="registered_historical_stage_setting",
                            transaction_overlapping=False,
                            node_quality_excluded=False,
                        )
                    else:
                        row.update(
                            session=str(session or source.parent),
                            session_offset_s=None,
                            flow=None,
                            flow_evidence="input_unknown",
                            transaction_overlapping=False,
                            node_quality_excluded=False,
                        )
                    content = source.read_bytes()
                    fingerprint = hashlib.sha256(content).hexdigest()
                    if fact.get("expected_sha256", fingerprint) != fingerprint:
                        raise ValueError("Registered raw image changed: " + str(source))
                    row["source_sha256"] = fingerprint
                    if fingerprint in seen:
                        row.update(status="duplicate_original", duplicate_of=seen[fingerprint])
                        if (
                            flow
                            and fingerprint in digest_flows
                            and not np.allclose(flow, digest_flows[fingerprint], rtol=0.0, atol=1e-6)
                        ):
                            conflicts.add(fingerprint)
                    else:
                        seen[fingerprint] = str(source)
                        if flow:
                            digest_flows[fingerprint] = flow
                        raw = (
                            np.load(source, allow_pickle=False)
                            if source.suffix.lower() == ".npy"
                            else cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_GRAYSCALE)
                        )
                        if raw is None:
                            row["status"] = "decode_failed"
                        else:
                            walls = stage.get("walls")
                            geometry = dict(
                                source=stage.get("geometry_source", "registered_geometry_proposal"), valid=bool(walls)
                            )
                            if reference_fits is not None:
                                walls, geometry = locate_archived_pair(raw, reference_fits)
                            if walls is None:
                                row.update(status="geometry_unresolved", geometry=geometry)
                            else:
                                try:
                                    view, transform, _ = bounded_channel_view(raw, walls)
                                except ValueError as error:
                                    row.update(status="geometry_unresolved", geometry=geometry, error=str(error))
                                    counters[row["status"]] += 1
                                    phase_counts[row["status"]] += 1
                                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                                    continue
                                ignored = profile.get("ignored_ranges", [])
                                prediction = active.predict(view, ignored_ranges=ignored)
                                ratios = source_channel_length_ratios(prediction["intervals"], transform, view.shape)
                                row.update(
                                    status="reviewed_optical_candidates" if ratios else "recognition_unresolved",
                                    geometry=geometry,
                                    walls=walls,
                                    view_shape=list(view.shape),
                                    prediction=prediction,
                                    length_ratios=ratios,
                                    mean_length_ratio=float(np.mean(ratios)) if ratios else None,
                                    model_domain_status=profile["domain_status"],
                                )
                                counters["actual_cnn_calls"] += prediction["model_calls"]["cnn"]
                                counters["actual_endpoint_calls"] += prediction["model_calls"]["endpoint"]
                                counters["actual_dino_crops"] += prediction["model_calls"]["dino_crops"]
                                if (
                                    flow
                                    and row["session_offset_s"] is not None
                                    and row["session_offset_s"] >= 0
                                    and not row["source_disposition"]
                                    and not row["transaction_overlapping"]
                                    and not row["node_quality_excluded"]
                                ):
                                    frames_for_range.append(
                                        SizeFrame(
                                            profile["chip_group"],
                                            row["session"],
                                            row["session_offset_s"],
                                            tuple(flow),
                                            fingerprint,
                                            tuple(ratios),
                                            "complete-outer-endpoints/source-inner-wall-ratio-v2",
                                        )
                                    )
                                if len(previews) < 8 and ratios and (not previews or previews[-1][0] != stage["uid"]):
                                    previews.append((stage["uid"], row, view.copy()))
                counters[row["status"]] += 1
                phase_counts[row["status"]] += 1
                for reason in row["source_disposition"]:
                    source_dispositions[reason] += 1
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            phase_summaries.append(
                dict(
                    stage_id=stage["uid"],
                    source_frame_entries=stage.get("total_registered_frames"),
                    sampled=len(stage["frames"]),
                    statuses=dict(phase_counts),
                )
            )
            print(json.dumps(dict(day=day, stage=stage["uid"], counts=dict(counters))), flush=True)
    envelope = (
        observed_envelope([r for r in frames_for_range if r.source_sha256 not in conflicts])
        if any(r.source_sha256 not in conflicts for r in frames_for_range)
        else None
    )
    write(
        directory / "envelope.json",
        dict(
            envelope=envelope,
            source_conflicts=sorted(conflicts),
            full_frame_corpus_replayed=False,
            sampling="inventoried three frames per ten-second window plus endpoints",
            physical_size_validated=False,
            control_authorized=False,
        ),
    )
    panels = []
    for _, row, view in previews:
        image = cv2.resize(
            cv2.cvtColor(cv2.normalize(view, None, 0, 255, cv2.NORM_MINMAX), cv2.COLOR_GRAY2BGR), (1040, 100)
        )
        for a, b in row["prediction"]["intervals"]:
            cv2.rectangle(
                image, (round(a * 1040 / view.shape[1]), 0), (round(b * 1040 / view.shape[1]), 99), (0, 180, 255), 1
            )
        panel = np.full((135, 1040, 3), 245, np.uint8)
        cv2.putText(
            panel,
            f"{day} {row['phase']} | original-bound candidates; optical qualification pending",
            (3, 24),
            0,
            0.46,
            (0, 0, 0),
            1,
        )
        panel[35:] = image
        panels.append(panel)
    if panels:
        cv2.imwrite(str(directory / "candidate_gallery.png"), np.vstack(panels))
    for index, (key, entry) in enumerate(evidence.items()):
        if any(sha(name) != expected for name, expected in entry["audit"].get("source_sha256", {}).items()):
            raise ValueError("Source metadata changed during replay")
        write(directory / f"session_{index:03d}.json", dict(session=key, audit=entry["audit"], inputs=entry["inputs"]))
    result = dict(
        day=day,
        phases=len(stages),
        counts=dict(counters),
        source_dispositions=dict(source_dispositions),
        completed=True,
        frames_source=str(path),
        frames_sha256=sha(path),
        model_sources=model_sources,
        source_conflicts=sorted(conflicts),
        hardware_operations=0,
        measurement_domain="complete-outer-endpoints/source-inner-wall-ratio-v2",
    )
    write(directory / "completion.json", result)
    return result


def day_job(*args):
    try:
        return run_day(*args)
    except Exception as error:
        # Keep the failure explicit and allow the other independent days to
        # finish. The corpus completion flag remains false on any failure.
        directory = Path(args[3]) / args[0]
        directory.mkdir(parents=True, exist_ok=True)
        result = dict(
            day=args[0],
            completed=False,
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(),
            hardware_operations=0,
        )
        write(directory / "failure.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stages", type=Path, required=True)
    parser.add_argument("--profiles", type=Path, required=True)
    parser.add_argument("--audits-from", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("one to four bounded offline workers required")
    stages, profiles = read(args.stages), read(args.profiles)
    groups = {day: [s for s in stages if s["date"] == day] for day in profiles}
    omitted = [s["uid"] for s in stages if s["date"] not in profiles]
    cached = {}
    if args.audits_from:
        cached = {str(Path(r["session"]).resolve()).lower(): r for r in read(args.audits_from)["sessions"]}
    repo = Path(__file__).resolve().parents[1]
    code = [
        Path(__file__),
        repo / "backend/pid_control/model_library/session_corpus.py",
        repo / "backend/pid_control/model_library/observed_range.py",
        *[
            (repo / "backend/vision" / name)
            for name in (
                "archived_geometry.py",
                "model_review.py",
                "model_bundle.py",
                "recognition_feedback.py",
                "recognition_preprocess.py",
                "reference_endpoints.py",
                "review_coordinates.py",
                "learned_phase.py",
            )
        ],
    ]
    bindings = {str(p): sha(p) for p in [args.stages, args.profiles, *code]}
    results = []
    if args.resume:
        if read(args.output / "protocol.json")["source_sha256"] != bindings:
            raise ValueError("Replay code, profiles or source inventory changed; resume refused")
        for day in groups:
            completed = args.output / day / "completion.json"
            if completed.exists():
                result = read(completed)
                if sha(result["frames_source"]) != result["frames_sha256"] or any(
                    sha(name) != expected for name, expected in result["model_sources"].items()
                ):
                    raise ValueError("Completed day or model sources changed")
                results.append(result)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        write(
            args.output / "protocol.json",
            dict(
                source_sha256=bindings,
                days=sorted(groups),
                omitted_unresolved_days=omitted,
                workers=args.workers,
                hardware_operations=0,
            ),
        )
        for path in code:
            destination = args.output / "frozen_source" / path.relative_to(repo)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(path.read_bytes())
    complete_days = {r["day"] for r in results}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {
            pool.submit(day_job, day, members, profiles[day], str(args.output), cached): day
            for day, members in groups.items()
            if day not in complete_days
        }
        for job in as_completed(jobs):
            results.append(job.result())
            print(json.dumps(dict(completed_days=len(results), total_days=len(groups))), flush=True)
    if any(sha(path) != expected for path, expected in bindings.items()):
        raise ValueError("Replay source or code changed; completion withheld")
    write(
        args.output / "completion.json",
        dict(
            days=results,
            all_profiled_phases_processed=all(r["completed"] for r in results),
            all_original_frames_processed=False,
            hardware_operations=0,
            physical_control_verified=False,
        ),
    )


if __name__ == "__main__":
    main()
