"""Audit, review and version recorded experimental sessions without device access."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.pid_control.model_library.corpus_review import ReviewPolicy, review_session
from backend.pid_control.model_library.session_corpus import audit_session, discover_sessions, read_json, sha256
from backend.pid_control.model_library.models import digest


def write_new(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def audit_job(directory: str) -> dict:
    try:
        return audit_session(Path(directory))
    except (ValueError, KeyError, OSError, TypeError) as error:
        return dict(schema="recorded-session-audit-v1", session=directory, session_key=digest(directory),
                    audit_failed=True, reason=f"{type(error).__name__}: {error}",
                    normal_training_eligible=False, control_authorized=False)


def review_job(audit: dict, output: str, assets: dict, policy: dict) -> dict:
    try:
        result = review_session(audit, Path(output), assets, ReviewPolicy(**policy))
        return dict(session_key=audit["session_key"], output=output,
                    candidate_signal_windows=result["candidate_signal_windows"], frames=result["frames"],
                    excluded=result["excluded_from_normal_training"], completed=True)
    except (ValueError, KeyError, OSError, TypeError, RuntimeError) as error:
        directory = Path(output)
        directory.mkdir(parents=True, exist_ok=True)
        failure = dict(session_key=audit["session_key"], output=output, completed=False,
                       reason=f"{type(error).__name__}: {error}", control_authorized=False)
        write_new(directory / "failure.json", failure)
        return failure


def optical_assets(root: Path) -> dict:
    freeze_path = root / "full_vision_replay_20261107_v3/freeze.json"
    freeze = read_json(freeze_path)
    sources = freeze["asset_sha256"]
    def find(suffix):
        path = next(Path(name) for name in sources if name.replace("\\", "/").endswith(suffix))
        if sha256(path) != sources[str(path)]:
            raise ValueError("review model asset differs from existing frozen replay")
        return str(path)
    phase = find("phase_context.pt")
    complete = find("completeness.npz")
    return dict(phase_model=phase, phase_model_sha256=sha256(Path(phase)),
                phase_freeze=find("frozen_model.json"), completeness_model=complete,
                completeness_model_sha256=sha256(Path(complete)),
                corrected_stages=find("results_v1/results.json"), source_replay_freeze=str(freeze_path),
                source_replay_freeze_sha256=sha256(freeze_path))


def read_evidence(path: Path, root: Path) -> dict:
    evidence = read_json(path)
    if (evidence.get("schema") != "operator-corpus-evidence-v1" or not evidence.get("operator_statement")
            or not evidence.get("reported_on") or not isinstance(evidence.get("campaigns"), list)):
        raise ValueError("explicit operator-confirmed source and chip campaign evidence required")
    seen = set()
    for campaign in evidence["campaigns"]:
        directory = (root / campaign["directory"]).resolve()
        if (root.resolve() not in directory.parents or directory in seen or not directory.is_dir()
                or campaign.get("pump_status") != "verified_post_replacement" or not campaign.get("chip_group")):
            raise ValueError("confined distinct campaign, pump evidence and chip group required")
        seen.add(directory)
    return evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--audits-from", type=Path, help="reuse immutable source audits after checking metadata hashes")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 4:
        parser.error("use one to four independent source workers")
    root = args.root.resolve(strict=True)
    evidence = read_evidence(args.evidence, root)
    if args.output.resolve() == root or root in args.output.resolve().parents:
        parser.error("output must be outside the source experiment tree")
    assets = {} if args.metadata_only else optical_assets(root)
    policy = asdict(ReviewPolicy())
    repo = Path(__file__).resolve().parents[1]
    source_names = [Path(__file__), *[repo / "backend/pid_control/model_library" / name for name in
                    ("session_corpus.py", "corpus_review.py", "models.py")],
                    repo / "backend/vision/capsule_outline.py", repo / "backend/vision/completeness.py",
                    repo / "backend/vision/rectified_roi.py", repo / "backend/vision/rectified_measurement.py",
                    repo / "tools/precision_vision_lab.py",
                    repo / "tools/full_vision_replay.py"]
    fingerprints = {str(p.relative_to(repo)): sha256(p) for p in source_names}
    sessions = discover_sessions(root)
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = args.output / "frozen_source"
    for name in fingerprints:
        destination = frozen / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((repo / name).read_bytes())
    write_new(args.output / "protocol.json", dict(schema="recorded-corpus-intake-v1", root=str(root),
        evidence=evidence, evidence_sha256=sha256(args.evidence), optical_assets=assets, review_policy=policy,
        sources_sha256=fingerprints, discovered_sessions=[str(p) for p in sessions], workers=args.workers,
        metadata_only=args.metadata_only, audit_cache=str(args.audits_from) if args.audits_from else None,
        hardware_requested=False, control_authorized=False))
    audits = []
    audit_directory = args.output / "audits"
    audit_directory.mkdir()
    if args.audits_from is not None:
        previous = [read_json(path) for path in sorted((args.audits_from / "audits").glob("*.json"))]
        if {r["session"] for r in previous} != {str(p) for p in sessions}:
            raise ValueError("cached source inventory does not cover current discovered sessions")
        for audit in previous:
            for name, expected in audit.get("source_sha256", {}).items():
                if sha256(Path(name)) != expected:
                    raise ValueError("cached source metadata changed")
            audits.append(audit)
            write_new(audit_directory / (audit["session_key"] + ".json"), audit)
        print(f"Reused {len(audits)} source audits after metadata hash checks.", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(audit_job, str(session)) for session in sessions]
            for future in as_completed(futures):
                audit = future.result()
                audits.append(audit)
                write_new(audit_directory / (audit["session_key"] + ".json"), audit)
                print(json.dumps(dict(stage="audit", completed=len(audits), total=len(sessions),
                                     session=Path(audit["session"]).name, failed=audit.get("audit_failed", False))), flush=True)
    campaigns = {(root / row["directory"]).resolve(): row for row in evidence["campaigns"]}
    selected = []
    manifests_seen = set()
    for audit in sorted(audits, key=lambda r: r["session"]):
        path = Path(audit["session"])
        campaign = next((v for p, v in campaigns.items() if p in path.parents), None)
        if campaign is None:
            audit["intake_role"] = "historical_or_unresolved_source"
            continue
        audit["operator_campaign"] = campaign
        manifest = audit.get("source_manifest_sha256")
        if audit.get("audit_failed") or not audit.get("raw_frame_entries") or audit.get("nonmonotonic_or_duplicate_clocks"):
            audit["intake_role"] = "source_quarantine"
        elif audit["explicitly_excluded_from_model_training"]:
            audit["intake_role"] = "operator_excluded_diagnostics_only"
        elif manifest in manifests_seen:
            audit["intake_role"] = "duplicate_manifest_alias"
        else:
            manifests_seen.add(manifest)
            audit["intake_role"] = "candidate_signal_review"
            selected.append(audit)
    reviews = []
    if not args.metadata_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(review_job, audit, str(args.output / "reviews" / audit["session_key"]), assets, policy) for audit in selected]
            for future in as_completed(futures):
                result = future.result()
                reviews.append(result)
                print(json.dumps(dict(stage="review", completed_count=len(reviews), total=len(selected), **result)), flush=True)
    write_new(args.output / "inventory.json", dict(sessions=audits, reviews=reviews, session_count=len(audits),
        selected_for_review=len(selected), normal_control_training_qualified=False, hardware_requested=False))
    if sha256(args.evidence) != read_json(args.output / "protocol.json")["evidence_sha256"]:
        raise ValueError("operator source evidence changed during review")
    if fingerprints != {str(p.relative_to(repo)): sha256(p) for p in source_names}:
        raise ValueError("source changed during corpus review; completion withheld")
    write_new(args.output / "completion.json", dict(sessions=len(audits), reviews=len(reviews),
        review_failures=sum(not r["completed"] for r in reviews), source_unchanged=True,
        hardware_requested=False, control_authorized=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
