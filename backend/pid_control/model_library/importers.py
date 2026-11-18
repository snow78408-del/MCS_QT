"""Read-only ingestion of audited history and completed control-session evidence."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .learning import fit_model, match_models
from .models import ChipContext, ResponseExperiment, canonical, digest, valid_flows
from .storage import ModelLibrary


def file_sha256(path: Path) -> str:
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def inventory_experiments(library: ModelLibrary, root: Path) -> dict:
    """Catalogue every source directory, without copying or interpreting raw media."""
    root = root.resolve(strict=True)
    rows = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or entry.is_symlink():
            continue
        counts: dict[str, int] = defaultdict(int)
        total_bytes = 0
        for directory, _, files in os.walk(entry, followlinks=False):
            for name in files:
                path = Path(directory) / name
                if path.is_symlink():
                    continue
                counts[path.suffix.lower() or "[no extension]"] += 1
                total_bytes += path.stat().st_size
        row = dict(kind="experiment_directory_inventory", source=str(entry),
                   files_by_extension=dict(counts), total_bytes=total_bytes,
                   review_status="unreviewed", training_eligible=False,
                   content_hash_verified=False,
                   note="Inventory only; filenames do not establish chip identity, pump era or diameter targets.")
        library.archive(row)
        rows.append(row)
    return dict(root=str(root), directories=len(rows), files=sum(sum(r["files_by_extension"].values()) for r in rows),
                total_bytes=sum(r["total_bytes"] for r in rows), review_status="unreviewed")


def import_audited_history(library: ModelLibrary, audit_path: Path) -> dict:
    """Use the existing post-replacement registry audit, never a calendar cutoff."""
    # Keep research-tool imports local; normal model-library use needs no OpenCV.
    from tools.evaluate_response_transfer import build_pairs

    audit_path = audit_path.resolve(strict=True)
    audit = read_json(audit_path)
    sources = audit["source_sha256"]
    dataset_path = next(Path(p) for p in sources if p.endswith("dataset.json"))
    registry_path = next(Path(p) for p in sources if p.endswith("stage_inventory.json"))
    for path in (dataset_path, registry_path):
        if file_sha256(path) != sources[str(path)]:
            raise ValueError(f"audited data source changed: {path.name}")
    checks = {row["uid"]: row for row in audit["source_checks"]}
    registry = {row["uid"]: row for row in read_json(registry_path)}
    # Verify session provenance too, not merely the audit's textual claim.
    for row in checks.values():
        if row["source"] == "post_replacement_registry":
            if row["uid"] not in registry:
                raise ValueError("post-replacement registry identity missing")
        else:
            path = Path(row["source"])
            if file_sha256(path) != row["sha256"] or sources.get(str(path)) != row["sha256"]:
                raise ValueError("post-replacement session provenance changed")
    stages = read_json(dataset_path)["stages"]
    stage_by_id = {s["uid"]: s for s in stages}
    if len(stage_by_id) != len(stages):
        raise ValueError("duplicate audited stage IDs")
    forbidden = {row["uid"]: row["reason"] for row in audit["pair_exclusions"]}
    pairs, exclusions = build_pairs([s for s in stages if s["uid"] in checks], "main")
    records, rejected = [], list(exclusions)
    provenance = f"audit_sha256:{file_sha256(audit_path)}; post_replacement_registry/session hashes checked"
    for stage in stages:
        library.archive(dict(kind="historical_stage", uid=stage["uid"], source=str(dataset_path),
                             source_sha256=sources[str(dataset_path)], stage=stage,
                             pump_status="verified_post_replacement" if stage["uid"] in checks else "unknown",
                             training_eligible=False, note="Stage archive; only separately admitted response pairs train."))
    for pair in pairs:
        before, after = [stage_by_id[uid] for uid in pair["uid"].split("->")]
        reason = forbidden.get(pair["uid"])
        if before["walls"] != after["walls"]:
            reason = reason or "cross_step_measurement_geometry_changed"
        if before["measurement_intensity_scale"] != after["measurement_intensity_scale"]:
            reason = reason or "cross_step_measurement_profile_changed"
        if not valid_flows(pair["q0"]) or not valid_flows(pair["q1"]):
            reason = reason or "outside_existing_flow_invariants"
        if reason:
            rejected.append(dict(uid=pair["uid"], reason=reason))
            continue
        # Unknown historical chip identity remains unknown. A date is not a chip.
        identity = registry.get(before["uid"], {}).get("chip_id")
        other = registry.get(after["uid"], {}).get("chip_id")
        if identity != other:
            rejected.append(dict(uid=pair["uid"], reason="cross_step_chip_identity_changed"))
            continue
        conditions = dict(measurement_profile="registered", intensity_scale=str(after["measurement_intensity_scale"]),
                          fluid="unrecorded", chip_geometry="unrecorded")
        records.append(ResponseExperiment(
            record_id=pair["uid"], session_id=pair["group"], chip_id=identity,
            measurement_domain="historical_1hz_registered_profile", conditions=conditions,
            source=str(dataset_path), source_sha256=sources[str(dataset_path)],
            pump_status="verified_post_replacement", quality_accepted=True, role="adaptation",
            q_before=tuple(pair["q0"]), q_after=tuple(pair["q1"]), baseline_length_px=float(pair["base"]),
            times_s=tuple(np.arange(5., 300., 10.)),
            lengths_px=tuple(float(v) if np.isfinite(v) else None for v in pair["post"]),
            admission_evidence=provenance,
        ))
    library.add_experiments(records)
    cohorts: dict[str, list] = defaultdict(list)
    for record in records:
        cohorts[canonical(record.conditions)].append(record)
    versions = []
    for members in cohorts.values():
        parents = {}
        for quadratic in (False, True):
            model = fit_model(members, quadratic=quadratic,
                              family="registered-response/" + ("quadratic" if quadratic else "linear"))
            parents[quadratic] = library.add_model(model)
            versions.append(parents[quadratic])
        # Local experts represent observed response blocks, not invented physical
        # chip classes. Sparse blocks remain records instead of unsupported models.
        blocks: dict[str, list] = defaultdict(list)
        for record in members:
            blocks[f"chip:{record.chip_id}" if record.chip_id else f"session:{record.session_id}"].append(record)
        from ..historical_adapter import flow_features
        for label, block in blocks.items():
            for quadratic, minimum in ((False, 3), (True, 6)):
                vectors = [flow_features(r.q_after, quadratic) - flow_features(r.q_before, quadratic) for r in block]
                if len(block) < minimum or np.linalg.matrix_rank(vectors) < (5 if quadratic else 1):
                    continue
                model = fit_model(block, quadratic=quadratic,
                                  family=f"registered-response/local-{digest(label)[:12]}/"
                                         + ("quadratic" if quadratic else "linear"),
                                  parent_version=parents[quadratic])
                versions.append(library.add_model(model))
    private_contexts = []
    for chip_id in sorted({r.chip_id for r in records if r.chip_id}):
        for members in cohorts.values():
            chip_records = [r for r in members if r.chip_id == chip_id]
            if not chip_records:
                continue
            context = ChipContext(chip_id, chip_records[0].measurement_domain, dict(chip_records[0].conditions))
            key = library.create_private(context)
            library.add_experiments(chip_records, context_key=key)
            report = match_models(library.models(), context, chip_records)
            library.save_snapshot(key, report)
            private_contexts.append(dict(chip_id=chip_id, context_key=key, records=len(chip_records),
                                         match_status=report["status"], geometry_verified=False))
    summary = dict(schema="audited-response-library-import-v1", audit=str(audit_path),
                   audit_sha256=file_sha256(audit_path), archived_stages=len(stages), admitted_pairs=len(records),
                   excluded_pairs=rejected, model_versions=versions,
                   private_contexts=private_contexts,
                   known_chip_ids=sorted({r.chip_id for r in records if r.chip_id}),
                   cross_chip_transfer_verified=False, control_authorized=False)
    library.archive(summary)
    return summary


def archive_private_trial(library: ModelLibrary, context_key: str, directory: Path) -> str:
    """Preserve all logged multi-action trajectories; do not mislabel them as isolated steps."""
    library.context(context_key)
    directory = directory.resolve(strict=True)
    files = [p for name in ("session_plan.json", "session_summary.json", "live_baseline.json",
                            "mpc_solves.json", "controller_evidence.json", "trial_result.json")
             if (p := directory / name).is_file()]
    if not files:
        raise ValueError("no completed trial evidence found")
    return library.archive(dict(kind="private_control_trajectory", context_key=context_key,
                                source=str(directory), sources={str(p): file_sha256(p) for p in files},
                                training_eligible=False,
                                note="Full committed-input history is retained in source logs. "
                                     "A multi-action control run is not an independent single-step calibration."))
