from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.pid_control.model_library import ModelLibrary
from backend.pid_control.model_library.importers import (
    archive_private_trial, file_sha256, import_audited_history, inventory_experiments,
)
from test_model_library import CONTEXT, experiment, private_records, seeded_library
from tools.manage_model_library import main
from tools.run_live_historical_mpc_trial import load_private_trial_adapter, plan_experimental_domain


def save(path: Path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def audit_fixture(tmp_path):
    stages = []
    for i, q in enumerate(((50., 20.), (60., 20.), (70., 20.), (70., 25.))):
        stages.append(dict(uid=f"stage-{i}", date="20261101", block="synthetic-session", q1=q[0], q2=q[1],
                           exclusion=None, walls=["test-geometry-a" if i < 2 else "test-geometry-b"],
                           measurement_intensity_scale=1,
                           bins={"main": [dict(value=70. + i) for _ in range(30)]}))
    dataset = tmp_path / "dataset.json"
    registry = tmp_path / "stage_inventory.json"
    save(dataset, dict(stages=stages))
    save(registry, [dict(uid=s["uid"], chip_id=None) for s in stages])
    audit = tmp_path / "audit.json"
    save(audit, dict(source_sha256={str(p): file_sha256(p) for p in (dataset, registry)},
                     source_checks=[dict(uid=s["uid"], source="post_replacement_registry") for s in stages],
                     pair_exclusions=[]))
    return audit, dataset


def test_audited_ingestion_preserves_exclusions_unknown_chip_identity_and_is_idempotent(tmp_path):
    library = ModelLibrary(tmp_path / "library.sqlite3")
    audit, _ = audit_fixture(tmp_path)
    report = import_audited_history(library, audit)
    assert report["archived_stages"] == 4 and report["admitted_pairs"] == 2
    assert report["excluded_pairs"] == [dict(uid="stage-1->stage-2", reason="cross_step_measurement_geometry_changed")]
    assert all(r.chip_id is None for r in library.experiments())
    assert len(library.models()) == 2
    import_audited_history(library, audit)
    assert library.summary()["shared_records"] == 2
    assert library.summary()["archives"] == 5


def test_changed_audited_source_is_rejected_before_any_data_admission(tmp_path):
    library = ModelLibrary(tmp_path / "library.sqlite3")
    audit, dataset = audit_fixture(tmp_path)
    dataset.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="source changed"):
        import_audited_history(library, audit)
    assert library.summary()["shared_records"] == 0 and library.summary()["archives"] == 0


def test_inventory_and_private_trajectory_archive_never_become_training_rows(tmp_path):
    library, key = seeded_library(tmp_path)
    root = tmp_path / "experiments"
    folder = root / "test-50-60-70"
    folder.mkdir(parents=True)
    (folder / "raw.mp4").write_bytes(b"test-media-only")
    save(folder / "session_summary.json", dict(status="failed"))
    result = inventory_experiments(library, root)
    assert result["files"] == 2 and result["directories"] == 1
    before = library.summary()["shared_records"]
    archive_private_trial(library, key, folder)
    assert library.summary()["shared_records"] == before
    assert (folder / "raw.mp4").read_bytes() == b"test-media-only"


def test_cli_creates_private_imports_records_and_writes_reviewable_match(tmp_path, capsys):
    library, _ = seeded_library(tmp_path)
    context = tmp_path / "context.json"
    records = tmp_path / "records.json"
    output = tmp_path / "match.json"
    save(context, asdict(CONTEXT))
    save(records, [asdict(r) for r in private_records()])
    common = ["--database", str(library.path)]
    assert main(common + ["create-private", "--context", str(context)]) == 0
    key = json.loads(capsys.readouterr().out)["context_key"]
    assert main(common + ["add-experiments", "--context-key", key, "--records", str(records)]) == 0
    assert main(common + ["match", "--context-key", key, "--output", str(output)]) == 0
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == "matched" and report["validation"]["passed"]
    with pytest.raises(FileExistsError):
        main(common + ["match", "--context-key", key, "--output", str(output)])


def test_trial_private_route_rejects_unreviewed_geometry_and_extra_model_corrections(tmp_path):
    library, key = seeded_library(tmp_path)
    args = SimpleNamespace(controller="predictive-feedback", model_feedback=True, residual_model=None,
                           response_path=None, private_context=key, model_library=library.path,
                           width_um=50., depth_um=50.)
    with pytest.raises(ValueError, match="geometry differs"):
        load_private_trial_adapter(args, 2.)
    with pytest.raises(ValueError, match="50/20"):
        load_private_trial_adapter(args, 1.5)
    args.response_path="another-model.json"
    with pytest.raises(ValueError, match="without additional"):
        load_private_trial_adapter(args, 1.5)


def test_trial_loads_private_model_before_device_discovery(tmp_path):
    library, _ = seeded_library(tmp_path)
    context = replace(CONTEXT, chip_id="runner-chip")
    key = library.create_private(context)
    records = [experiment("runner-a", (60., 20.), before=(50., 20.)),
               experiment("runner-b", (50., 24.), before=(50., 20.)),
               experiment("runner-v", (55., 21.), before=(50., 20.), role="validation")]
    library.add_experiments([replace(r, chip_id=context.chip_id) for r in records], context_key=key)
    args = SimpleNamespace(controller="predictive-feedback", model_feedback=True, residual_model=None,
                           response_path=None, private_context=key, model_library=library.path,
                           width_um=50., depth_um=50.)
    adapter = load_private_trial_adapter(args, 1.5)
    assert adapter.supports((50., 20.))
    assert args.private_model_lineage["chip_id"] == context.chip_id
    assert args.private_measurement_domain == CONTEXT.measurement_domain


def test_archived_trial_domain_distinguishes_private_support_from_unrestricted_history():
    from backend.optimization.wide_range import FlowDomain
    domain = FlowDomain(20., 200., 5., 25., 225., 1.)
    flow = dict(experimental_domain=asdict(domain), q1_allowed_range_ul_min=[20., 200.],
                q2_allowed_range_ul_min=[5., 25.], max_step_ul_min=1., total_flow_max_ul_min=225.,
                historical_hull_limits_exploration=True, private_model_support_enforced=True)
    plan = dict(flow_plan=flow, private_model_library=dict(match_snapshot="test"))
    assert plan_experimental_domain(plan, "predictive-feedback") == domain
    plan.pop("private_model_library")
    with pytest.raises(ValueError, match="archived execution plan"):
        plan_experimental_domain(plan, "predictive-feedback")
