"""Manage shared response families and chip-private experiments; never opens devices."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.pid_control.model_library import ChipContext, ModelLibrary, ResponseExperiment, match_models, suggest_probes
from backend.pid_control.model_library.bridge import prepare_private_adapter, promote_private_model
from backend.pid_control.model_library.importers import (
    archive_private_trial, import_audited_history, inventory_experiments, read_json,
)


def write_new(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("summary")
    sub.add_parser("list-private")
    sub.add_parser("catalog")
    inventory = sub.add_parser("inventory")
    inventory.add_argument("--root", type=Path, required=True)
    audited = sub.add_parser("import-audited")
    audited.add_argument("--audit", type=Path, required=True)
    audited.add_argument("--output", type=Path)
    evaluate = sub.add_parser("evaluate-forward")
    evaluate.add_argument("--output", type=Path, required=True)
    daily = sub.add_parser("group-daily-chips")
    daily.add_argument("--evidence", required=True)
    daily.add_argument("--reported-on", required=True)
    daily.add_argument("--exceptions", type=Path)
    daily.add_argument("--output", type=Path, required=True)
    create = sub.add_parser("create-private")
    create.add_argument("--context", type=Path, required=True)
    ingest = sub.add_parser("add-experiments")
    ingest.add_argument("--context-key", required=True)
    ingest.add_argument("--records", type=Path, required=True)
    for action in ("match", "export", "promote", "probes", "archive-trial"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--context-key", required=True)
        if action in {"match", "export", "probes"}:
            cmd.add_argument("--output", type=Path, required=True)
        if action == "probes":
            cmd.add_argument("--nodes", type=Path, required=True)
            cmd.add_argument("--q-before", nargs=2, type=float, required=True)
        if action == "archive-trial":
            cmd.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args(argv)
    library = ModelLibrary(args.database)
    if args.action == "summary":
        result = library.summary()
    elif args.action == "list-private":
        result = dict(private_contexts=library.contexts())
    elif args.action == "catalog":
        result = dict(models=[dict(version=m.version, parent_version=m.parent_version, family=m.family,
                                   measurement_domain=m.measurement_domain, conditions=m.conditions,
                                   training_records=len(m.training_ids), training_chips=m.training_chips,
                                   tau_s=m.tau_s, delay_s=m.delay_s, control_authorized=False)
                              for m in library.models()])
    elif args.action == "inventory":
        result = inventory_experiments(library, args.root)
    elif args.action == "import-audited":
        result = import_audited_history(library, args.audit)
        if args.output:
            write_new(args.output, result)
    elif args.action == "evaluate-forward":
        from backend.pid_control.model_library.evaluation import evaluate_forward_dates
        result = evaluate_forward_dates(library.experiments())
        write_new(args.output, result)
    elif args.action == "group-daily-chips":
        from backend.pid_control.model_library.daily_identity import DailyChipPolicy, build_daily_grouping, evaluate_daily_groups
        if args.output.exists():
            raise FileExistsError(args.output)
        records = library.experiments()
        policy = DailyChipPolicy(args.evidence, args.reported_on, read_json(args.exceptions) if args.exceptions else {})
        grouping = build_daily_grouping(records, policy)
        evaluation = evaluate_daily_groups(records, grouping)
        archive_id = library.archive(grouping)
        result = dict(grouping=grouping, evaluation=evaluation, archive_id=archive_id)
        write_new(args.output, result)
    elif args.action == "create-private":
        data = read_json(args.context)
        if data.get("geometry") is not None:
            data["geometry"] = tuple(data["geometry"])
        result = dict(context_key=library.create_private(ChipContext(**data)))
    elif args.action == "add-experiments":
        records = [ResponseExperiment.from_mapping(r) for r in read_json(args.records)]
        library.add_experiments(records, context_key=args.context_key)
        result = dict(added=len(records), context_key=args.context_key)
    elif args.action == "archive-trial":
        result = dict(archive=archive_private_trial(library, args.context_key, args.directory))
    elif args.action == "promote":
        result = dict(shared_version=promote_private_model(library, args.context_key))
    elif args.action == "export":
        adapter, context, report = prepare_private_adapter(library, args.context_key)
        result = dict(schema="private-response-candidate-v1", context=asdict(context),
                      model=asdict(adapter.source_model), private_support_points=adapter.private_points.tolist(),
                      lineage=adapter.library_lineage, match=report,
                      control_authorized=False, formal_mpc_qualified=False)
        write_new(args.output, result)
    else:
        context = library.context(args.context_key)
        models = library.models()
        report = match_models(models, context, library.experiments(args.context_key))
        snapshot = library.save_snapshot(args.context_key, report)
        result = dict(report, snapshot=snapshot)
        if args.action == "probes":
            result["probes"] = suggest_probes(models, report, tuple(args.q_before),
                                               [tuple(q) for q in read_json(args.nodes)])
        write_new(args.output, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
