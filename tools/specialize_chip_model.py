"""Train shared frameworks, specialize a chip, validate, and propose MPC offline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.chip_specialization import (
    propose_mpc, specialize_chip, train_shared_framework, validate_chip,
    verify_model_version, verify_sequence_sources,
)
from backend.pid_control.model_library.trajectory_learning import RecordedSequence
from backend.pid_control.model_library.framework_evolution import evolve_from_sources
from backend.pid_control.model_library import differentiated_dynamics as dd
from backend.pid_control.model_library.paired_mpc import compare
from backend.orchestrator.private_chip import PrivateChipWorkflow


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sequences(path, domain=None, quality=None):
    rows = [RecordedSequence(**s) for s in read(path)["sequences"]]
    if domain is not None:
        rows = [s for s in rows if s.measurement_domain == domain and s.quality_scope == quality]
    verify_sequence_sources(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--sequences", type=Path, required=True)
    train.add_argument("--domain", required=True)
    train.add_argument("--quality", default="registered_candidate")
    train.add_argument("--family", choices=("absolute-v2", "relative-v1"), default="absolute-v2")
    adapt = sub.add_parser("adapt")
    adapt.add_argument("--shared", type=Path, required=True)
    adapt.add_argument("--calibration", type=Path, required=True)
    adapt.add_argument("--through", type=float, default=300.)
    evolve = sub.add_parser("evolve")
    evolve.add_argument("--shared", type=Path, required=True)
    evolve.add_argument("--training", type=Path, required=True)
    evolve.add_argument("--private", type=Path, required=True)
    evolve.add_argument("--reserve-validation", nargs="*", default=[])
    validate = sub.add_parser("validate")
    validate.add_argument("--model", type=Path, required=True)
    validate.add_argument("--captures", type=Path, required=True)
    mpc = sub.add_parser("mpc")
    mpc.add_argument("--model", type=Path, required=True)
    mpc.add_argument("--validation", type=Path, required=True)
    mpc.add_argument("--context", type=Path, required=True)
    paired = sub.add_parser("compare-mpc", help="Compare private-only and public-structure MPC with identical private captures")
    paired.add_argument("--shared", type=Path, required=True)
    paired.add_argument("--calibration", type=Path, required=True)
    paired.add_argument("--validation", type=Path, required=True)
    paired.add_argument("--through", type=float, default=300.)
    paired.add_argument("--context", type=Path, help="Optional matched MPC proposal context including a fixed horizon_steps")
    prepare = sub.add_parser("prepare-control", help="Match reviewed chip captures and prepare automatic experimental MPC")
    prepare.add_argument("--context-key", required=True)
    prepare.add_argument("--campaign", type=Path, required=True)
    prepare.add_argument("--database", type=Path)
    prepare.add_argument("--preparation", type=Path)
    prepare.add_argument("--start-flows", type=float, nargs=2, metavar=("Q1", "Q2"))
    for command in (train, adapt, evolve, validate, mpc, paired, prepare):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("immutable output already exists")
    if args.command == "prepare-control":
        if args.preparation and (args.preparation == args.output or args.preparation.exists()):
            raise ValueError("provide distinct new report and preparation paths")
        workflow = PrivateChipWorkflow(args.database)
        workflow.select(args.context_key)
        result = workflow.import_dynamic_campaign(args.campaign)
        if args.preparation and result['status']['stage'] == 'model_ready_for_experimental_preflight':
            args.preparation.parent.mkdir(parents=True, exist_ok=True)
            ready = workflow.export_preparation(args.preparation, args.start_flows)
            result['preparation_file'] = ready['path']
        elif args.preparation:
            result['preparation_file'] = None
        result['passed'] = result['report']['validation']['passed']
    elif args.command == "train":
        trainer = dd.train_framework if args.family == "absolute-v2" else train_shared_framework
        result = trainer(sequences(args.sequences, args.domain, args.quality))
    elif args.command == "adapt":
        shared = read(args.shared)
        specializer = dd.specialize if shared.get("schema") == dd.SHARED_SCHEMA else specialize_chip
        calibration = sequences(args.calibration)
        if shared.get('schema') == dd.SHARED_SCHEMA:
            shared = dd.structural_transfer(shared,calibration[0].measurement_domain,calibration[0].quality_scope)
        result = specializer(shared, calibration, through_s=args.through)
    elif args.command == "compare-mpc":
        result = compare(read(args.shared), sequences(args.calibration), sequences(args.validation),
                         through_s=args.through, control=read(args.context) if args.context else None)
    elif args.command == "evolve":
        feedback_path = args.output.with_suffix(".feedback.json")
        if feedback_path.exists():
            raise ValueError("feedback receipt already exists")
        evolution = evolve_from_sources(read(args.shared), sequences(args.training), sequences(args.private),
                                        reserved_validation_sessions=tuple(args.reserve_validation))
        result = evolution["framework"]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with feedback_path.open("x", encoding="utf-8") as stream:
            json.dump(evolution["feedback"], stream, ensure_ascii=False, indent=2, allow_nan=False)
    else:
        model = read(args.model)
        v2 = model.get("schema") == dd.PRIVATE_SCHEMA
        verify_model_version(model, dd.PRIVATE_SCHEMA if v2 else "specialized-chip-dynamic-model-v1")
        if args.command == "validate":
            result = (dd.validate if v2 else validate_chip)(model, sequences(args.captures))
        else:
            context = read(args.context)
            history = RecordedSequence(**context.pop("history"))
            verify_sequence_sources([history])
            result = (dd.propose if v2 else propose_mpc)(model, read(args.validation), history, **context)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps(dict(output=str(args.output), schema=result.get("schema"),
                          version=result.get("version"), passed=result.get("passed"), hardware_operations=0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
