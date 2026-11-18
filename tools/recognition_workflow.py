"""Unified offline recognition plan/train/replay/assess/publish/rollback entry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.recognition_research import make_plan, replay, assess, read, digest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    plan = sub.add_parser('plan', help='Freeze whole-chip/day outer/inner splits')
    plan.add_argument('--manifest', type=Path, required=True)
    plan.add_argument('--output', type=Path, required=True)
    plan.add_argument('--group-key', default='chip_group')
    train = sub.add_parser('train', help='Train the existing model architecture on one outer fold')
    train.add_argument('--plan', type=Path, required=True)
    train.add_argument('--test-group', required=True)
    train.add_argument('--initialization', type=Path, required=True)
    train.add_argument('--output', type=Path, required=True)
    train.add_argument('--epochs', type=int, default=40)
    train.add_argument('--seed', type=int, default=20261119)
    run = sub.add_parser('replay', help='Actual offline inference; never connects hardware')
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--bundle', type=Path, required=True)
    run.add_argument('--test-group', required=True)
    run.add_argument('--output', type=Path, required=True)
    check = sub.add_parser('assess', help='Evaluate one exact bundle on independent groups')
    check.add_argument('--bundle', type=Path, required=True)
    check.add_argument('--replay', type=Path, nargs='+', required=True)
    check.add_argument('--output', type=Path, required=True)
    publish = sub.add_parser('publish', help='Explicitly install a passing optical candidate')
    publish.add_argument('--bundle', type=Path, required=True)
    publish.add_argument('--assessment', type=Path, required=True)
    sub.add_parser('rollback', help='Explicitly restore the verified previous registry')
    sub.add_parser('status', help='Read the current default without loading model weights')
    args = parser.parse_args(argv)
    if args.command == 'plan':
        result = make_plan(args.manifest, args.output, group_key=args.group_key)
        print(json.dumps(dict(plan=str(args.output), originals=len(result['rows']), groups=result['groups'])))
    elif args.command == 'train':
        from backend.vision.recognition_training import train
        train(args.plan, args.output, test_group=args.test_group, initialization=args.initialization, epochs=args.epochs, seed=args.seed)
        print(json.dumps(dict(candidate=str(args.output / 'bundle.json'), default_replaced=False)))
    elif args.command == 'replay':
        result = replay(args.plan, args.bundle, args.output, test_group=args.test_group)
        print(json.dumps(result['summary']))
    elif args.command == 'assess':
        result = assess(args.bundle, args.replay, args.output)
        print(json.dumps(dict(accepted=result['accepted'], failures=result['failures'])))
    elif args.command == 'publish':
        from backend.vision.recognition_release import publish
        print('Installed optical default:', publish(args.bundle, args.assessment))
    elif args.command == 'rollback':
        from backend.vision.recognition_release import rollback
        print('Restored optical default:', rollback())
    else:
        from backend.vision.default_recognition import default_registry_path
        path = default_registry_path()
        result = dict(registry=str(path), installed=path.exists())
        if path.exists():
            registry = read(path)
            result.update(registry=registry, bundle_hash_matches=digest(registry['bundle']) == registry['sha256'])
        print(json.dumps(result))


if __name__ == '__main__':
    main()
