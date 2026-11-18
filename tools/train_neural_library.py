"""Train a non-authorizing neural prior from registered independent-chip manifests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.pid_control.model_library.models import digest
from backend.pid_control.model_library.neural_prior import MetaSettings, train_neural_prior
from backend.pid_control.model_library.research_tasks import assert_task_holdout, evaluate_meta_adaptation, read_task_manifest
from tools.benchmark_library_architecture import write_new
from tools.benchmark_six_directions import freeze_sources, research_sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--test-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--iterations", type=int, default=240)
    args = parser.parse_args(argv)
    settings = MetaSettings(iterations=args.iterations)
    training, testing = read_task_manifest(args.train_manifest), read_task_manifest(args.test_manifest)
    assert_task_holdout(training, testing)
    if any(len(t.labels) < 10 for t in testing):
        raise ValueError("held-out chip tasks need eight adaptation and at least two query sessions")
    hashes = research_sources()
    args.output.mkdir(parents=True, exist_ok=False)
    freeze_sources(args.output, hashes)
    train_data = json.loads(args.train_manifest.read_text(encoding="utf-8"))
    test_data = json.loads(args.test_manifest.read_text(encoding="utf-8"))
    write_new(args.output / "protocol.json", dict(source_sha256=hashes, train_hash=digest(train_data),
        test_hash=digest(test_data), train_data=train_data, test_data=test_data,
        training_chips=sorted({t.chip_id for t in training}), testing_chips=sorted({t.chip_id for t in testing}),
        iterations=settings.iterations, hardware_requested=False, control_authorized=False))
    import torch
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        model, log = train_neural_prior(training, settings)
        model.save(args.output / "neural_prior.json")
        write_new(args.output / "training.json", log)
        write_new(args.output / "evaluation.json", evaluate_meta_adaptation(model, training, testing))
    finally:
        torch.set_num_threads(old_threads)
    if (research_sources() != hashes or digest(json.loads(args.train_manifest.read_text(encoding="utf-8"))) != digest(train_data)
            or digest(json.loads(args.test_manifest.read_text(encoding="utf-8"))) != digest(test_data)):
        raise ValueError("research source or input manifests changed; completion withheld")
    write_new(args.output / "completion.json", dict(source_unchanged=True, input_manifests_unchanged=True,
                                                    real_control_authorized=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
