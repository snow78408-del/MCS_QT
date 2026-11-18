"""Freeze small source files before an offline study and verify them at completion."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(output: Path, paths: list[Path]) -> dict:
    repo=Path(__file__).resolve().parents[1]
    bindings={str(path.resolve()):fingerprint(path) for path in paths}
    for path in paths:
        try:
            relative=path.resolve().relative_to(repo)
        except ValueError:
            relative=Path('inputs')/(fingerprint(path)[:12]+'_'+path.name)
        target=output/'frozen_source'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream:
            stream.write(path.read_bytes())
    result=dict(source_sha256=bindings,hardware_operations=0)
    with (output/'protocol.json').open('x',encoding='utf-8') as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2)
    return result


def verify(protocol: dict) -> None:
    if any(fingerprint(Path(path))!=expected for path,expected in protocol['source_sha256'].items()):
        raise ValueError('Offline study code or input changed; completion withheld')


def control_sources() -> list[Path]:
    repo=Path(__file__).resolve().parents[1]
    return [repo/path for path in (
        'backend/pid_control/model_library/steady_specialization.py',
        'backend/pid_control/model_library/online_steady.py',
        'backend/pid_control/model_library/neural_prior.py',
        'backend/pid_control/model_library/models.py',
        'backend/pid_control/historical_adapter.py',
        'backend/optimization/interior_workpoint.py',
        'backend/pump_hardware/invariants.py',
        'backend/pid_control/model_library/storage.py',
        'backend/orchestrator/private_chip.py',
        'tools/offline_provenance.py',
    )]
