"""Explicit assessed model publication and validated registry rollback, offline."""
from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from ..runtime_paths import ensure_user_subdir
from .default_recognition import bundle_sources, register_default_bundle, default_registry_path
from .recognition_research import ReleasePolicy, assess, digest, read, write


def publish(bundle: Path, assessment: Path) -> Path:
    """Recompute evidence before making one exact optical candidate the default."""
    report = read(assessment)
    if report.get('schema') != 'recognition-release-assessment-v1' or report.get('accepted') is not True:
        raise ValueError('Passing cross-chip optical assessment required')
    if report['bundle_sha256'] != digest(bundle):
        raise ValueError('Assessed model bundle changed')
    requested = ReleasePolicy(**report['policy'])
    baseline = ReleasePolicy()
    for name, value in asdict(baseline).items():
        actual = getattr(requested, name)
        if (actual > value if name == 'maximum_p95_length_error' else actual < value):
            raise ValueError('Publication cannot weaken the standard optical requirements')
    for path, expected in report['evidence_sha256'].items():
        if digest(path) != expected:
            raise ValueError('Optical release evidence changed')
    # A copied accepted=True flag cannot bypass the measurements and lineage.
    directory = ensure_user_subdir('recognition/release_checks')
    check_path = directory / (digest(assessment) + '.json')
    fresh = assess(bundle, [Path(p) for p in report['evidence_sha256']], check_path,
                   policy=requested)
    if not fresh['accepted']:
        raise ValueError('Release reassessment failed: ' + '; '.join(fresh['failures']))
    metadata, _ = bundle_sources(bundle)
    # Publish a new immutable bundle pointing to the assessment rather than
    # editing the research bundle and invalidating its original evidence hash.
    release_dir = ensure_user_subdir('recognition/releases')
    path = release_dir / (digest(assessment) + '.bundle.json')
    metadata['validation'] = dict(completed=True, path=str(assessment.resolve()), sha256=digest(assessment),
        scope='cross-chip optical only; independent physical/control acceptance required')
    backbone = metadata['components']['dino_backbone']
    backbone['auxiliary_sha256'] = {name: digest(Path(backbone['path']) / name)
        for name in ('config.json', 'preprocessor_config.json') if (Path(backbone['path']) / name).is_file()}
    # Loader-compatible optical error evidence is supplied by assessment below.
    write(path, metadata)
    return register_default_bundle(path)


def rollback() -> Path:
    """Switch only the registry; verify the previous bundle and component hashes."""
    current = default_registry_path()
    previous = current.parent / 'default.previous.json'
    saved = read(previous)
    if saved.get('schema') != 'default-reviewed-recognition-v1' or digest(saved['bundle']) != saved['sha256']:
        raise ValueError('Previous default registry or bundle changed')
    bundle_sources(Path(saved['bundle']))
    old = current.read_bytes() if current.exists() else None
    temporary = current.with_name('default.rollback.pending.json')
    temporary.write_bytes(previous.read_bytes())
    os.replace(temporary, current)
    if old is not None:
        previous.write_bytes(old)
    return current
