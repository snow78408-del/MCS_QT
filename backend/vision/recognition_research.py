"""One offline source/group plan, replay format and optical-release assessment."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

from .recognition_observation import observation_summary
from .review_coordinates import bounded_channel_view


def digest(path: str | Path) -> str:
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def read(path: str | Path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path: str | Path, value) -> None:
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def implementation_sources() -> dict[str, str]:
    root = Path(__file__).parent
    names = ('recognition_research.py', 'recognition_scoring.py', 'recognition_observation.py',
             'model_bundle.py', 'model_review.py', 'default_recognition.py', 'yolo_recognition.py',
             'recognition_preprocess.py', 'review_coordinates.py', 'learned_phase.py', 'reference_endpoints.py',
             'object_size_review.py', 'calibrated_recognition.py')
    return {str(root / name): digest(root / name) for name in names}


def load_view(row: dict) -> np.ndarray:
    import cv2
    source = Path(row['source'])
    if digest(source) != row['source_sha256']:
        raise ValueError('Research original changed: ' + str(source))
    gray = np.load(source, allow_pickle=False) if source.suffix.lower() == '.npy' else cv2.imread(str(source), 0)
    if gray is None or gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all():
        raise ValueError('Finite grayscale original required')
    return bounded_channel_view(gray, row['walls'])[0] if row.get('walls') else gray


def make_plan(manifest: Path, output: Path, *, group_key: str = 'chip_group') -> dict:
    """Freeze whole-group outer/inner splits, keeping original label semantics."""
    source_rows = read(manifest)
    if not isinstance(source_rows, list) or not source_rows:
        raise ValueError('Nonempty source manifest required')
    rows, seen = [], set()
    for index, row in enumerate(source_rows):
        row = dict(row)
        group = row.get(group_key)
        if not isinstance(group, str) or not group.strip():
            raise ValueError('Every original requires an explicit chip/day group')
        if group != group.strip():
            raise ValueError('Chip/day groups cannot contain leading or trailing whitespace')
        source = Path(row['source'])
        if not source.is_absolute():
            source = (manifest.parent / source).resolve()
        row['source'] = str(source)
        gray = load_view(row)
        identity = row['source_sha256']
        if identity in seen:
            raise ValueError('One original cannot occupy multiple research rows or groups')
        seen.add(identity)
        refs = row.get('references')
        if refs is not None:
            _validate_pairs(refs, gray.shape[1], complete=True)
            for a, b in refs:
                if any(min(b, d) > max(a, c) for c, d in row.get('scoring_excluded_ranges', [])):
                    raise ValueError('Reference overlaps the declared scoring exclusion')
        for name in ('ignored_ranges', 'scoring_excluded_ranges'):
            _validate_pairs(row.get(name, []), gray.shape[1], complete=False)
        weight = row.get('reference_weight', 1.)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError('Reference weights must be finite and in (0, 1]')
        row.update(research_id=f'R{index:05d}', research_group=group, view_shape=list(gray.shape),
                   source_view_sha256=hashlib.sha256(gray.tobytes()).hexdigest())
        rows.append(row)
    groups = sorted({r['research_group'] for r in rows})
    if len(groups) < 3:
        raise ValueError('At least three whole groups are required for outer/inner/train isolation')
    folds = []
    for index, group in enumerate(groups):
        inner = groups[(index + 1) % len(groups)]
        folds.append(dict(test_group=group, validation_group=inner,
            train_ids=[r['research_id'] for r in rows if r['research_group'] not in {group, inner}],
            validation_ids=[r['research_id'] for r in rows if r['research_group'] == inner],
            test_ids=[r['research_id'] for r in rows if r['research_group'] == group]))
    plan = dict(schema='recognition-research-plan-v1', manifest=str(manifest.resolve()), manifest_sha256=digest(manifest),
                group_key=group_key, rows=rows, groups=groups, folds=folds, control_authorized=False)
    write(output, plan)
    return plan


def checked_plan(path: Path) -> dict:
    plan = read(path)
    if plan.get('schema') != 'recognition-research-plan-v1' or digest(plan['manifest']) != plan['manifest_sha256']:
        raise ValueError('Research plan or original manifest changed')
    rows = plan['rows']
    original_rows = read(plan['manifest'])
    if len(original_rows) != len(rows):
        raise ValueError('Planned originals differ from their source manifest')
    derived = {'research_id', 'research_group', 'view_shape', 'source_view_sha256'}
    for index, (original, row) in enumerate(zip(original_rows, rows)):
        expected = dict(original)
        source = Path(expected['source'])
        expected['source'] = str(source if source.is_absolute() else (Path(plan['manifest']).parent / source).resolve())
        if (set(row) != set(expected) | derived or any(row[k] != v for k, v in expected.items())
                or row['research_id'] != f'R{index:05d}' or row['research_group'] != original[plan['group_key']]):
            raise ValueError('Planned annotations or source groups changed')
    ids = {r['research_id'] for r in rows}
    if len(ids) != len(rows) or len({r['source_sha256'] for r in rows}) != len(rows):
        raise ValueError('Distinct source rows required')
    lookup = {r['research_id']: r for r in rows}
    for f in plan['folds']:
        sets = [set(f[k]) for k in ('train_ids', 'validation_ids', 'test_ids')]
        if set.union(*sets) != ids or any(a & b for i, a in enumerate(sets) for b in sets[i + 1:]):
            raise ValueError('Every original must belong to exactly one role per fold')
        groups = [{lookup[i]['research_group'] for i in s} for s in sets]
        if any(a & b for i, a in enumerate(groups) for b in groups[i + 1:]):
            raise ValueError('Whole chip/day groups cannot cross training, validation and test')
        if groups[1] != {f['validation_group']} or groups[2] != {f['test_group']}:
            raise ValueError('Fold group declarations differ from their originals')
    return plan


def replay(plan_path: Path, bundle: Path, output: Path, *, test_group: str,
           loader: Callable | None = None) -> dict:
    """Use the same model API as the live worker; import no hardware adapters."""
    from .model_bundle import load_reviewed_bundle
    from .recognition_scoring import compare, aggregate
    plan = checked_plan(plan_path)
    fold = next((f for f in plan['folds'] if f['test_group'] == test_group), None)
    if fold is None:
        raise ValueError('Unknown whole-group fold')
    output.mkdir(parents=True, exist_ok=False)
    metadata = read(bundle)
    implementation = implementation_sources()
    model, sources = (loader or load_reviewed_bundle)(bundle)
    records = []
    for row in plan['rows']:
        if row['research_id'] not in fold['test_ids']:
            continue
        gray = load_view(row)
        if hashlib.sha256(gray.tobytes()).hexdigest() != row['source_view_sha256']:
            raise ValueError('Research measurement view changed')
        result = model.predict(gray, ignored_ranges=row.get('ignored_ranges', []))
        _validate_pairs(result['intervals'], gray.shape[1], complete=False)
        record = dict(research_id=row['research_id'], source_sha256=row['source_sha256'], group=test_group,
                      observation=observation_summary(result), model_result=result)
        if row.get('references') is not None:
            record['metrics'] = compare(result['intervals'], row['references'], gray.shape[1], row.get('scoring_excluded_ranges', []))
        records.append(record)
    train_groups = metadata.get('training', {}).get('group_ids')
    selection_groups = metadata.get('training', {}).get('selection_group_ids')
    lineage = (isinstance(train_groups, list) and len(set(train_groups)) >= 2 and test_group not in train_groups
               and isinstance(selection_groups, list) and test_group not in selection_groups)
    source_map = {str(p): h for p, h in sources.items()}
    source_map[str(bundle.resolve())] = digest(bundle)
    if any(digest(p) != h for p, h in source_map.items()):
        raise ValueError('Model sources changed during replay')
    result = dict(schema='recognition-replay-v1', plan_path=str(plan_path.resolve()), plan_sha256=digest(plan_path),
        bundle_path=str(bundle.resolve()), bundle_sha256=digest(bundle), model_sources=source_map,
        test_group=test_group, lineage_excludes_test_group=lineage, records=records,
        summary=aggregate([r['metrics'] for r in records if 'metrics' in r]),
        model_core_only=True, implementation_sha256=implementation,
        physical_size_accepted=False, control_authorized=False)
    if implementation_sources() != implementation:
        raise ValueError('Recognition implementation changed during replay')
    write(output / 'replay.json', result)
    return result


@dataclass(frozen=True)
class ReleasePolicy:
    minimum_groups: int = 3
    minimum_frames_per_group: int = 10
    minimum_objects_per_group: int = 20
    minimum_precision: float = .98
    minimum_recall: float = .90
    minimum_measurement_precision: float = .90
    maximum_p95_length_error: float = .10

    def __post_init__(self):
        for name in ('minimum_groups', 'minimum_frames_per_group', 'minimum_objects_per_group'):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError('Positive integer evidence counts required')
        for name in ('minimum_precision', 'minimum_recall', 'minimum_measurement_precision', 'maximum_p95_length_error'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError('Finite optical qualification thresholds in (0, 1] required')


def assess(bundle: Path, replays: list[Path], output: Path, *, policy: ReleasePolicy | None = None) -> dict:
    """Qualify one exact bundle on groups its components did not train on.

    Recipe cross-validation with different bundles cannot release an all-data
    final model. This deliberately requires additional independent evidence.
    """
    from .default_recognition import bundle_sources
    from .recognition_scoring import aggregate
    policy = policy or ReleasePolicy()
    metadata, sources = bundle_sources(bundle)
    groups, failures, hashes, originals, all_scores = {}, [], {}, set(), []
    for path in replays:
        evidence = read(path)
        if evidence.get('schema') != 'recognition-replay-v1' or evidence['bundle_sha256'] != digest(bundle):
            raise ValueError('Release evidence must bind the exact candidate bundle')
        if evidence.get('model_core_only') is not True or evidence.get('control_authorized') is not False:
            raise ValueError('Explicit optical-only replay evidence required')
        if evidence.get('implementation_sha256') != implementation_sources():
            raise ValueError('Recognition implementation changed after evidence was captured')
        if any(digest(p) != h for p, h in evidence['model_sources'].items()):
            raise ValueError('Replayed model sources changed')
        plan_path = Path(evidence['plan_path'])
        if digest(plan_path) != evidence['plan_sha256']:
            raise ValueError('Release source plan changed')
        plan = checked_plan(plan_path)
        rows = {r['research_id']: r for r in plan['rows']}
        group = evidence['test_group']
        if group in groups:
            raise ValueError('A chip/day group cannot be counted twice')
        expected = {r['research_id'] for r in plan['rows'] if r['research_group'] == group}
        if {r['research_id'] for r in evidence['records']} != expected:
            raise ValueError('Release evidence omitted originals from its test group')
        scores = []
        for item in evidence['records']:
            row = rows[item['research_id']]
            if row['source_sha256'] in originals:
                raise ValueError('Repeated originals cannot increase release evidence')
            originals.add(row['source_sha256'])
            if row.get('pump_status') != 'verified_post_replacement':
                failures.append(f'{group}: pump provenance unverified')
            if row.get('references') is None:
                continue
            if row.get('reference_kind') != 'reviewed_exact_endpoints' or row.get('annotation_exhaustive') is not True:
                failures.append(f'{group}: exact exhaustive optical references unverified')
            gray = load_view(row)
            from .recognition_scoring import compare
            scores.append(compare(item['model_result']['intervals'], row['references'], gray.shape[1], row.get('scoring_excluded_ranges', [])))
        m = aggregate(scores)
        all_scores.extend(scores)
        groups[group] = m
        if not evidence.get('lineage_excludes_test_group'):
            failures.append(f'{group}: task-training lineage not isolated')
        declared = metadata.get('training', {}).get('group_ids')
        if not isinstance(declared, list) or len(set(declared)) < 2 or group in declared:
            failures.append(f'{group}: candidate training groups absent or overlapping')
        selected = metadata.get('training', {}).get('selection_group_ids')
        if not isinstance(selected, list) or group in selected:
            failures.append(f'{group}: checkpoint/threshold selection groups absent or overlapping')
        for key, limit in [('frames', policy.minimum_frames_per_group), ('reference_count', policy.minimum_objects_per_group)]:
            if m[key] < limit:
                failures.append(f'{group}: insufficient {key}')
        for key, limit in [('precision', policy.minimum_precision), ('recall', policy.minimum_recall),
                           ('measurement_precision', policy.minimum_measurement_precision)]:
            if m[key] is None or m[key] < limit:
                failures.append(f'{group}: {key} below requirement')
        if m['p95_absolute_relative_length_error'] is None or m['p95_absolute_relative_length_error'] > policy.maximum_p95_length_error:
            failures.append(f'{group}: length error exceeds requirement')
        hashes[str(path.resolve())] = digest(path)
    if len(groups) < policy.minimum_groups:
        failures.append('insufficient independent chip/day groups')
    report = dict(schema='recognition-release-assessment-v1', bundle=str(bundle.resolve()), bundle_sha256=digest(bundle),
        model_sources=sources, evidence_sha256=hashes, policy=asdict(policy), groups=groups,
        accepted=not failures, failures=sorted(set(failures)),
        selection=dict(config=metadata.get('parameters'), summary=aggregate(all_scores)),
        physical_size_accepted=False, control_authorized=False)
    write(output, report)
    return report


def _validate_pairs(pairs, width: int, *, complete: bool) -> None:
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError('Axial intervals require two endpoints')
        a, b = map(float, pair)
        if not math.isfinite(a) or not math.isfinite(b) or not (0 < a < b < width - 1 if complete else 0 <= a < b < width):
            raise ValueError('Finite in-image axial intervals required')
