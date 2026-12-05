"""Replay three YOLO scalings with frozen references, frozen weights and no hardware."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.vision.default_recognition import _sha, load_yolo_bundle
from backend.vision.recognition_scoring import aggregate
from tools.benchmark_chapter2_recognition import archive_frame, phase_regions, score_frame
from tools.benchmark_chapter2_route1_dino import create_cohorts

DATA = Path(r'E:\MCS_QT_Data')
ANALYSIS = DATA / 'analysis'
MODES = ('percentile_1_99', 'isotropic_percentile_1_99', 'isotropic_padded_1_99')


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def summaries(rows: list[dict]) -> dict:
    output = aggregate([row['score'] for row in rows])
    matches = [match for row in rows for match in row['score']['matches']]
    left, right = ([abs(match['prediction'][side] - match['reference'][side]) for match in matches] for side in (0, 1))
    return dict(output, phase_labels=dict(sum((Counter(row['labels']) for row in rows), Counter())),
                known_phase_false_frames=sum(row['bad'] > 0 for row in rows),
                phase_reference_frames=dict(sum((Counter(row['phase_reference_counts']) for row in rows), Counter())),
                median_ms=float(np.median([row['elapsed_ms'] for row in rows])),
                p95_ms=float(np.percentile([row['elapsed_ms'] for row in rows], 95)),
                missed_rate=output['missed'] / output['reference_count'] if output['reference_count'] else None,
                left_error_p95_px=float(np.percentile(left, 95)) if left else None,
                right_error_p95_px=float(np.percentile(right, 95)) if right else None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--registry', type=Path, default=DATA / 'recognition/default.json')
    args = parser.parse_args()
    if args.output.resolve().parent != ANALYSIS.resolve():
        raise ValueError('A new independent analysis directory is required')
    args.output.mkdir(exist_ok=False)
    os.environ.update(YOLO_CONFIG_DIR=str(args.output / 'yolo_runtime'), YOLO_AUTOINSTALL='false',
                      YOLO_OFFLINE='true', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import torch

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    registry = read(args.registry)
    bundle = Path(registry['bundle'])
    if _sha(bundle) != registry['sha256']:
        raise ValueError('Default bundle hash mismatch')
    base, hashes = load_yolo_bundle(bundle)
    archive = ANALYSIS / 'droplet_all_history_joint_20261127'
    pilot = ANALYSIS / 'chapter2_raw_review_20261202/frozen_labels.json'
    bootstrap = ANALYSIS / 'chapter2_dino_neck_20261202/bootstrap_frozen_labels.json'
    extra = ANALYSIS / 'chapter2_ablation_extra_originals_20261202/frozen_labels.json'
    nov10 = ANALYSIS / 'chapter2_expanded_chip_inputs_20261202/nov10_frozen_labels.json'
    freezes = ((pilot, 'reference_freeze.json', 'frozen_labels_sha256'),
               (bootstrap, 'bootstrap_reference_freeze.json', 'references_sha256'),
               (extra, 'reference_freeze.json', 'frozen_labels_sha256'),
               (nov10, 'nov10_reference_freeze.json', 'frozen_labels_sha256'))
    for path, receipt, key in freezes:
        if _sha(path) != read(path.with_name(receipt))[key]:
            raise ValueError(f'Reference changed: {path}')
    groups = {chip: (flow, list(rows)) for chip, (flow, _, rows) in create_cohorts(archive, pilot, bootstrap).items()}
    for row in [*read(extra), *read(nov10)]:
        flow, rows = groups.setdefault(row['chip_group'], (row['flow_direction'], []))
        if flow != row['flow_direction']:
            raise ValueError('Inconsistent flow direction')
        rows.append(row)
    model = {mode: base.new_session() for mode in MODES}
    for mode, session in model.items():
        session.parameters['preprocess_mode'] = mode
    records = {}
    report = {}
    for chip, (flow, rows) in groups.items():
        rows = list({row['source_sha256']: row for row in rows}.values())
        if not rows:
            continue
        for session in model.values():
            session.metadata['flow_direction'] = flow
        for session in model.values():
            gray = archive_frame(rows[0])
            session.review(gray, session.prepare(gray, ignored_ranges=rows[0]['ignored_ranges']))
        arms = {mode: [] for mode in MODES}
        for index, row in enumerate(rows):
            gray = archive_frame(row)
            order = MODES[index % len(MODES):] + MODES[:index % len(MODES)]
            for mode in order:
                session = model[mode]
                start = perf_counter()
                prepared = session.prepare(gray, ignored_ranges=row['ignored_ranges'])
                result = session.review(gray, prepared)
                elapsed_ms = (perf_counter() - start) * 1000
                score = score_frame(row, gray.shape[1], result['intervals'], None, prefer_cardinality=True)
                arms[mode].append(dict(id=row['id'], source=str(row['source']), source_sha256=row['source_sha256'],
                                       span_px=gray.shape[0] - 1, elapsed_ms=elapsed_ms,
                                       phase_reference_counts=dict(Counter(label for _, _, label in phase_regions(row))),
                                       **score))
        records[chip] = arms
        report[chip] = {mode: summaries(items) for mode, items in arms.items()}
        print(chip, len(rows), flush=True)
    inputs = (args.registry, pilot, bootstrap, extra, nov10, archive / 'known.json',
              archive / 'genuine_new_source/frozen_labels.json')
    combined = {mode: summaries([row for arms in records.values() for row in arms[mode]]) for mode in MODES}
    output = dict(use_scope='retrospective archive; chip-level weight novelty not asserted', model_sha256=hashes,
                  data_sha256={str(path): _sha(path) for path in inputs},
                  code_sha256={str(path.relative_to(ROOT)): _sha(path) for path in (Path(__file__),
                               ROOT / 'backend/vision/yolo_recognition.py', ROOT / 'backend/vision/recognition_preprocess.py',
                               ROOT / 'tools/benchmark_chapter2_recognition.py')}, device=base.device,
                  hardware_operations=0, physical_diameter_validated=False, combined=combined, per_chip=report)
    for name, data in (('summary.json', output), ('frames.json', records)):
        with (args.output / name).open('x', encoding='utf-8') as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
