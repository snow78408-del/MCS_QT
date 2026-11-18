"""Compare frozen and current optical inference, export source-bound hard cases.

Inputs are an existing reviewed dataset of native channel views and a verified
YOLO bundle. This tool has no camera or pump interface and never installs models.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.default_recognition import load_yolo_bundle
from tools.audit_reviewed_recognition import aggregate, compare


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def frozen_module(path: Path, suffix: str):
    name = 'backend.vision._frozen_efficiency_' + suffix
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def difficult_reasons(audit: dict, *, tolerance: float = .1) -> list[str]:
    reasons = []
    if audit['missed']:
        reasons.append('missed_complete_object')
    if audit['extra']:
        reasons.append('extra_object')
    if any(abs(m['signed_relative_length_error']) > tolerance for m in audit['matches']):
        reasons.append('length_error_above_10_percent')
    return reasons


def gallery_panel(image: np.ndarray, row: dict, result: dict, path: Path) -> None:
    display = cv2.cvtColor(cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    height = max(64, 2 * image.shape[0])
    width = image.shape[1] * 2
    display = cv2.resize(display, (width, height), interpolation=cv2.INTER_NEAREST)
    panel = np.full((3 * (height + 26), width, 3), 245, np.uint8)
    # Keep an unmarked view alongside labels and predictions for endpoint review.
    for index, (label, pairs, color) in enumerate([
        ('Raw channel view', [], (0, 0, 0)),
        ('Existing reference (provenance in manifest)', row['references'], (180, 80, 0)),
        ('Current prediction (not ground truth)', result['intervals'], (0, 150, 240)),
    ]):
        start = index * (height + 26)
        shown = display.copy()
        for left, right in pairs:
            for x in (left, right):
                cv2.line(shown, (round(x * 2), 0), (round(x * 2), height - 1), color, 1)
        cv2.putText(panel, label, (4, start + 18), 0, .45, (0, 0, 0), 1)
        panel[start + 26:start + 26 + height] = shown
    if not cv2.imwrite(str(path), panel):
        raise OSError('Could not save hard-case panel')


def run(dataset: Path, bundle_path: Path, baseline_dir: Path, output: Path, *, repeats: int = 3) -> dict:
    if type(repeats) is not int or not 1 <= repeats <= 10:
        raise ValueError('One to ten paired timing repetitions required')
    rows = read(dataset)
    if not rows or len({r['study_id'] for r in rows}) != len(rows):
        raise ValueError('Distinct source-bound study IDs required')
    bundle = read(bundle_path)
    validation_ids = set(read(Path(bundle['validation']['path']))['validation_ids'])
    training = set(bundle['training']['train_source_sha256'])
    if training & {r['source_sha256'] for r in rows if r['study_id'] in validation_ids}:
        raise ValueError('Validation originals overlap training')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'hard_cases').mkdir()
    paths = [dataset, bundle_path, Path(__file__), baseline_dir / 'yolo_recognition.py',
             baseline_dir / 'model_review.py',
             Path(__file__).parents[1] / 'backend/vision/yolo_recognition.py',
             Path(__file__).parents[1] / 'backend/vision/model_review.py']
    bindings = {str(p.resolve()): sha(p) for p in paths}
    images = []
    for row in rows:
        original = Path(row['source'])
        if sha(original) != row['source_sha256']:
            raise ValueError('Original image changed: ' + str(original))
        native = Path(row['native_view'])
        image = np.load(native, allow_pickle=False)
        if image.ndim != 2 or min(image.shape) < 8 or not np.isfinite(image).all():
            raise ValueError('Finite native channel view required')
        bindings[str(original)] = row['source_sha256']
        bindings[str(native)] = sha(native)
        images.append(image)
    cv2.setNumThreads(1)
    current, sources = load_yolo_bundle(bundle_path)
    bindings.update(sources)
    frozen_review = frozen_module(baseline_dir / 'model_review.py', 'review')
    frozen_yolo = frozen_module(baseline_dir / 'yolo_recognition.py', 'yolo')
    components = bundle['components']
    old_classifier = frozen_review.DinoCandidateClassifier(
        components['dino_head']['path'], current.classifier.encoder, components['dino_backbone']['sha256'])
    baseline = frozen_yolo.YoloReviewedRecognition(
        current.yolo, current.cnn, old_classifier, parameters=current.parameters,
        flow_direction=current.metadata['flow_direction'], device=current.device,
        mlp=current.mlp, ridge=current.ridge)
    # No concurrent invocations of the shared mutable YOLO predictor.
    models = {'baseline': baseline, 'optimized': current}
    write(output / 'protocol.json', dict(bindings=bindings, bundle_parameters=current.parameters,
        rows=len(rows), timing_repetitions=repeats, timing_scope='historical development validation',
        hardware_operations=0, physical_accuracy_validated=False))
    timings = {key: [] for key in models}
    records, hard = [], []
    for model in models.values():
        prepared = model.prepare(images[0], ignored_ranges=rows[0].get('ignored_ranges', []))
        model.review_many([images[0]], [prepared], encoder_batch_size=32)
    for repeat in range(repeats):
        for i, (row, image) in enumerate(zip(rows, images)):
            validation = row['study_id'] in validation_ids
            if repeat and not validation:
                continue
            results = {}
            for key in (list(models) if (i + repeat) % 2 == 0 else list(models)[::-1]):
                model = models[key]
                started = time.perf_counter()
                prepared = model.prepare(image, ignored_ranges=row.get('ignored_ranges', []))
                prepared_at = time.perf_counter()
                result = model.review_many([image], [prepared], encoder_batch_size=32)[0]
                completed = time.perf_counter()
                results[key] = result
                if validation:
                    timings[key].append(dict(study_id=row['study_id'], repeat=repeat,
                        prepare_ms=(prepared_at-started)*1000, review_ms=(completed-prepared_at)*1000,
                        total_ms=(completed-started)*1000, model_calls=result['model_calls']))
            before, after = results['baseline'], results['optimized']
            if before['intervals'] != after['intervals'] or before['excluded'] != after['excluded']:
                write(output / 'decision_mismatch.json', dict(row=row, baseline=before, optimized=after))
                raise AssertionError('Optimized decisions changed: ' + row['study_id'])
            if repeat:
                continue
            audit = compare(after['intervals'], row['references'], image.shape[1], row.get('scoring_excluded_ranges', []))
            split = ('historical_development_validation' if validation else
                     'training' if row['source_sha256'] in training else 'unassigned')
            record = dict(study_id=row['study_id'], day=row['day'], q1=row.get('q1'),
                source=row['source'], source_sha256=row['source_sha256'], split=split,
                audit=audit, baseline=before, optimized=after)
            records.append(record)
            reasons = difficult_reasons(audit)
            if reasons:
                panel = output / 'hard_cases' / (row['study_id'] + '.png')
                gallery_panel(image, row, after, panel)
                hard.append(dict(row, split=split, reasons=reasons, panel=str(panel),
                    current_intervals=after['intervals'], review_status='requires_endpoint_review',
                    training_eligible=False, model_predictions_are_labels=False))
            if (i + 1) % 20 == 0:
                print(json.dumps(dict(stage='paired_inference', completed=i+1, total=len(rows))), flush=True)
    summary = {}
    for key, values in timings.items():
        summary[key] = {name + '_' + statistic: float(function([r[name] for r in values]))
            for name in ('prepare_ms', 'review_ms', 'total_ms')
            for statistic, function in [('median', np.median), ('p95', lambda x: np.percentile(x, 95))]}
        summary[key]['dino_encoder_crops'] = sum(r['model_calls']['dino_encoder_crops'] for r in values)
        summary[key]['dino_candidates'] = sum(r['model_calls']['dino_candidates'] for r in values)
    validation_records = [r for r in records if r['split'] == 'historical_development_validation']
    result = dict(completed=True, frames_compared=len(records), all_decisions_identical=True,
        validation=aggregate([r['audit'] for r in validation_records]), timing=summary,
        hard_case_frames=len(hard), hard_cases_by_split={s: sum(r['split'] == s for r in hard)
            for s in sorted({r['split'] for r in hard})}, hardware_operations=0,
        scope='Historical labels and timing only; no new chip or physical accuracy qualification')
    write(output / 'records.json', records)
    write(output / 'timings.json', timings)
    write(output / 'hard_case_review.json', hard)
    if any(sha(Path(p)) != expected for p, expected in bindings.items()):
        raise ValueError('Inference source or code changed during comparison')
    write(output / 'completion.json', result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--bundle', type=Path, required=True)
    parser.add_argument('--baseline-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run(args.dataset, args.bundle, args.baseline_dir, args.output, repeats=args.repeats)), flush=True)


if __name__ == '__main__':
    main()
