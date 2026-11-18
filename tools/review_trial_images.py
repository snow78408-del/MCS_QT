"""Offline continuous saved-frame replay with archived detector configuration."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.vision.config import DetectorConfig, default_config
from backend.vision.pipeline import VisionPipeline


def matched_online(fact: dict, by_id: dict[int, dict]) -> dict | None:
    """Join identities, never silently substitute the nearest camera frame."""
    row = by_id.get(fact['hardware_frame_id'])
    if row is not None and abs(row['capture_monotonic'] - fact['host_monotonic_s']) > 1e-6:
        raise ValueError('same hardware identity has inconsistent capture time')
    return row


def source_check(session: Path) -> dict:
    manifest = json.loads((session / 'provenance/source_manifest.json').read_text(encoding='utf-8'))
    repo = Path(__file__).resolve().parents[1]
    checks = {}
    for item in manifest['files']:
        if item['path'].startswith('backend/vision/'):
            checks[item['path']] = hashlib.sha256((repo / item['path']).read_bytes()).hexdigest() == item['sha256']
    if not checks or not all(checks.values()):
        raise ValueError('vision source differs from archived provenance; use frozen sources')
    return checks


def difference(values: list[float], original: list[float]) -> float | None:
    if len(values) != len(original):
        return None
    return max((abs(a - b) for a, b in zip(values, original)), default=0.)


def position_review(session: Path, output: Path) -> dict:
    """Scene-specific sensitivity check; never replaces original measurements."""
    from collections import Counter
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from backend.vision.rectified_roi import rectify_channel_frame

    read = lambda name: json.loads((session / name).read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (output / 'replay.ndjson').read_text(encoding='utf-8').splitlines()]
    saved = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    for name, sha in saved['source_hashes'].items():
        if hashlib.sha256((session / name).read_bytes()).hexdigest() != sha:
            raise ValueError('source changed after replay')
    origin = read('analysis_summary.json')['periods'][0]['window_start']
    short = [(r, a, b) for r in rows if 0 <= r['elapsed_s'] < 180
             for a, b, length in r['selected_intervals'] if length < 40]
    positions = Counter((a, b) for _, a, b in short)
    suspected = lambda a, b: 325 <= a <= 376 and 360 <= b <= 409 and b - a < 40
    windows = []
    for lo, hi in [(50, 60), (60, 70), (70, 80), (80, 90), (100, 110), (130, 140), (160, 170)]:
        group = [r for r in rows if lo <= r['elapsed_s'] < hi and r['diameters_um']]
        pairs = [r for r in group if len(r['selected_intervals']) == len(r['diameters_um'])]
        original, screened = [], []
        affected = 0
        for r in pairs:
            remaining = [d for d, (a, b, _) in zip(r['diameters_um'], r['selected_intervals']) if not suspected(a, b)]
            affected += len(remaining) < len(r['diameters_um'])
            if remaining:
                original.append(r['mean_um']); screened.append(float(np.mean(remaining)))
        windows.append(dict(start_s=lo, end_s=hi, valid_saved_frames=len(group),
            affected_frames=affected, paired_frames=len(original),
            saved_frame_mean_um=float(np.mean(original)) if original else None,
            sensitivity_only_mean_um=float(np.mean(screened)) if screened else None,
            sensitivity_shift_um=float(np.mean(np.array(screened) - original)) if original else None))
    walls = read('registered_geometry.json')['walls']
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)
    for ax, (lo, hi, title) in zip(axes, [(55, 68, 'Before any flow adjustment'), (94.5, 96, 'TX1 peak'), (105.8, 106.9, 'TX1 recovery')]):
        group = [r for r in rows if lo <= r['elapsed_s'] < hi]
        profiles = []
        for r in group:
            image = cv2.imread(str(session / r['image']), 0)
            rect = rectify_channel_frame(image, walls)
            profiles.append(rect[rect.shape[0]//3:2*rect.shape[0]//3].mean(axis=0))
        ax.imshow(profiles, cmap='gray', vmin=25, vmax=110, aspect='auto',
                  extent=[0, len(profiles[0]), group[-1]['elapsed_s'], group[0]['elapsed_s']])
        for r in group:
            for a, b, _ in r['selected_intervals']:
                if suspected(a, b):
                    ax.plot([a, b], [r['elapsed_s']] * 2, 'r.', markersize=1.8)
        ax.set(title=title + ' | red: short candidate endpoints (review hypothesis)', ylabel='Time (s)', xlabel='Rectified x (px)')
    fig.savefig(output / 'position_time.png', dpi=160)
    plt.close(fig)
    result = dict(exploratory_scene_specific=True, feedback_changed=False,
                  short_length_definition_px=40, total_short_candidates=len(short),
                  short_at_suspected_fixed_positions=sum(suspected(a, b) for _, a, b in short),
                  top_positions=[dict(start_px=a, end_px=b, count=n) for (a, b), n in positions.most_common(12)],
                  sensitivity_windows=windows,
                  limitation='Manual-review hypothesis only. Removing candidates changes the estimand; screened values are not corrected truth or control results.')
    (output / 'position_review.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    return result


def make_sheet(items: list[tuple[dict, np.ndarray]], path: Path) -> None:
    width = max(im.shape[1] for _, im in items)
    panels = []
    for row, raw in items:
        # Fixed display mapping for all frames: display changes never enter detection.
        im = cv2.cvtColor(np.clip((raw.astype(float) - 25) * 3, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        im = cv2.resize(im, (width * 2, im.shape[0] * 2), interpolation=cv2.INTER_NEAREST)
        for a, b, _ in row['selected_intervals']:
            cv2.line(im, (round(a * 2), 1), (round(a * 2), im.shape[0] - 2), (0, 255, 0), 1)
            cv2.line(im, (round(b * 2), 1), (round(b * 2), im.shape[0] - 2), (0, 255, 255), 1)
        canvas = np.full((im.shape[0] + 34, width * 2, 3), 245, np.uint8)
        canvas[34:34 + im.shape[0], :im.shape[1]] = im
        mean = 'NA' if row['mean_um'] is None else f"{row['mean_um']:.2f}"
        label = f"t={row['elapsed_s']:.3f}s hw={row['hardware_frame_id']} n={len(row['diameters_um'])} mean={mean} L={','.join(f'{x:.0f}' for x in row['lengths_px'])}px"
        cv2.putText(canvas, label, (6, 23), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(canvas)
    if not cv2.imwrite(str(path), np.vstack(panels)):
        raise OSError(f'Could not write {path}')


def review(session: Path, output: Path) -> dict:
    checks = source_check(session)
    load = lambda p: json.loads((session / p).read_text(encoding='utf-8'))
    facts = [json.loads(line) for line in (session / 'frame_manifest.ndjson').read_text(encoding='utf-8').splitlines()]
    facts.sort(key=lambda f: f['host_monotonic_s'])
    online_rows = [json.loads(line) for line in (session / 'online/online_measurements.ndjson').read_text(encoding='utf-8').splitlines()]
    by_id = {r['hardware_frame_id']: r for r in online_rows}
    if len(by_id) != len(online_rows):
        raise ValueError('duplicate online hardware identity')
    cfg = default_config()
    cfg.detector = DetectorConfig(**{k: v['value'] for k, v in load('provenance/effective_config.json')['detector'].items()})
    cfg.metrics.flow_axis = 'x'
    pipeline = VisionPipeline(cfg)
    plan = load('session_plan.json')
    reference = cv2.imread(str(session / 'pre_start.png'), 0)
    geometry = load('registered_geometry.json')
    x, y, w, h = geometry['reference_patch_px']
    x += geometry['dx']; y += geometry['dy']
    template = reference[y:y+h, x:x+w].copy()
    from backend.vision.rectified_roi import wall_separation_px
    scale = plan['measurement_definition']['width_um'] / wall_separation_px(reference.shape[1], reference.shape[0], geometry['walls'])
    pipeline.configure_expected_diameter(plan['target_um'], scale)
    summary = load('analysis_summary.json')
    origin = summary['periods'][0]['window_start']
    solves = [s for s in load('mpc_solves.json')['solves'] if s.get('transaction_committed')]
    segments = [('change', 55., 68.)]
    for i, tx in enumerate(solves, 1):
        start, end = tx['transaction_started_monotonic'] - origin, tx['transaction_completed_monotonic'] - origin
        segments.append((f'tx{i}', start - 2, end + 3))
        for age in (10, 40, 60):
            segments.append((f'tx{i}_after{age}', end + age, end + age + 1))
    selected = {name: [] for name, _, _ in segments}
    all_records = []
    raw_hash = hashlib.sha256()
    output.mkdir(parents=True, exist_ok=False)
    with (output / 'replay.ndjson').open('x', encoding='utf-8') as stream:
        for ordinal, fact in enumerate(facts):
            path = session / fact['image']
            raw_hash.update(fact['image'].encode()); raw_hash.update(path.read_bytes())
            raw = cv2.imread(str(path), 0)
            if raw is None or raw.shape != reference.shape:
                raise ValueError(f'Unreadable or changed frame: {path}')
            region = raw[max(0, y-4):y+h+4, max(0, x-4):x+w+4]
            _, correlation, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED))
            valid_geometry = correlation >= .85 and abs(mx + max(0, x-4) - x) <= 2 and abs(my + max(0, y-4) - y) <= 2
            result = pipeline.process_frame(raw, timestamp=fact['host_monotonic_s'],
                current_wall_lines=geometry['walls'] if valid_geometry else [])
            d = result.detections
            ds = [float(v) * scale for v, ok in zip(d.equivalent_diameters_px, d.diameter_valid) if ok and np.isfinite(v) and v > 0]
            original = matched_online(fact, by_id)
            intervals = result.detection_geometry['detector_reported'].get('selected_intervals', [])
            record = dict(image=fact['image'], hardware_frame_id=fact['hardware_frame_id'],
                          capture_monotonic=fact['host_monotonic_s'], elapsed_s=fact['host_monotonic_s'] - origin,
                          geometry_valid=bool(valid_geometry), correlation=float(correlation),
                          diameters_um=ds, lengths_px=[float(v) for v in d.plug_lengths_px],
                          mean_um=float(np.mean(ds)) if ds else None, selected_intervals=intervals,
                          original_diameters_um=original['conditional_diameters_um'] if original else None,
                          original_valid=original['valid'] if original else None,
                          replay_max_error_um=difference(ds, original['conditional_diameters_um']) if original else None,
                          matched_online=original is not None,
                          phase_diagnostics=result.detection_geometry['detector_reported'].get('phase_diagnostics', {}))
            stream.write(json.dumps(record, allow_nan=False) + '\n')
            all_records.append(record)
            for name, lo, hi in segments:
                if lo <= record['elapsed_s'] < hi:
                    selected[name].append((record, result.analysis_frame.copy()))
            if ordinal % 1000 == 0:
                print(f'Replayed {ordinal}/{len(facts)} saved frames', flush=True)
    reports = []
    for name, lo, hi in segments:
        items = selected[name]
        if not items:
            continue
        for page, i in enumerate(range(0, len(items), 12)):
            make_sheet(items[i:i+12], output / f'{name}_{page:02d}.jpg')
        frames = [r for r, _ in items]
        good = [r for r in frames if r['mean_um'] is not None]
        matched = [r for r in frames if r['matched_online']]
        reports.append(dict(name=name, start_s=lo, end_s=hi, frames=len(frames),
            max_saved_gap_s=float(max(np.diff([r['capture_monotonic'] for r in frames]), default=0)),
            matched_online=len(matched), exact_replay=sum(r['replay_max_error_um'] is not None and r['replay_max_error_um'] < 1e-8 for r in matched),
            frame_mean_um=float(np.mean([r['mean_um'] for r in good])) if good else None))
    matched = [r for r in all_records if r['matched_online']]
    result = dict(offline_only=True, hardware_accessed=False, frame_count=len(facts),
                  matched_online=len(matched), exact_replay=sum(r['replay_max_error_um'] is not None and r['replay_max_error_um'] < 1e-8 for r in matched),
                  source_checks=checks, raw_sequence_sha256=raw_hash.hexdigest(),
                  scale_um_per_px=scale, segments=reports,
                  context='all saved frames replayed in capture order; saved ~20fps differs from online ~100fps; history differences remain measurable',
                  source_hashes={p: hashlib.sha256((session / p).read_bytes()).hexdigest() for p in
                      ['frame_manifest.ndjson', 'online/online_measurements.ndjson', 'provenance/effective_config.json', 'registered_geometry.json']})
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    position_review(session, output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    session, output = args.session.resolve(), args.output.resolve()
    if session == output or session in output.parents or output in session.parents or output.exists():
        parser.error('choose a new output directory separate from source session')
    result = review(session, output)
    print(json.dumps({k: v for k, v in result.items() if k != 'source_checks'}, indent=2))


if __name__ == '__main__':
    main()
