"""Attribute offline capsule rejections without changing detection or training."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.corpus_review import geometry_for
from backend.vision.capsule_outline import capsule_outline_intervals
from backend.vision.rectified_roi import rectify_channel_frame
from backend.vision.review_dataset import confined_path, read_json, read_ndjson, sha256


def outline_trace(gray: np.ndarray) -> dict:
    """Explain this frozen single-frame branch, not the causal observer's output."""
    if gray.ndim != 2 or not np.isfinite(gray).all():
        raise ValueError('finite grayscale strip required')
    height, width = gray.shape
    if height < 18 or width < max(100, height * 3):
        return dict(status='unsupported_strip', candidates=[], global_reasons=['unsupported_strip'], seeds=[])
    channel = height - 1.
    diagnostic: dict = {}
    candidates = capsule_outline_intervals(gray, channel, diagnostics=diagnostic)
    centre = gray[int(height * .35):int(height * .65)].mean(0)
    lower = gray[int(height * .76):int(height * .94)].mean(0)
    raw = centre - lower
    signal = cv2.GaussianBlur(raw.astype(np.float32)[None], (0, 0), 2.).ravel()
    low, high = np.percentile(signal, [15, 85])
    span, noise = diagnostic['raw_span'], diagnostic['raw_noise']
    reasons = []
    if span < 8:
        reasons.append('profile_span_below_8')
    if span / noise < 12:
        reasons.append('profile_snr_below_12')
    if high < 8:
        reasons.append('bright_core_state_not_supported')
    if low > 5:
        reasons.append('carrier_return_state_not_supported')
    seeds = []
    if not reasons:
        level = low + .2 * (high - low)
        changes = np.diff(np.r_[0, (signal > level).astype(np.int8), 0])
        for a, b in zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)):
            rejected = []
            margin = max(4, int(channel * .2))
            flank = max(4, int(channel * .35))
            if b - a < channel * 1.3:
                rejected.append('shorter_than_1p3_channel_widths')
            if b - a > channel * 5:
                rejected.append('longer_than_5_channel_widths')
            if a < margin or b >= width - margin:
                rejected.append('edge_margin_missing')
            left, right = signal[max(0, a - flank):a], signal[b:min(width, b + flank)]
            if len(left) < flank or len(right) < flank:
                rejected.append('flank_context_missing')
            elif max(float(np.median(left)), float(np.median(right))) > level:
                rejected.append('flank_not_returning_to_carrier')
            seeds.append(dict(interval=[int(a), int(b)], length_over_channel=float((b-a)/channel),
                              reasons=rejected))
    explained = [tuple(s['interval']) for s in seeds if not s['reasons']] if not reasons else []
    if explained != candidates:
        raise ValueError('diagnostic no longer matches current capsule branch')
    return dict(status='candidates' if candidates else 'unresolved', candidates=candidates,
                global_reasons=reasons, seeds=seeds, percentile_15=float(low), percentile_85=float(high),
                profile_snr=float(span/noise), **diagnostic)


def variants(strip: np.ndarray) -> dict:
    values = {'native': strip}
    for gain in (2, 4, 8):
        values[f'gain_{gain}'] = strip.astype(np.float32) * gain
    values['smooth_1p2_gain_8'] = cv2.GaussianBlur(strip.astype(np.float32), (0, 1), 1.2) * 8
    return {name: outline_trace(value) for name, value in values.items()}


def summarize(rows: list[dict]) -> dict:
    campaigns = {}
    for campaign in sorted({r['campaign'] for r in rows}):
        group = [r for r in rows if r['campaign'] == campaign]
        campaigns[campaign] = dict(frames=len(group), geometry_supported=sum(r['frozen_geometry_valid'] for r in group),
            observer_status=dict(Counter(r['frozen_observer_status'] for r in group)),
            global_gate_counts=dict(Counter(reason for r in group for reason in r['variants']['native']['global_reasons'])),
            seed_gate_counts=dict(Counter(reason for r in group for s in r['variants']['native']['seeds'] for reason in s['reasons'])),
            candidate_counts={name: sum(len(r['variants'][name]['candidates']) for r in group)
                              for name in rows[0]['variants']})
    return dict(frames=len(rows), geometry_supported=sum(r['frozen_geometry_valid'] for r in rows),
        geometry_unresolved=sum(not r['frozen_geometry_valid'] for r in rows), campaigns=campaigns,
        qualification='diagnostic_candidates_only', accuracy_estimated=False, labels_added=0,
        original_data_changed=False, production_changed=False, control_authorized=False)


def focused_panel(item: dict, row: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    raw = cv2.imread(item['source'], cv2.IMREAD_GRAYSCALE)
    strip = rectify_channel_frame(raw, row['walls'])
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), height_ratios=[4, 1, 1, 1], layout='constrained')
    lo, hi = np.percentile(raw, [1, 99])
    axes[0].imshow(raw, cmap='gray', vmin=lo, vmax=max(hi, lo+1))
    axes[0].set_title(f"{item['frame_id'][:8]} | original, display contrast only | geometry_supported={row['frozen_geometry_valid']}")
    for axis, name in zip(axes[1:], ('native', 'gain_8', 'smooth_1p2_gain_8')):
        lower, upper = np.percentile(strip, [1, 99])
        axis.imshow(strip, cmap='gray', vmin=lower, vmax=max(upper, lower+1), aspect='auto')
        trace = row['variants'][name]
        for a, b in trace['candidates']:
            axis.axvspan(a, b, color='lime', alpha=.16)
            axis.axvline(a, color='lime', lw=.8)
            axis.axvline(b, color='lime', lw=.8)
        axis.set_title(f"{name}: n={len(trace['candidates'])}; SNR={trace.get('profile_snr', 0):.2f}; "
                       + ', '.join(trace['global_reasons']), fontsize=9)
    fig.suptitle('Static branch diagnostic; candidate counts are not detection accuracy or physical sizes')
    fig.savefig(output/f"{item['frame_id'][:8]}.png", dpi=125)
    plt.close(fig)


def run(package_path: Path, intake: Path, output: Path, findings: Path | None = None) -> dict:
    package = read_json(package_path)
    protocol = read_json(intake/'protocol.json')
    stage_path = Path(protocol['optical_assets']['corrected_stages'])
    stages = read_json(stage_path)['stages']
    items = package['items']
    if not items or len({r['frame_id'] for r in items}) != len(items):
        raise ValueError('nonempty distinct frame IDs required')
    protected = [package_path.parent.resolve(), intake.resolve(), *[Path(r['session']).resolve() for r in items]]
    if any(output.resolve() == p or p in output.resolve().parents for p in protected):
        raise ValueError('output must be outside frozen inputs and source sessions')
    if output.exists():
        raise ValueError('refusing to overwrite audit')
    focused = set()
    if findings:
        visual = read_json(findings)
        if visual['input_package_sha256'] != sha256(package_path):
            raise ValueError('AI observations belong to another package')
        focused = {r['frame_id'] for r in visual['observations']}
        if not focused.issubset({r['frame_id'] for r in items}):
            raise ValueError('AI observation frame IDs not in package')
    frames, manifests, review_hashes, rows = {}, {}, {}, []
    for item in items:
        review_path = Path(item['review_source'])
        if str(review_path) in review_hashes and review_hashes[str(review_path)] != item['review_sha256']:
            raise ValueError('inconsistent review hashes within package')
        if str(review_path) not in frames:
            if sha256(review_path) != item['review_sha256']:
                raise ValueError('frozen review metadata changed')
            review = read_json(review_path)
            frame_path = review_path.parent/'frames.ndjson'
            if sha256(frame_path) != review['frames_sha256']:
                raise ValueError('frozen frame review changed')
            frames[str(review_path)] = {r['image']: r for r in read_ndjson(frame_path)}
            review_hashes[str(review_path)] = item['review_sha256']
            review_hashes[str(frame_path)] = review['frames_sha256']
        source = Path(item['source'])
        session = Path(item['session'])
        name = source.relative_to(session).as_posix()
        if confined_path(session, name) != source.resolve() or sha256(source) != item['image_sha256']:
            raise ValueError('raw source changed')
        copy = confined_path(package_path.parent, item['image'])
        if sha256(copy) != item['image_sha256']:
            raise ValueError('package image changed')
        frozen = frames[str(review_path)][name]
        if frozen['image_sha256'] != item['image_sha256'] or abs(frozen['capture_monotonic']-item['capture_monotonic']) > 1e-6:
            raise ValueError('frozen frame identity mismatch')
        manifest_path = session/'frame_manifest.ndjson'
        if str(session) not in manifests:
            metadata = read_json(review_path)
            expected = metadata['source_manifest_sha256']
            if sha256(manifest_path) != expected:
                raise ValueError('source manifest changed')
            manifests[str(session)] = {r['image']: r for r in read_ndjson(manifest_path)}
            review_hashes[str(manifest_path)] = expected
        fact = manifests[str(session)][name]
        if abs(fact['host_monotonic_s'] - item['capture_monotonic']) > 1e-6:
            raise ValueError('source capture time mismatch')
        walls, geometry_source = geometry_for(session, stages, fact['phase'])
        if walls is None:
            raise ValueError('missing reconstructable geometry')
        registered = session/'registered_geometry.json'
        if geometry_source['kind'] == 'archived_registered_wall_proposal':
            expected = read_json(review_path)['source_sha256'][str(registered)]
            if sha256(registered) != expected:
                raise ValueError('registered geometry changed')
            review_hashes[str(registered)] = expected
        strip = rectify_channel_frame(cv2.imread(str(source), cv2.IMREAD_GRAYSCALE), walls)
        if strip is None:
            raise ValueError('rectification unavailable')
        rows.append(dict(frame_id=item['frame_id'], source=str(source), image_sha256=item['image_sha256'],
            campaign=item['campaign'], split=item['split'], chip_group=item['chip_group'],
            source_excluded=item['source_excluded'], phase=fact['phase'], capture_monotonic=item['capture_monotonic'],
            walls=walls, reconstructed_geometry_source=geometry_source, shape=list(strip.shape),
            frozen_geometry_valid=frozen['geometry_valid'], frozen_observer_status=frozen.get('observer', {}).get('status', 'unavailable'),
            frozen_candidates=item['prior_hypotheses'], frozen_status=frozen['status'], variants=variants(strip),
            physical_measurement_validated=False, control_authorized=False))
    output.mkdir(parents=True)
    files = [Path(__file__), Path(__file__).resolve().parents[1]/'backend/vision/capsule_outline.py',
             Path(__file__).resolve().parents[1]/'backend/vision/rectified_roi.py',
             Path(__file__).resolve().parents[1]/'backend/pid_control/model_library/corpus_review.py']
    (output/'frozen_source').mkdir()
    for path in files:
        shutil.copyfile(path, output/'frozen_source'/path.name)
    provenance = dict(package=str(package_path), package_sha256=sha256(package_path),
        geometry_file=str(stage_path), geometry_sha256=sha256(stage_path),
        reconstructed_static_branch_is_not_causal_replay=True,
        corrected_stage_geometry_hashed_at_audit_time=True,
        variants_are_diagnostic_not_selected_on_test=True, source_sha256={str(p): sha256(p) for p in files},
        frozen_input_sha256=review_hashes, display_contrast_changes_original_bytes=False)
    if findings:
        provenance['ai_observation_sha256'] = sha256(findings)
    summary = summarize(rows)
    for name, value in [('provenance.json', provenance), ('summary.json', summary), ('frames.json', rows)]:
        (output/name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for item, row in zip(items, rows):
        if item['frame_id'] in focused:
            focused_panel(item, row, output)
    (output/'completion.json').write_text(json.dumps(dict(frames=len(rows), focused_panels=len(focused), control_authorized=False))+'\n', encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--intake', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ai-findings', type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.package, args.intake, args.output, args.ai_findings), ensure_ascii=False))
