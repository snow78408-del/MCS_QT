"""Build uniform observed-size envelopes from source-bound recognition audits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.observed_range import SizeFrame, observed_envelope
from backend.vision.plug_geometry import equivalent_sphere_diameter_px
from backend.vision.review_coordinates import bounded_channel_view, source_channel_length_ratios
from tools.audit_reviewed_recognition import aggregate


def read(path: Path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def conditional_um(envelope: dict, channel_um: float) -> dict:
    def convert(value):
        return float(equivalent_sphere_diameter_px(value, 1., 1.)*channel_um)
    result = {}
    for name in ('observed_extrema_ratio', 'operating_point_mean_range_ratio'):
        result[name.replace('_ratio', '_um')] = (
            [convert(v) for v in envelope[name]] if envelope[name] is not None else None)
    for name in ('recurring_lower', 'recurring_upper', 'edge_flow_recurring_upper'):
        row = envelope[name]
        result[name] = dict(value_um=convert(row['value_ratio']),
                           observed_band_um=[convert(v) for v in row['observed_band_ratio']]) if row else None
    result.update(square_channel_width_depth_um=[channel_um, channel_um], volume_correction=1.,
                  averaging='diameter of equal-frame mean plug volume, not mean of individual diameters',
                  physical_scale_validated=False)
    return result


def audit_envelopes(manifest: Path, results: Path, *, chip_group: str, fixed_q2: float | None = None) -> dict:
    sources = read(manifest)
    data = read(results)
    lookup = {r['source']: r for r in data['records']}
    if len(lookup) != len(sources) or set(lookup) != {r['source'] for r in sources}:
        raise ValueError('Exact source manifest and audit pairing required')
    reference_frames, prediction_frames = [], []
    for row in sources:
        path = Path(row['source'])
        if sha(path) != row['source_sha256']:
            raise ValueError('Original image changed')
        gray = cv2.imread(str(path), 0)
        view, transform, _ = bounded_channel_view(gray, row['walls'])
        measured = lookup[row['source']]
        excluded = row.get('scoring_excluded_ranges', [])
        # Preserve the originally declared review scope. An unlabelled region
        # never becomes an accurate negative or an automatically valid size.
        matched = {tuple(m['prediction']) for m in measured['matches']}
        intervals = [pair for pair in measured['prediction']['intervals']
                     if tuple(pair) in matched or not any(min(pair[1], b) > max(pair[0], a) for a, b in excluded)]
        q2 = row.get('q2', fixed_q2)
        if q2 is None:
            raise ValueError('Recorded Q2 or an explicitly supplied fixed-Q2 context required')
        flow = (float(row['q1']), float(q2))
        common = dict(chip_group=chip_group, session=str(path.parent.parent),
                      offset_s=float(row['target_s']), flow=flow, source_sha256=row['source_sha256'],
                      measurement_domain='complete-outer-endpoints/source-inner-wall-ratio-v1')
        reference_frames.append(SizeFrame(**common, length_ratios=tuple(
            source_channel_length_ratios(row['references'], transform, view.shape))))
        prediction_frames.append(SizeFrame(**common, length_ratios=tuple(
            source_channel_length_ratios(intervals, transform, view.shape))))
    return dict(reference=observed_envelope(reference_frames), prediction=observed_envelope(prediction_frames),
                reference_kind=sorted({r.get('annotation_source', 'manifest-declared reference') for r in sources}),
                scoring_scope_excluded_frames=sum(bool(r.get('scoring_excluded_ranges')) for r in sources),
                quality=aggregate(data['records']), sources={str(manifest): sha(manifest), str(results): sha(results)},
                full_corpus_replayed=False, hardware_operations=0, control_authorized=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--chip-group', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--nominal-square-channel-um', type=float)
    parser.add_argument('--fixed-q2', type=float)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = audit_envelopes(args.manifest, args.results, chip_group=args.chip_group, fixed_q2=args.fixed_q2)
    if args.nominal_square_channel_um is not None:
        import math
        if not math.isfinite(args.nominal_square_channel_um) or args.nominal_square_channel_um <= 0:
            raise ValueError('Positive finite nominal channel width required')
        result['conditional_diameter'] = {name: conditional_um(result[name], args.nominal_square_channel_um)
                                          for name in ('reference', 'prediction')}
    (args.output/'envelope.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                                           encoding='utf-8')
    print(json.dumps(dict(completed=True, output=str(args.output/'envelope.json'), hardware_operations=0)))


if __name__ == '__main__':
    main()
