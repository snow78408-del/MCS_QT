"""Import reviewed online response segments with real pump and source clocks."""
from __future__ import annotations

from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path
from statistics import mean
import json

from ..pid_control.model_library.models import valid_flows
from ..pid_control.model_library.trajectory_learning import RecordedSequence
from ..vision.plug_geometry import plug_length_px_from_equivalent_diameter
from ..vision.review_dataset import sha256


REVIEWED_CAMPAIGN = 'private-chip-reviewed-online-campaign-v1'


def _load(path: Path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def _rows(path: Path) -> list[dict]:
    with path.open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _same_flows(a, b) -> bool:
    return len(a) == len(b) == 2 and all(isclose(x, y, abs_tol=1e-6) for x, y in zip(a, b))


def response_from_review(review: dict, context, review_path: Path) -> RecordedSequence:
    run = Path(review['directory']).resolve()
    summary_path, plan_path = run / 'session_summary.json', run / 'effective_plan.json'
    periods_path = run / 'online/online_periods.ndjson'
    images_path = run / 'online/online_measurements.ndjson'
    binding = (summary_path, plan_path, periods_path, images_path)
    sources = {str(path): sha256(path) for path in binding}
    if sources != review['capture_sha256']:
        raise ValueError('已审核采集的文件版本已变化')
    plan, summary = _load(plan_path), _load(summary_path)
    apparatus = plan['apparatus']
    if (not (summary.get('stop') or {}).get('verified') or apparatus['chip_id'] != context.chip_id
            or plan['private_context_key'] != context.key or context.geometry is None
            or review.get('detached_droplets_reviewed') is not True
            or review.get('post_replacement_pump_confirmed') is not True):
        raise ValueError('需要与当前私库同片、已复核原图及确认停泵的采集')
    scale, width, depth = context.geometry
    if not all(isclose(actual, expected, abs_tol=1e-6) for actual, expected in zip(
            (apparatus['scale_um_per_px'], apparatus['channel_width_um'], apparatus['channel_height_um']),
            context.geometry)):
        raise ValueError('采集几何与本片私库不一致')

    def phase(label):
        rows = [s for s in summary['segments'] if s['label'] == label]
        if len(rows) != 1 or rows[0]['observation_finished_monotonic'] is None:
            raise ValueError(f'缺少完整采集段 {label}')
        return rows[0]

    baseline, response = (phase(review[key]) for key in ('baseline_label', 'response_label'))
    initial = (baseline['actual_q1'], baseline['actual_q2'])
    start = response['observation_started_monotonic']
    if (not valid_flows(initial) or baseline['observation_finished_monotonic'] > start
            or not _same_flows(initial, (response['actual_q1'], response['actual_q2']))):
        raise ValueError('换档前基线与响应段不一致')
    actions = response.get('transactions', [])
    previous = initial
    for action in actions:
        if (not _same_flows(previous, action['before']) or not valid_flows(tuple(action['after']))
                or not start <= action['sent_monotonic'] <= action['readback_monotonic']
                    <= response['observation_finished_monotonic']
                or not any(c['ok'] and c['command_id'] in {'controller_update', 'historical-mpc-transaction'}
                           and isclose(c['sent_monotonic'], action['sent_monotonic'], rel_tol=0., abs_tol=.02)
                           and isclose(c['readback_monotonic'], action['readback_monotonic'], rel_tol=0., abs_tol=1.)
                           for c in summary['commands'])):
            raise ValueError('缺少与真实换档匹配的成功泵回读')
        previous = action['after']
    if not actions or any(left['readback_monotonic'] >= right['sent_monotonic']
                          for left, right in zip(actions, actions[1:])):
        raise ValueError('需要有序、可追溯的流量变化')

    measurements = defaultdict(list)
    for row in _rows(images_path):
        if row.get('valid'):
            measurements[(row['epoch'], row['cycle_window_start'])].append(row)

    def reviewed_windows(rows, label):
        reviewed = set()
        for w in rows:
            samples = measurements[w['epoch'], w['window_start']]
            if len(samples) != w['valid_frames']:
                raise ValueError('有效窗与逐帧来源数量不一致')
            for sample in samples:
                source = Path(sample['source_original_path']).resolve()
                if not source.is_relative_to(run) or sha256(source) != sample['source_original_sha256']:
                    raise ValueError('自动测量引用的原图已变化或越出当前采集')
                sources[str(source)] = sample['source_original_sha256']
                reviewed.add(str(source))
        if not reviewed.intersection(review['reviewed_originals']):
            raise ValueError(f'{label}缺少与有效测量对应的复核原图')

    good = [w for w in _rows(periods_path) if w['complete'] and w['valid_frames'] >= 3
            and w['invalid_fraction'] <= .10 and w['mean_um'] is not None
            and isfinite(w['mean_um']) and w['mean_um'] > 0]
    before = [w for w in good if baseline['observation_started_monotonic'] <= w['window_start']
              < w['window_end'] <= baseline['observation_finished_monotonic']
              and _same_flows(initial, (w['q1'], w['q2']))][-6:]
    if (len(before) != 6 or before[-1]['window_end'] - before[0]['window_end'] > 51.
            or (max(w['mean_um'] for w in before) - min(w['mean_um'] for w in before))
                / mean(w['mean_um'] for w in before) > .10):
        raise ValueError('换档前缺少六个连续有效的本片基线窗')
    after = []
    for w in good:
        if not actions[0]['readback_monotonic'] <= w['window_start'] < w['window_end'] <= response['observation_finished_monotonic']:
            continue
        if any(w['window_start'] < a['readback_monotonic'] and w['window_end'] > a['sent_monotonic'] for a in actions):
            continue
        setting = next(a['after'] for a in reversed(actions) if a['readback_monotonic'] <= w['window_start'])
        if not _same_flows(setting, (w['q1'], w['q2'])):
            raise ValueError('视觉窗口流量与当时泵回读不一致')
        after.append(w)
    if len(after) < 3:
        raise ValueError('换档后缺少可用于动态辨识的有效测量')
    reviewed_windows(before, '基线')
    reviewed_windows(after, '响应')
    duration = after[0]['window_end'] - after[0]['window_start']
    if any(not isclose(w['window_end'] - w['window_start'], duration, rel_tol=0., abs_tol=.001) for w in after):
        raise ValueError('响应采样窗时长不一致')

    def axial(value):
        return plug_length_px_from_equivalent_diameter(value, depth, width) / scale

    origin = actions[0]['readback_monotonic'] - 10.
    sources[str(review_path.resolve())] = sha256(review_path)
    return RecordedSequence(
        sequence_id=f"{plan['session_id']}:{response['label']}", chip_group=context.chip_id,
        source_session=plan['session_id'], measurement_domain=context.measurement_domain,
        quality_scope='reviewed_optical_candidate',
        end_times_s=tuple(w['window_end'] - origin for w in after),
        lengths_px=tuple(axial(w['mean_um']) for w in after), initial_flow=initial,
        inputs=tuple(dict(at_s=a['readback_monotonic'] - origin, flow=a['after']) for a in actions),
        baseline_px=mean(axial(w['mean_um']) for w in before), baseline_end_s=10.,
        source_sha256=sources, window_duration_s=duration)
