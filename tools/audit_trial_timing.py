"""Audit archived camera/pump timing without importing or opening hardware."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def usable(row: dict) -> bool:
    values = row.get('conditional_diameters_um') or []
    return bool(row.get('valid') and row.get('geometry_valid') and values
                and all(math.isfinite(v) and v > 0 for v in values))


def frame_mean(row: dict) -> float:
    return float(np.mean(row['conditional_diameters_um']))


def read_rows(path: Path) -> list[dict]:
    rows = []
    seen = set()
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            identity = (row['hardware_frame_id'], row['capture_monotonic'])
            if identity in seen:
                raise ValueError('duplicate camera identity in source; resolve before audit')
            seen.add(identity)
            rows.append(row)
    return sorted(rows, key=lambda row: row['capture_monotonic'])


def segment(rows: list[dict], start: float, end: float) -> dict:
    selected = [r for r in rows if start <= r['capture_monotonic'] < end]
    valid = [r for r in selected if usable(r)]
    times = [r['capture_monotonic'] for r in selected]
    # Same source coverage guard as online periods; partial tails are diagnostic.
    complete = bool(times and times[0] <= start + 1 and times[-1] >= end - 1
                    and len(times) >= 10 and max(np.diff(times), default=0.) <= .5)
    peak = max(valid, key=frame_mean) if valid else None
    return dict(start_monotonic=start, end_monotonic=end, frames=len(selected),
                valid_frames=len(valid), complete=complete,
                valid_fraction=len(valid) / len(selected) if selected else None,
                mean_um=float(np.mean([frame_mean(r) for r in valid])) if valid else None,
                peak_um=frame_mean(peak) if peak else None,
                peak_capture_monotonic=peak['capture_monotonic'] if peak else None,
                peak_hardware_frame_id=peak['hardware_frame_id'] if peak else None)


def reproduce_periods(rows: list[dict], periods: list[dict]) -> list[dict]:
    result = []
    for p in periods:
        matching = [r for r in rows if r['epoch'] == p['epoch']]
        record = segment(matching, p['window_start'], p['window_end'])
        error = None if record['mean_um'] is None else record['mean_um'] - p['mean_um']
        result.append(dict(epoch=p['epoch'], index=p['index'], stored_mean_um=p['mean_um'],
                           stored_valid_frames=p['valid_frames'], mean_error_um=error, **record))
    return result


def transaction_profiles(rows: list[dict], solves: list[dict], manifest: list[dict]) -> list[dict]:
    committed = sorted((s for s in solves if s.get('transaction_committed')),
                       key=lambda s: s['transaction_started_monotonic'])
    profiles = []
    for i, tx in enumerate(committed):
        start = float(tx['transaction_started_monotonic'])
        end = float(tx['transaction_completed_monotonic'])
        if not start < end:
            raise ValueError('unordered transaction timestamps')
        next_start = committed[i + 1]['transaction_started_monotonic'] if i + 1 < len(committed) else None
        during = segment(rows, start, end)
        raw = min(manifest, key=lambda r: abs(r['host_monotonic_s'] - during['peak_capture_monotonic'])) \
            if manifest and during['peak_capture_monotonic'] is not None else None
        curve = []
        for offset in range(0, 150, 10):
            sample = segment(rows, end + offset, end + offset + 10)
            sample.update(seconds_after_completion=offset,
                          overlaps_next_transaction=next_start is not None and end + offset + 10 > next_start)
            curve.append(sample)
        profiles.append(dict(index=i + 1, started_monotonic=start, completed_monotonic=end,
                             duration_s=end - start, verified_flows_ul_min=tx['verified_flows_ul_min'],
                             next_transaction_start_monotonic=next_start,
                             before=segment(rows, start - 10, start), during=during, curve=curve,
                             nearest_peak_raw_frame=raw,
                             observed_after_completion_s=max(0., min(rows[-1]['capture_monotonic'],
                                 next_start if next_start is not None else math.inf) - end),
                             steady_gain_identified=False, physical_spike_cause='unresolved'))
    return profiles


def drift_description(rows: list[dict], origin: float, until: float) -> dict:
    seconds = [segment(rows, origin + i, origin + i + 1)
               for i in range(max(0, math.floor(until - origin)))]
    values = np.array([s['mean_um'] for s in seconds if s['complete'] and s['mean_um'] is not None])
    candidates = []
    # Contiguous seconds are needed for the split and lag statistic.
    if len(values) == len(seconds):
        for i in range(10, len(values) - 10):
            a, b = values[:i], values[i:]
            se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
            if se > 0:
                candidates.append(dict(split_s=i, delta_um=float(b.mean() - a.mean()),
                                       descriptive_statistic=float(abs(b.mean() - a.mean()) / se)))
    best = max(candidates, key=lambda c: c['descriptive_statistic']) if candidates else None
    return dict(seconds=seconds, strongest_split=best,
                lag1=float(np.corrcoef(values[:-1], values[1:])[0, 1])
                if len(values) > 2 and np.std(values) > 0 else None,
                significance_claimed=False, physical_cause='unresolved',
                limitation='split selected after scanning; serial correlation; no calibrated significance')


def hold_metrics(summary: dict, clock: dict) -> dict | None:
    result = summary['result']
    if result.get('qualified_s') is None:
        return None
    start = clock['started_monotonic'] + result['qualified_s']
    end = min(start + 120, clock['started_monotonic'] + result['elapsed_s'])
    periods = [p for p in summary['periods'] if p['window_start'] >= start
               and p['window_end'] <= end + .01 and p['complete']
               and p['mean_um'] is not None and p['invalid_fraction'] <= .1]
    errors = np.array([p['mean_um'] - result['target_um'] for p in periods])
    return dict(valid_complete_period_count=len(periods), duration_s=end - start,
                coverage_fraction=sum(p['window_end'] - p['window_start'] for p in periods) / 120,
                band_fraction=float(np.mean(abs(errors) <= 1)) if len(errors) else None,
                mae_um=float(np.mean(abs(errors))) if len(errors) else None,
                fixed_twelve_window_test=False)


def audit(session: Path) -> dict:
    names = ['analysis_summary.json', 'mpc_solves.json', 'session_plan.json', 'block_clock.json',
             'online/online_measurements.ndjson', 'frame_manifest.ndjson']
    read = lambda name: json.loads((session / name).read_text(encoding='utf-8'))
    summary, plan, clock = read(names[0]), read(names[2]), read(names[3])
    rows = read_rows(session / names[4])
    if not rows:
        raise ValueError('no camera measurements')
    with (session / names[5]).open(encoding='utf-8') as stream:
        manifest = [json.loads(line) for line in stream]
    profiles = transaction_profiles(rows, read(names[1])['solves'], manifest)
    periods = reproduce_periods(rows, summary['periods'])
    if not periods:
        raise ValueError('no archived periods')
    origin = periods[0]['start_monotonic']
    until = profiles[0]['started_monotonic'] - 2 if profiles else periods[-1]['end_monotonic']
    return dict(offline_only=True, hardware_accessed=False, session_name=session.name,
                source_sha256={name: hashlib.sha256((session / name).read_bytes()).hexdigest() for name in names},
                time_basis='capture_monotonic; transaction start and completion shown separately',
                physical_accuracy_validated=False, independent_droplet_count=None,
                scale_um_per_px=plan['measurement_definition']['scale_um_per_px'],
                experimental_domain=plan['flow_plan']['experimental_domain'],
                origin_monotonic=origin, periods=periods, transactions=profiles,
                drift=drift_description(rows, origin, until), hold=hold_metrics(summary, clock),
                max_period_mean_error_um=max(abs(p['mean_error_um']) for p in periods
                                             if p['mean_error_um'] is not None))


def write_outputs(result: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / 'audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    records = [dict(transaction=tx['index'], **sample) for tx in result['transactions'] for sample in tx['curve']]
    if records:
        with (output / 'response_windows.csv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5))
    origin = result['origin_monotonic']
    seconds = result['drift']['seconds']
    ax.plot([s['start_monotonic'] - origin for s in seconds], [s['mean_um'] for s in seconds],
            '.', color='0.5', label='pre-command 1s means')
    for tx in result['transactions']:
        ax.axvspan(tx['started_monotonic'] - origin, tx['completed_monotonic'] - origin, alpha=.2, color='red')
        points = [s for s in tx['curve'] if s['complete'] and not s['overlaps_next_transaction'] and s['mean_um'] is not None]
        ax.plot([(s['start_monotonic'] + s['end_monotonic']) / 2 - origin for s in points],
                [s['mean_um'] for s in points], 'o-', label=f"TX{tx['index']} complete post-command windows")
        peak = tx['during']
        if peak['peak_um'] is not None:
            ax.plot(peak['peak_capture_monotonic'] - origin, peak['peak_um'], 'rx')
    ax.set(xlabel='Seconds from first monitored window', ylabel='Conditional diameter estimate (um)',
           title='Capture-time audit: red spans are complete pump transactions')
    ax.legend(fontsize=8)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / 'timing.png', dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='new directory outside the source session')
    args = parser.parse_args()
    session, output = args.session.resolve(), args.output.resolve()
    if output == session or session in output.parents or output in session.parents:
        parser.error('output must be separate from the source session and its ancestors')
    if output.exists():
        parser.error('output directory already exists; choose a new audit directory')
    result = audit(session)
    write_outputs(result, output)
    print(json.dumps(dict(output=str(output), max_period_mean_error_um=result['max_period_mean_error_um'],
                          hold=result['hold']), ensure_ascii=False))


if __name__ == '__main__':
    main()
