"""Replay model-family advice and private-only MPC fits on isolated recorded steps."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.chip_specialization import verify_sequence_sources
from backend.pid_control.model_library.controlled_dynamics import isolated_step
from backend.pid_control.model_library.local_structure import (
    HISTORICAL_STRUCTURE_SHARE, STRUCTURES, LocalStructureExperts, fit_private, select_structure,
)
from backend.pid_control.model_library.models import valid_flows
from backend.pid_control.model_library.trajectory_learning import RecordedSequence
from backend.vision.review_dataset import sha256


TIMES = tuple(range(10, 301, 10))
TOLERANCE = .01
MAX_STEP = 22.


def replayable(capture):
    return (isolated_step(capture) and capture.window_duration_s == 10.
            and tuple(capture.inputs[0]['flow']) != tuple(capture.initial_flow)
            and valid_flows(capture.initial_flow) and valid_flows(capture.inputs[0]['flow'])
            and sum(y is not None for y in capture.lengths_px) >= 6)


def end_flow(capture):
    return tuple(capture.inputs[0]['flow'])


def tail_windows(capture):
    return tuple(y / capture.baseline_px for t, y in zip(capture.end_times_s, capture.lengths_px)
                 if t in TIMES[-6:] and y is not None)


def select_action(fit, current, candidates, goal):
    """Rank hold or one change using only input histories and the requested size."""
    lower, upper = np.log([goal * (1 - TOLERANCE), goal * (1 + TOLERANCE)])
    plans = {current: np.zeros(len(TIMES))}
    plans.update({end_flow(s): fit.forecast(s, TIMES) for s in candidates})

    def key(action):
        values = plans[action]
        error = np.maximum(np.maximum(lower - values, values - upper), 0.)
        cost = float(.8 * np.mean(error[-6:]**2) + .2 * np.mean(error**2))
        return cost, action != current, action[0] / action[1], action

    return min(plans, key=key)


def run(records, *, shares: dict[str, float] | None = None):
    if shares is None:
        shares = dict(private_only=0., shared_structure=HISTORICAL_STRUCTURE_SHARE)
    chips = sorted({s.chip_group for s in records})
    errors, actions, fits = [], [], []
    for chip in chips:
        experts = LocalStructureExperts(tuple(s for s in records if s.chip_group != chip))
        own = tuple(s for s in records if s.chip_group == chip)
        for calibration in combinations(own, 2):
            calibration_sessions = {s.source_session for s in calibration}
            query = [s for s in own if s.source_session not in calibration_sessions]
            if not query:
                continue
            models = [fit for s in STRUCTURES if (fit := fit_private(calibration, s)) is not None]
            if not models:
                continue
            opinions = experts.opinions(calibration)
            selected = {name: select_structure(models, opinions, historical_share=share)
                        for name, share in shares.items()}
            unique_fits = set(selected.values())
            fit_id = len(fits)
            fits.append(dict(chip=chip, calibration=[s.sequence_id for s in calibration],
                             candidates=[asdict(fit) for fit in models],
                             experts={c: [dict(structure=asdict(s), error=error) for s, error in scores.items()]
                                      for c, scores in opinions.items()},
                             selected={name: asdict(fit) for name, fit in selected.items()}))
            by_start = defaultdict(list)
            for capture in query:
                times, values = zip(*[(t, y) for t, y in zip(capture.end_times_s, capture.lengths_px) if y is not None])
                losses = {}
                for fit in unique_fits:
                    predicted = np.exp(fit.forecast(capture, times))
                    losses[fit] = float(np.mean((100 * (predicted - np.asarray(values) / capture.baseline_px))**2))
                for name, fit in selected.items():
                    errors.append(dict(fit=fit_id, chip=chip, method=name, query=capture.sequence_id, mse_pp=losses[fit]))
                current = tuple(capture.initial_flow)
                if (len(tail_windows(capture)) == 6
                        and max(abs(a-b) for a, b in zip(current, end_flow(capture))) <= MAX_STEP):
                    by_start[current].append(capture)
            for current, candidates in by_start.items():
                if len({end_flow(s) for s in candidates}) < 2:
                    continue
                tails = defaultdict(list)
                for capture in candidates:
                    tails[end_flow(capture)].append(tail_windows(capture))
                actual = {q: median(median(window) for window in repeats) for q, repeats in tails.items()}
                actual[current] = 1.
                for target in sorted(set(actual.values())):
                    if abs(1 / target - 1.) <= TOLERANCE:
                        continue
                    holds = {q for q, repeats in tails.items()
                             if all(abs(value / target - 1.) <= TOLERANCE
                                    for repeat in repeats for value in repeat)}
                    proposals = {fit: select_action(fit, current, candidates, target) for fit in unique_fits}
                    for name, fit in selected.items():
                        proposed = proposals[fit]
                        error = abs(actual[proposed] / target - 1.)
                        actions.append(dict(fit=fit_id, chip=chip, method=name, start=current,
                                            target_relative_length=target, selected_flow=proposed,
                                            candidate_flows=sorted(actual), achieved_relative_length=actual[proposed],
                                            relative_error=error, one_action_hit=error <= TOLERANCE,
                                            six_windows_in_band=proposed in holds,
                                            archived_six_windows_feasible=bool(holds)))
    summary = {}
    for chip in chips:
        summary[chip] = {}
        for method in shares:
            rows = [r for r in errors if r['chip'] == chip and r['method'] == method]
            choices = [r for r in actions if r['chip'] == chip and r['method'] == method]
            summary[chip][method] = dict(
                prediction_cases=len(rows), independent_queries=len({r['query'] for r in rows}),
                rmse_pp=math.sqrt(mean(r['mse_pp'] for r in rows)) if rows else None,
                action_cases=len(choices), one_action_hits=sum(r['one_action_hit'] for r in choices),
                six_windows_in_band=sum(r['six_windows_in_band'] for r in choices),
                archived_six_windows_feasible=sum(r['archived_six_windows_feasible'] for r in choices),
                mean_terminal_error_pct=100 * mean(r['relative_error'] for r in choices) if choices else None)
    return dict(summary=summary, private_fits=fits, prediction_cases=errors, action_cases=actions)


def summarize_sweep(results: dict, shares: dict[str, float]) -> list[dict]:
    baseline = next(name for name, share in shares.items() if share == 0.)
    fits = results['private_fits']
    action_chips = [c for c in results['summary'].values() if c[baseline]['action_cases']]
    prediction_chips = [c for c in results['summary'].values() if c[baseline]['prediction_cases']]
    return [dict(method=name, historical_share=share,
                 changed_structures=sum(f['selected'][name]['structure'] != f['selected'][baseline]['structure']
                                        for f in fits),
                 action_cases=sum(c[name]['action_cases'] for c in results['summary'].values()),
                 one_action_hits=sum(c[name]['one_action_hits'] for c in results['summary'].values()),
                 six_windows_in_band=sum(c[name]['six_windows_in_band'] for c in results['summary'].values()),
                 archived_six_windows_feasible=sum(c[name]['archived_six_windows_feasible']
                                                   for c in results['summary'].values()),
                 chip_equal_hit_rate=mean(c[name]['one_action_hits'] / c[name]['action_cases']
                                          for c in action_chips) if action_chips else None,
                 chip_equal_trajectory_rmse_pp=mean(c[name]['rmse_pp'] for c in prediction_chips)
                 if prediction_chips else None)
            for name, share in shares.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--domain', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--historical-shares', type=float, nargs='+',
                        help='Optional structure-score fractions from 0 to 1. Always includes zero for comparison.')
    args = parser.parse_args()
    if args.historical_shares and any(not math.isfinite(v) or not 0 <= v <= 1 for v in args.historical_shares):
        parser.error('--historical-shares must be finite fractions between 0 and 1')
    data = json.loads(args.corpus.read_bytes())['sequences']
    records = [s for row in data if row['measurement_domain'] == args.domain
               and replayable(s := RecordedSequence(**row))]
    if len({s.chip_group for s in records}) < 3:
        parser.error('at least three independent admitted chip groups are required in the same domain')
    sources = verify_sequence_sources(records)
    project = Path(__file__).resolve().parents[1]
    code_files = ('tools/benchmark_private_structure_mpc.py',
                  'backend/pid_control/model_library/local_structure.py',
                  'backend/pid_control/model_library/differentiated_dynamics.py')
    shares = ({f'share_{v}': v for v in sorted(set([0., *args.historical_shares]))}
              if args.historical_shares else dict(private_only=0., shared_structure=HISTORICAL_STRUCTURE_SHARE))
    result = dict(source_sha256=sha256(args.corpus), verified_sources=sources,
                  code_sha256={name: sha256(project / name) for name in code_files},
                  measurement_domain=args.domain, recordings=len(records), tolerance_fraction=TOLERANCE,
                  calibration_captures_per_fit=2, max_single_step_ul_min=MAX_STEP,
                  historical_share_in_structure_ranking=HISTORICAL_STRUCTURE_SHARE,
                  scope='Relative optical axial length only. Archived single-action replay, no hardware.',
                  parameter_source='private calibration only in each arm, historical ranking of structures only',
                  **run(records, shares=shares), control_authorized=False, hardware_operations=0)
    if args.historical_shares:
        result['historical_shares'] = shares
        result['sweep'] = summarize_sweep(result, shares)
        del result['historical_share_in_structure_ranking']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result.get('sweep', result['summary']), indent=2))


if __name__ == '__main__':
    main()
