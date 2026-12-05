"""Archived axial L/W replay: paired library-size curves, no hardware or retraining."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.benchmark_sjr1_decoupled_mpc import (
    DEFAULT_COHORT, DEFAULT_EXPERIMENTS, GRID, MAX_STEP, START_FLOW, HistoricalShape, SteadyNode,
    TransitionReference, physics_trend_belief, plan_bounded_oil_trajectory, select_decoupled_target_index,
    band_width, merge_bands, within_step,
)
from backend.pid_control.model_library.versioned_feedback import (
    EvidenceQuality, OriginalEvidence, assemble_feedback, promotion_gate,
)
from tools.offline_sprint_io import CHIP_A, CHIP_B, ROOT, SCALE_FILE, evenly_spaced, hashes, read, seal, write
from tools.offline_sprint_vision import archived_stages

OUTPUT = DEFAULT_COHORT.parent.parent / "library_size_curve_v4_20261205"
COMMON_GRID = tuple(flow for flow in GRID if flow[0] <= 70.5)
TARGET_FLOWS = tuple(flow for flow in COMMON_GRID if flow != START_FLOW)
TOLERANCE = .02
BUDGET = 3
REPEATS = 30
SEED = 20261205
CENSOR = {"archive_missing", "condition_changed", "interrupted"}


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def evidence_band(node: SteadyNode) -> tuple[float, float] | None:
    spread = 1.96 * node.standard_error / node.mean_ratio
    low = node.mean_ratio * math.exp(spread) / (1 + TOLERANCE)
    high = node.mean_ratio * math.exp(-spread) / (1 - TOLERANCE)
    return (low, high) if low <= high else None


def quality_profile(histories: list[dict], grid: tuple = COMMON_GRID) -> np.ndarray:
    """One independent rating per donor and exact archived flow; no label for unattempted flows."""
    profiles: dict[tuple, list[float]] = {flow: [] for flow in grid}
    for chip in histories:
        ratings: dict[tuple, list[bool]] = {}
        for row in chip['attempts']:
            flow = tuple(row['flow'])
            if flow in profiles and row['state'] not in CENSOR and row['state'] != 'excluded_air':
                ratings.setdefault(flow, []).append(row['state'] == 'usable')
        for flow, scores in ratings.items():
            profiles[flow].append(sum(scores) / len(scores))
    return np.array([(1 + sum(scores)) / (2 + len(scores)) for scores in profiles.values()])


def replay(chip: dict, target_flow: tuple, reference: TransitionReference, quality: np.ndarray,
           *, grid: tuple = COMMON_GRID, budget: int = BUDGET) -> dict:
    rows = {tuple(row['flow']): row for row in chip['attempts']}
    records = {flow: SteadyNode(**row['node']) for flow, row in rows.items() if row['state'] == 'usable'}
    target = records[target_flow].mean_ratio if target_flow in records else None
    status = lambda flow: rows.get(flow, {}).get('state', 'archive_missing')
    initial = dict(chip=chip['chip'], target_flow=target_flow, target_state=status(target_flow), target_lw=target,
                   baseline_state=status(START_FLOW), attempts=[(START_FLOW, status(START_FLOW))],
                   execution_attempts=[], total_case_estimated_oil_ul=START_FLOW[0],
                   hit=False, joint_hit=False, offered=False, archived_usable=False, suggested_flow=None,
                   suggested_lw=None, suggested_state='baseline_unavailable', confirmed_width_lw=0., censored=False)
    if START_FLOW not in records:
        return initial
    current = grid.index(START_FLOW)
    sealed = grid.index(target_flow)
    remaining = set(range(len(grid))) - {current, sealed}
    anchor = records[START_FLOW]
    explore = physics_trend_belief(anchor, grid)
    predict = physics_trend_belief(anchor, grid, reference)
    admitted = [anchor]
    for _ in range(1, budget):
        eligible = [index for index in sorted(remaining) if within_step(grid[current], grid[index], MAX_STEP)]
        if not eligible:
            break
        known = merge_bands([band for node in admitted if (band := evidence_band(node))])
        quantiles = np.array([-1.28155, -.52440, 0., .52440, 1.28155])
        length = np.exp(explore.means[:, eligible, None] + explore.predictive_sd()[:, eligible, None] * quantiles)
        low, high = length / (1 + TOLERANCE), length / (1 - TOLERANCE)
        gain = high - low
        for old_low, old_high in known:
            gain -= np.maximum(0., np.minimum(high, old_high) - np.maximum(low, old_low))
        choice = eligible[int(np.argmax(quality[eligible] * (explore.weights @ gain.mean(axis=-1))))]
        flow = grid[choice]
        state = status(flow)
        initial['attempts'].append((flow, state))
        initial['total_case_estimated_oil_ul'] += flow[0]
        remaining.remove(choice)
        if state in CENSOR:
            initial.update(censored=True, suggested_state=f'exploration_{state}')
            break
        current = choice
        if flow in records:
            node = records[flow]
            admitted.append(node)
            observed = (choice, math.log(node.mean_ratio), node.standard_error / node.mean_ratio)
            explore = explore.observe(*observed)
            predict = predict.observe(*observed)
    known = merge_bands([band for node in admitted if (band := evidence_band(node))])
    initial['confirmed_width_lw'] = band_width(known)
    if initial['censored']:
        return initial
    if target is None:
        return dict(initial, suggested_state='sealed_target_unavailable')
    offered = any(low <= target <= high for low, high in known)
    target_band = tuple(math.log(target * (1 + sign * TOLERANCE)) for sign in (-1, 1))
    sealed_prediction = math.exp(float(predict.weights @ predict.means[:, sealed]))
    safe_grid = tuple(flow for idx, flow in enumerate(grid) if quality[idx] >= .45)
    options = [index for index in sorted(remaining | {sealed}) if quality[index] < .45
               or 1 <= len(plan_bounded_oil_trajectory(
                   grid[current], grid[index], safe_grid, max_step_ul_min=MAX_STEP)) <= 2]
    chosen, meta = select_decoupled_target_index(predict, target_band, options, quality, grid, current,
                                                quality_mode='floor_gate', quality_floor=.45,
                                                max_step_ul_min=MAX_STEP)
    suggested = grid[chosen] if chosen is not None else None
    for hop in meta.get('trajectory', []):
        flow = tuple(hop)
        state = status(flow)
        initial['total_case_estimated_oil_ul'] += flow[0]
        initial['execution_attempts'].append((flow, state))
        if state in CENSOR:
            initial.update(censored=True, suggested_state=f'execution_{state}')
            break
    observed = records[suggested].mean_ratio if not initial['censored'] and suggested in records else None
    hit = observed is not None and abs(observed - target) <= target * TOLERANCE
    oil = initial['total_case_estimated_oil_ul']
    return dict(initial, offered=offered, hit=hit, joint_hit=hit and offered, archived_usable=observed is not None,
                predicted_relative_lw_error=abs(sealed_prediction - target) / target,
                abs_rel_err=abs(observed - target) / target if observed is not None else None,
                hit_estimated_oil_ul=oil if hit else None,
                suggested_lw=observed, suggested_flow=suggested, target_selection=meta,
                suggested_state=(initial['suggested_state'] if initial['censored'] else
                                 status(suggested) if suggested else 'no_bounded_candidate'))


def ordered_donors(chips: list[dict], experiments: Path) -> tuple[list[str], dict]:
    evidence = {}
    for chip in chips:
        name = chip['chip']
        day = re.search(r'20\d{6}', name)
        if day is None:
            raise ValueError(f'No experiment date for {name}')
        manifests = sorted((experiments / name).glob('capture_30*/frame_manifest.ndjson'))
        if not manifests and name in {CHIP_A.name, CHIP_B.name}:
            manifests = sorted((experiments / name).glob('capture_40*/frame_manifest.ndjson'))
        timestamp = None
        if manifests:
            with manifests[0].open(encoding='utf-8-sig') as stream:
                timestamp = float(json.loads(next(stream))['wall_clock_s'])
        evidence[name] = dict(day=day.group(), first_frame_epoch_s=timestamp,
                              manifest=str(manifests[0]) if manifests else None,
                              manifest_sha256=digest(manifests[0]) if manifests else None)
    for row in evidence.values():
        if row['first_frame_epoch_s'] is None and sum(other['day'] == row['day'] for other in evidence.values()) > 1:
            raise ValueError('Same-day donor order requires capture timestamps')
    return sorted(evidence, key=lambda name: (evidence[name]['day'], evidence[name]['first_frame_epoch_s'] or 0)), evidence


def metric_values(cases: list[dict]) -> dict[str, list[float]]:
    attempts = [state for row in cases for _, state in row['attempts']]
    return {
        'hit': [float(row['hit']) for row in cases],
        'joint_hit': [float(row['joint_hit']) for row in cases],
        'offered': [float(row['offered']) for row in cases],
        'archived_usable': [float(row['archived_usable']) for row in cases],
        'exploration_failure_rate': [float(state != 'usable') for state in attempts],
        'predicted_relative_lw_mae': [row['predicted_relative_lw_error'] for row in cases
                                      if row.get('predicted_relative_lw_error') is not None],
        'median_abs_rel_err': [row['abs_rel_err'] for row in cases if row.get('abs_rel_err') is not None],
        'hit_mean_estimated_oil_ul': [row['hit_estimated_oil_ul'] for row in cases
                                      if row.get('hit_estimated_oil_ul') is not None],
    }


def oil_ratios(group: list, chips: list[str], bootstrap: np.ndarray, baseline: np.ndarray | None) -> tuple[dict, np.ndarray]:
    """Resample all oil and outcome counts together at the chip level."""
    def ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
        return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)

    def triple(cases: list[dict]) -> list[float]:
        return [sum(r['total_case_estimated_oil_ul'] for r in cases), len(cases),
                sum(r['hit'] for r in cases), sum(r['joint_hit'] for r in cases)]

    totals = np.asarray([[triple(chip['cases']) for chip in run] for run in group], dtype=float)
    previous = totals if baseline is None else baseline
    pooled = totals.sum(axis=1)
    current_draws = totals[:, bootstrap].sum(axis=2)
    previous_draws = previous[:, bootstrap].sum(axis=2)
    results = {}
    for index, name in enumerate(('mean_total_estimated_oil_ul', 'amortized_oil_per_hit_ul',
                                  'amortized_oil_per_joint_hit_ul'), 1):
        values = ratio(pooled[:, 0], pooled[:, index])
        draws = ratio(current_draws[:, :, 0], current_draws[:, :, index])
        paired = draws - ratio(previous_draws[:, :, 0], previous_draws[:, :, index])
        pooled_draws = np.ma.median(np.ma.masked_invalid(draws), axis=0).compressed()
        paired_draws = np.ma.median(np.ma.masked_invalid(paired), axis=0).compressed()
        by_chip = np.ma.median(np.ma.masked_invalid(ratio(totals[:, :, 0], totals[:, :, index])), axis=0)
        per_chip = {chip: None if np.ma.is_masked(value) else float(value)
                    for chip, value in zip(chips, by_chip, strict=True)}
        worst = max((value for value in per_chip.values() if value is not None), default=None)
        results[name] = dict(
            value=float(np.median(values[np.isfinite(values)])) if np.isfinite(values).any() else None,
            scored_case_denominator_range=[int(pooled[:, 1].min()), int(pooled[:, 1].max())],
            ratio_divisor_range=[int(pooled[:, index].min()), int(pooled[:, index].max())],
            total_estimated_oil_ul_range=[float(pooled[:, 0].min()), float(pooled[:, 0].max())],
            scored_repeats=int(np.count_nonzero(np.isfinite(values))),
            bootstrap_ci95=np.quantile(pooled_draws, [.025, .975]).tolist() if len(pooled_draws) else None,
            paired_delta_ci95=np.quantile(paired_draws, [.025, .975]).tolist() if len(paired_draws) else None,
            valid_paired_bootstrap_draws=len(paired_draws), per_chip=per_chip,
            worst_chips=[chip for chip, value in per_chip.items() if value is not None and value == worst],
            unscorable_chips=[chip for chip, value in per_chip.items() if value is None],
        )
    return results, totals


def point_metrics(group: list, test: list[str], bootstrap: np.ndarray, baseline: dict | None) -> tuple[dict, dict]:
    estimate = {}
    matrices = {}
    for metric in group[0][0]['metrics']:
        reducer = np.median if metric == 'median_abs_rel_err' else np.mean
        matrix = np.array([[float(reducer(chip['metrics'][metric])) if chip['metrics'][metric] else np.nan
                            for chip in run] for run in group])
        matrices[metric] = matrix
        pooled = [[item for chip in run for item in chip['metrics'][metric]] for run in group]
        across = [float(reducer(run)) for run in pooled if run]
        previous = matrix if baseline is None else baseline[metric]
        delta = (matrix - previous)[:, bootstrap]
        counts = np.count_nonzero(np.isfinite(delta), axis=-1)
        boot = np.divide(np.nansum(delta, axis=-1), counts, out=np.full(counts.shape, np.nan), where=counts > 0)
        valid_boot = np.ma.median(np.ma.masked_invalid(boot), axis=0).compressed()
        per_chip = {name: float(np.median(values[np.isfinite(values)])) if np.isfinite(values).any() else None
                    for name, values in zip(test, matrix.T, strict=True)}
        finite = [value for value in per_chip.values() if value is not None]
        larger_better = metric in {'hit', 'joint_hit', 'offered', 'archived_usable'}
        worst = (min if larger_better else max)(finite) if finite else None
        estimate[metric] = dict(value=float(np.median(across)) if across else None,
                                scored_denominator_range=[min(map(len, pooled)), max(map(len, pooled))],
                                paired_chip_count_range=[int(np.isfinite(matrix - previous).sum(axis=1).min()),
                                                         int(np.isfinite(matrix - previous).sum(axis=1).max())],
                                paired_delta_ci95=np.quantile(valid_boot, [.025, .975]).tolist() if len(valid_boot) else None,
                                per_chip=per_chip,
                                worst_chips=[name for name, value in per_chip.items() if value == worst and value is not None],
                                unscorable_chips=[name for name, value in per_chip.items() if value is None])
    oil, totals = oil_ratios(group, test, bootstrap, None if baseline is None else baseline['oil_totals'])
    estimate.update(oil)
    matrices['oil_totals'] = totals
    return estimate, matrices


def curves(cohort: dict, experiments: Path, *, repeats: int = REPEATS, grid: tuple = COMMON_GRID,
           budget: int = BUDGET) -> dict[str, Any]:
    chips = {row['chip']: row for row in cohort['chips']}
    donors = [chip for chip in chips.values() if chip['donor_eligible']]
    if len(chips) != len(cohort['chips']) or cohort['physical_diameter_validated'] is not False:
        raise ValueError('Unique chips and unvalidated axial metrology are required')
    shapes = {chip['chip']: HistoricalShape([SteadyNode(**row['node']) for row in chip['attempts']
              if row['state'] == 'usable']) for chip in donors}
    chronology, evidence = ordered_donors(donors, experiments)
    rng = np.random.default_rng(SEED)
    permutations = [rng.permutation(chronology).tolist() for _ in range(repeats)]
    cache = {}
    models = {}
    details = []
    summary = {}
    targets = tuple(flow for flow in grid if flow != START_FLOW)
    for scope, test in (('all_outer_folds', list(chips)),
                        ('independent_non_donors', [name for name in chips if name not in shapes])):
        max_size = min(len(donors) - (name in shapes) for name in test)
        bootstrap = rng.integers(len(test), size=(3000, len(test)))
        for mode, orders in (('nested_random', permutations), ('chronological', [chronology])):
            points = []
            baseline = None
            for size in range(max_size + 1):
                group = []
                for repeat, order in enumerate(orders):
                    per_chip = []
                    for name in test:
                        selected = tuple(sorted(donor for donor in [item for item in order if item != name][:size]))
                        key = (name, selected)
                        if key not in cache:
                            if selected not in models:
                                models[selected] = (
                                    TransitionReference([shapes[donor] for donor in selected]),
                                    quality_profile([chips[donor] for donor in selected], grid),
                                )
                            reference, quality = models[selected]
                            cache[key] = [replay(chips[name], flow, reference, quality, grid=grid, budget=budget)
                                          for flow in targets]
                        cases = cache[key]
                        detail = dict(scope=scope, mode=mode, N=size, repeat=repeat, chip=name, donors=selected,
                                      case_count=len(cases), cases=cases, metrics=metric_values(cases))
                        details.append(detail)
                        per_chip.append(detail)
                    group.append(per_chip)
                metrics, current = point_metrics(group, test, bootstrap, baseline)
                if baseline is None:
                    baseline = current
                points.append(dict(N=size, denominator_per_repeat=len(test) * len(targets), metrics=metrics))
            summary[f'{scope}/{mode}'] = points
    attempts = Counter(row['state'] for chip in chips.values() for row in chip['attempts'])
    return dict(chip_groups=len(chips), donors_eligible=len(donors), archive_attempts=sum(attempts.values()),
                archive_outcomes=dict(attempts), physical_diameter_validated=False, hardware_operations=0,
                measurement='archived axial L/W only; no hold or physical-diameter qualification',
                denominator='all sealed flow slots per fixed test scope, including failures and unattempted slots',
                attribution='retrospective acquisition-order expansion, not prospective deployment at the test date',
                chronology=chronology, chronology_evidence=evidence, seed=SEED, repetitions=repeats,
                grid=grid, sealed_flows=targets, budget_including_anchor=budget,
                oil_estimate='60 s per attempted setting including the required anchor and execution hops through '
                             'the first censored hop. A missing archived response retains its attempted dwell proxy. '
                             'This is a replay exposure model rather than the volume delivered by an archived pump.',
                continuous_denominators='forecast error uses reached, measured sealed slots; executed error uses '
                                        'archived usable selected slots; bootstrap is paired by chip',
                tolerance_relative_lw=TOLERANCE, summary=summary, details=details)


def expanded_cohort(original: dict) -> dict:
    chips = [dict(chip) for chip in original['chips']]
    inputs = dict(original['source_sha256'])
    for chip in chips:
        if chip['chip'] == 'private_chip_20261120_170615':
            chip['note'] = ('Explicit test-only assignment in build_quality_calibration_cohort.collect. '
                            'Four conditional optical nodes support retrospective testing. '
                            'No donor release found; keep the fixed test-only role.')
    for path in (CHIP_A, CHIP_B):
        review_path = path / 'private_survey_review.json'
        review = read(review_path)
        inputs.update(hashes([review_path]))
        attempts = []
        for stage, record in zip(archived_stages(path), review.get('attempts', review.get('ordered_attempts')),
                                 strict=True):
            check = stage.precheck()
            air = path == CHIP_A and stage.phase == 'target_0'
            periods_path = stage.capture / 'online/online_periods.ndjson'
            start = stage.metadata['observation_started_monotonic']
            end = stage.metadata['observation_finished_monotonic']
            with periods_path.open(encoding='utf-8-sig') as stream:
                windows = [period for line in stream if line.strip() and
                           end - 60.1 <= (period := json.loads(line))['window_start'] < end
                           and start <= period['window_start']
                           # Observer windows are tagged with the requested setpoints.
                           # The node's flow below remains the session's actual readback.
                           and np.allclose((period['q1'], period['q2']),
                                           (stage.metadata['q1_ul_min'], stage.metadata['q2_ul_min']),
                                           rtol=0., atol=.05)]
            source_pass = (record['qualified_tail_windows'] == 6 if path == CHIP_A
                           else record['passes_candidate_screen'])
            accepted = (source_pass and len(windows) == 6 and
                        all(w['complete'] and w['valid_frames'] >= .9 * w['reviewed_frames']
                            and w['mean_length_px'] is not None and w['mean_length_px'] > 0 for w in windows))
            centered = check['status'] == 'centered' and check['feedback_allowed']
            eligible = accepted and centered and not air
            flow = min(GRID, key=lambda key: abs(key[0] - stage.readback[0]))
            if not np.allclose(flow, stage.readback, rtol=0., atol=.05):
                raise ValueError(f'Off grid archived readback {stage.readback}')
            state = ('excluded_air' if air else 'geometry_excluded' if not centered
                     else 'usable' if eligible else 'measurement_unresolved')
            selected_hashes = hashes([stage.frame_path(row) for row in stage.selected])
            wall_sources = hashes([stage.frame_path(row) for row in evenly_spaced(stage.tail, 9)])
            inputs.update({**selected_hashes, **wall_sources, **hashes([
                stage.geometry_path, periods_path, stage.capture / 'session_summary.json',
                stage.capture / 'frame_manifest.ndjson',
            ])})
            node = None
            if eligible:
                values = [win['mean_length_px'] / check['span_px'] for win in windows]
                node = asdict(SteadyNode(chip=path.name, domain='source axial L/W', flow=flow,
                                        mean_ratio=float(np.mean(values)), quality_scope='unvalidated_optical_candidate',
                                        standard_error=max(1e-6, float(np.std(values, ddof=1) / math.sqrt(len(values)))),
                                        source_sha256=tuple(sorted(set(selected_hashes.values())))))
            attempts.append(dict(flow=flow, recorded_flow=stage.readback, state=state, node=node,
                                 source=str(review_path), stage=stage.phase, geometry=check,
                                 wall_frame_source_sha256=wall_sources,
                                 archived_coverage=record['tail_coverage'], condition_screen=accepted,
                                 qualified_archive_period_count=sum(
                                     w['complete'] and w['valid_frames'] >= .9 * w['reviewed_frames']
                                     and w['mean_length_px'] is not None for w in windows),
                                 archived_conditional_dimension_scope='retained in source review; no physical validation'))
        # A retest and the air stage share a setpoint. Keep the air attempt in the audit and
        # use the explicit retest for the sealed target slot.
        attempts = sorted(attempts, key=lambda row: row['state'] != 'excluded_air')
        qualifying = len({row['flow'] for row in attempts if row['state'] == 'usable'})
        chips.append(dict(chip=path.name, donor_eligible=qualifying >= 2, attempts=attempts,
                          qualifying_flow_count=qualifying, donor_min_distinct_flows=2,
                          note='Archived axial replay admission requires rigid geometry, a non-air stage, '
                               'six accepted windows and two distinct nodes for an interpolating donor shape.'))
    return dict(original, chips=chips, source_sha256=inputs)


def feedback_preview(original: dict, expanded: dict, experiments: Path) -> dict:
    donors = {chip['chip']: chip for chip in original['chips'] if chip['donor_eligible']}
    order, chronology = ordered_donors(list(donors.values()), experiments)
    metrology = 'archived_axial_lw_v1'
    held_out = [chip['chip'] for chip in original['chips'] if not chip['donor_eligible']]
    results = {}
    for name, cohort in (('original', original), ('expanded', expanded)):
        lookup = {chip['chip']: chip for chip in cohort['chips']}
        extra = sorted(chip['chip'] for chip in cohort['chips'] if chip['donor_eligible'] and chip['chip'] not in donors)
        parent_donors = order if extra else order[:-1]
        added = extra or order[-1:]
        evidence = []
        for chip in added:
            for row in lookup[chip]['attempts']:
                if row['state'] in CENSOR or row['state'] == 'excluded_air':
                    continue
                node = row.get('node')
                quality = EvidenceQuality.QUALIFIED_RESPONSE if node else EvidenceQuality.MEASUREMENT_UNRESOLVED
                evidence.append(OriginalEvidence(chip, digest(Path(row['source'])), metrology, tuple(row['flow']),
                                                 quality, node['mean_ratio'] if node else None))
        aggregate = assemble_feedback(evidence, metrology_version=metrology, held_out_chips=held_out)
        evaluation = {}
        for version, names in (('G_0', parent_donors), ('G_1', [*parent_donors, *added])):
            histories = [lookup[chip] for chip in names]
            reference = TransitionReference([HistoricalShape([SteadyNode(**row['node']) for row in chip['attempts']
                                                               if row['state'] == 'usable']) for chip in histories])
            prior = quality_profile(histories)
            evaluation[version] = {chip: [replay(lookup[chip], target, reference, prior) for target in TARGET_FLOWS]
                                   for chip in held_out}
        parent, child = ({chip: 1. - np.mean([row['hit'] for row in cases])
                          for chip, cases in evaluation[version].items()} for version in ('G_0', 'G_1'))
        results[name] = promotion_gate(parent_version='G_0', candidate_version='G_1', frozen_chips=held_out,
                                       parent_losses=parent, candidate_losses=child, tolerance=0.)
        results[name].update(cases=evaluation, parent_donors=parent_donors, candidate_added_donors=added,
                             evidence=[asdict(row) for row in evidence], equal_chip_feedback=aggregate)
    return dict(replay_only=True, physical_diameter_validated=False, chronological_evidence=chronology,
                frozen_holdout=held_out, gate_loss='1 − hit rate over all sealed target slots, penalizing missing slots',
                executions=results, expanded_note='Original holdout is frozen for both versions. If newly screened '
                'donors are unavailable, replay the final already eligible historical addition.')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, default=DEFAULT_COHORT)
    parser.add_argument('--experiments', type=Path, default=DEFAULT_EXPERIMENTS)
    parser.add_argument('--repeats', type=int, default=REPEATS)
    args = parser.parse_args()
    output = OUTPUT
    if output.exists():
        raise FileExistsError(output)
    cohort = json.loads(args.cohort.read_text(encoding='utf-8-sig'))
    attempts = [row for chip in cohort['chips'] for row in chip['attempts']]
    observed = (len(cohort['chips']), sum(c['donor_eligible'] for c in cohort['chips']),
                len(attempts), sum(row['state'] == 'usable' for row in attempts))
    if observed != (12, 7, 60, 41):
        raise ValueError(f'Frozen cohort count mismatch: {observed}')
    output.mkdir(exist_ok=False)
    expanded = expanded_cohort(cohort)
    write(output / 'expanded_cohort_20261205.json', expanded)
    write(output / 'versioned_feedback_replay.json', feedback_preview(cohort, expanded, args.experiments))
    summary = {}
    with (output / 'per_chip.ndjson').open('x', encoding='utf-8') as stream:
        for name, source in (('original', cohort), ('expanded', expanded)):
            for grid_name, grid, budgets in (('common', COMMON_GRID, (1, 2, 3)), ('wide', GRID, (1, 2, 3))):
                for budget in budgets:
                    key = f'{name}/{grid_name}/B{budget}'
                    result = curves(source, args.experiments, repeats=args.repeats, grid=grid, budget=budget)
                    for row in result.pop('details'):
                        stream.write(json.dumps(dict(cohort_grid_budget=key, **row), allow_nan=False) + '\n')
                    summary[key] = result
                    print(key, flush=True)
    write(output / 'summary.json', summary)
    seal(output, code=[Path(__file__), ROOT / 'tools/offline_sprint_vision.py', ROOT / 'tools/offline_sprint_io.py',
                      ROOT / 'tools/build_quality_calibration_cohort.py',
                      ROOT / 'backend/vision/rectified_measurement.py',
                      ROOT / 'backend/pid_control/model_library/versioned_feedback.py',
                      ROOT / 'backend/pid_control/model_library/decoupled_quality_mpc.py'],
         inputs={**expanded['source_sha256'], **hashes([args.cohort, SCALE_FILE])})
    print(output)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
