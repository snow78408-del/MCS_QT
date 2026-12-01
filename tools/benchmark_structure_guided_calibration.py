"""Replay a structure-guided second calibration action against a private-only design."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
from itertools import combinations, product
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library.chip_specialization import verify_sequence_sources
from backend.pid_control.model_library.local_structure import (
    HISTORICAL_STRUCTURE_SHARE, STRUCTURES, LocalStructureExperts, fit_private, select_structure,
)
from backend.pid_control.model_library.trajectory_learning import RecordedSequence
from backend.vision.review_dataset import sha256
from tools.benchmark_private_structure_mpc import MAX_STEP, TOLERANCE, end_flow, replayable, select_action, tail_windows


def change(start: tuple[float, float], final: tuple[float, float]) -> tuple[float, float]:
    return math.log((final[0] / final[1]) / (start[0] / start[1])), math.log(sum(final) / sum(start))


def select_probe(start, anchor, candidates, *, separate_total: bool, control_flows=()):
    """Use pump coordinates only. Both arms prefer an independent excitation."""
    a_ratio, a_total = change(start, anchor)
    scores = {}
    for q in candidates:
        ratio, total = change(start, q)
        area = abs(a_ratio * total - a_total * ratio)
        scores[q] = (area, abs(ratio) <= .02 and abs(total) >= .05, math.hypot(ratio, total))
    max_area = max(score[0] for score in scores.values())

    def key(q):
        area, interpretable, movement = scores[q]
        if separate_total and control_flows:
            local = change(start, q)
            distances = [math.dist(local, change(start, target_flow)) for target_flow in control_flows]
            coverage = mean(math.exp(-.5 * (distance / .30)**2) for distance in distances)
            # Candidate controls are known settings only. Held optical results
            # do not enter input coverage or the probe score.
            return not (area >= .5 * max_area), -area * (.5 + .5 * coverage), movement, q
        # Preserve practical independence while preferring a direct test of the
        # ratio-only model when compatible historical evidence suggests one.
        priority = separate_total and interpretable and area >= .5 * max_area and max_area > 0.
        return not priority, -area, movement, q

    return min(scores, key=key)


def independent_flow_opinion(opinions) -> tuple[bool, int]:
    ratios = []
    for scores in opinions.values():
        one = [v for structure, v in scores.items() if not structure.independent_flows]
        two = [v for structure, v in scores.items() if structure.independent_flows]
        if one and two:
            ratios.append(min(two) / max(min(one), 1e-9))
    return bool(ratios and median(ratios) < 1.), len(ratios)


def _masked(capture):
    return replace(capture, lengths_px=(None,) * len(capture.end_times_s))


def run(records: list[RecordedSequence]) -> dict:
    sources = defaultdict(list)
    for capture in records:
        sources[capture.measurement_domain, capture.quality_scope].append(capture)
    output = []
    mechanisms = []
    bank_cache = {}
    for domain, group in sorted(sources.items()):
        paths = defaultdict(list)
        for capture in group:
            current = tuple(capture.initial_flow)
            q = end_flow(capture)
            tail = tail_windows(capture)
            if len(tail) != 6:
                continue
            ratio, total = change(current, q)
            if abs(ratio) <= .02 and abs(total) >= .05:
                mechanisms.append(dict(domain=domain, chip=capture.chip_group, record=capture.sequence_id,
                                       start=current, destination=q, change_log_ratio=ratio, change_log_total=total,
                                       median_length_change_pct=100 * (median(tail) - 1.), relative_tail=tail))
            if max(abs(a-b) for a, b in zip(current, q)) <= MAX_STEP:
                paths[capture.chip_group, current].append(capture)
        for (chip, start), available in sorted(paths.items()):
            # Keep separate start captures without ambiguous replicate weighting.
            settings = {end_flow(capture): capture for capture in available}
            if len(settings) != len(available) or len(settings) < 5:
                continue
            donors = tuple(s for s in group if s.chip_group != chip)
            if not donors:
                continue
            bank_key = (domain, chip)
            if bank_key not in bank_cache:
                bank_cache[bank_key] = LocalStructureExperts(donors)
            bank = bank_cache[bank_key]
            for held in combinations(sorted(settings), 2):
                pool = sorted(set(settings) - set(held))
                fixed_water = [q for q in pool if q[1] == start[1]]
                if not fixed_water:
                    continue
                anchor = min(fixed_water, key=lambda q: (abs(q[0] - start[0]), q))
                first = settings[anchor]
                hint, donor_count = independent_flow_opinion(bank.opinions((first,)))
                choices = [q for q in pool if q != anchor]
                probes = {name: select_probe(start, anchor, choices, separate_total=separate)
                          for name, separate in (('private', False), ('public', hint))}
                probes['private_control_region'] = select_probe(start, anchor, choices, separate_total=True,
                                                               control_flows=held)
                probes['public_control_region'] = select_probe(start, anchor, choices, separate_total=hint,
                                                              control_flows=held)
                query = [_masked(settings[q]) for q in held]
                truth = {q: tail_windows(settings[q]) for q in held}
                terminal = {q: median(tail) for q, tail in truth.items()}
                terminal[start] = 1.
                goals = sorted(set(v for q, v in terminal.items() if q != start and abs(1. / v - 1.) > TOLERANCE))
                if not goals:
                    continue
                for sampling in ('common', *probes):
                    probe = probes.get(sampling)
                    cal = (first,) if probe is None else (first, settings[probe])
                    fits = [fit for s in STRUCTURES if (fit := fit_private(cal, s)) is not None]
                    options = bank.opinions(cal)
                    for use_public_model, target in product((False, True), goals):
                        share = HISTORICAL_STRUCTURE_SHARE if use_public_model else 0.
                        model = select_structure(fits, options, historical_share=share)
                        selected = select_action(model, start, query, target)
                        error = abs(terminal[selected] / target - 1.)
                        stable = {q for q, tail in truth.items() if all(abs(v / target - 1.) <= TOLERANCE for v in tail)}
                        output.append(dict(chip=chip, start=start, reserve=held, common_probe=anchor,
                                           chosen_probe=probe, sampling=sampling, public_model=use_public_model,
                                           calibrated_responses=len(cal), calibration=[c.sequence_id for c in cal],
                                           expert_input_hint=hint, compared_donors=donor_count, structure=asdict(model.structure),
                                           target_relative_length=target, selected_flow=selected, error_fraction=error,
                                           endpoint_hit=error <= TOLERANCE, sustained_hit=selected in stable,
                                           sustained_possible=bool(stable)))
    summary = []
    sampling_modes = ('common', 'private', 'public', 'private_control_region', 'public_control_region')
    for sampling, public_model in product(sampling_modes, (False, True)):
        rows = [r for r in output if (r['sampling'], r['public_model']) == (sampling, public_model)]
        if rows:
            summary.append(dict(sampling=sampling, public_model=public_model, cases=len(rows),
                                chips=len({r['chip'] for r in rows}),
                                endpoint_hits=sum(r['endpoint_hit'] for r in rows),
                                sustained_hits=sum(r['sustained_hit'] for r in rows),
                                sustained_possible=sum(r['sustained_possible'] for r in rows),
                                mean_abs_endpoint_error_pct=100 * mean(r['error_fraction'] for r in rows)))
    return dict(summary=summary, matched_ratio_transitions=mechanisms, cases=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = json.loads(args.corpus.read_bytes())['sequences']
    captures = [s for r in raw if replayable(s := RecordedSequence(**r))]
    report = dict(corpus_sha256=sha256(args.corpus), source_sha256=verify_sequence_sources(captures),
                  scopes='Whole-chip leave-out experts and sealed action endpoints. Optical axial length only.',
                  relative_tolerance=TOLERANCE, hardware_operations=0, **run(captures))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report['summary'], indent=2))


if __name__ == '__main__':
    main()
