"""Repeated private specialization and feedback evaluation on held-out chips.

Repeated splits reuse recorded data and are not independent new experiments.
No controller, camera or pump is constructed. Hyperparameters stay frozen.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.pid_control.model_library import chip_specialization as cs
from backend.pid_control.model_library.controlled_dynamics import DynamicsSpec
from backend.pid_control.model_library.framework_evolution import evolve_framework
from backend.pid_control.model_library.models import digest
from backend.pid_control.model_library.trajectory_learning import RecordedSequence


def private_split(records: list[RecordedSequence], seed: int) -> dict:
    """The same validation/query captures are used for both adaptation budgets."""
    if len(records) < 4 or len({s.source_session for s in records}) != len(records):
        raise ValueError("four distinct captures required")
    rows = sorted(records, key=lambda s: s.source_session)
    order = np.random.default_rng(seed).permutation(len(rows)).tolist()
    return dict(adaptation=[rows[i] for i in order[:2]], validation=[rows[order[-2]]],
                query=rows[order[-1]], unused=[rows[i] for i in order[2:-2]])


@contextmanager
def cached_features():
    """Memoize immutable input-derived arrays only within this offline runner."""
    original = cs.trajectory_features
    cache = {}
    def feature(sequence, end_s, spec, *, known_through_s):
        key = (sequence.version, digest(asdict(spec)), float(end_s), float(known_through_s))
        if key not in cache:
            values = original(sequence, end_s, spec, known_through_s=known_through_s)
            values.setflags(write=False)
            cache[key] = values
        return cache[key]
    cs.trajectory_features = feature
    try:
        yield cache
    finally:
        cs.trajectory_features = original


def local_coefficients(records, prefix):
    """Private-only fixed linear/tau30 baseline; no shared fitted parameters."""
    p, n = np.eye(2) * .001, np.zeros(2)
    for s in records:
        x, y = cs._arrays(s, DynamicsSpec(), prefix)
        if len(y) < 3:
            raise ValueError("three private baseline windows required")
        p += x.T @ x / len(y)
        n += x.T @ y / len(y)
    return np.linalg.solve(p, n)


def score_query(model, query, local_coef):
    rows = []
    for end, value in zip(query.end_times_s, query.lengths_px):
        if end <= query.baseline_end_s or value is None:
            continue
        prediction = cs.predict_chip(model, query, end, known_through_s=end)
        truth = math.log(value/query.baseline_px)
        local = float(cs.trajectory_features(query, end, DynamicsSpec(), known_through_s=end) @ local_coef)
        rows.append(dict(end_s=end, error=prediction["prediction_log_ratio"]-truth,
                         local_error=local-truth, hold_error=-truth,
                         supported=prediction["model_supported"] and prediction["prediction_bounded"]))
    if not rows:
        raise ValueError("query capture has no valid windows")
    mse = lambda key: float(np.mean([r[key]**2 for r in rows]))
    supported = [r for r in rows if r["supported"]]
    return dict(query_log_mse=mse("error"), local_log_mse=mse("local_error"), hold_log_mse=mse("hold_error"),
                supported_pipeline_log_mse=float(np.mean([r["error"]**2 if r["supported"] else r["hold_error"]**2 for r in rows])),
                supported_query_log_mse=float(np.mean([r["error"]**2 for r in supported])) if supported else None,
                supported_hold_log_mse=float(np.mean([r["hold_error"]**2 for r in supported])) if supported else None,
                supported_windows=len(supported), query_windows=len(rows), predictions=rows)


def summarize(rows):
    """Equal-chip outer averages, not independent-window confidence intervals."""
    if not rows:
        return dict(cases=0)
    chips = sorted({r["chip"] for r in rows})
    def mean(key):
        return float(np.mean([np.mean([r[key] for r in rows if r["chip"] == c]) for c in chips]))
    supported = [r for r in rows if r["supported_query_log_mse"] is not None]
    def supported_mean(key):
        groups = sorted({r["chip"] for r in supported})
        return float(np.mean([np.mean([r[key] for r in supported if r["chip"] == c]) for c in groups])) if groups else None
    return dict(cases=len(rows), chips=len(chips), query_log_rmse=math.sqrt(mean("query_log_mse")),
                local_log_rmse=math.sqrt(mean("local_log_mse")), hold_log_rmse=math.sqrt(mean("hold_log_mse")),
                supported_pipeline_log_rmse=math.sqrt(mean("supported_pipeline_log_mse")),
                adaptation_fitted_cases=sum(r["adaptation_fitted"] for r in rows),
                insufficient_private_cases=sum(not r["adaptation_fitted"] for r in rows),
                beats_local_cases=sum(r["query_log_mse"] < r["local_log_mse"] for r in rows),
                beats_hold_cases=sum(r["query_log_mse"] < r["hold_log_mse"] for r in rows),
                validation_passes=sum(r["validation_passed"] for r in rows),
                supported_fraction=float(sum(r["supported_windows"] for r in rows)/sum(r["query_windows"] for r in rows)),
                supported_query_log_rmse=math.sqrt(supported_mean("supported_query_log_mse")) if supported else None,
                supported_hold_log_rmse=math.sqrt(supported_mean("supported_hold_log_mse")) if supported else None)


def evaluate_case(shared, split, shots, prefix):
    adaptation = split["adaptation"][:shots]
    try:
        model = cs.specialize_chip(shared, adaptation, through_s=prefix)
    except ValueError as exc:
        if str(exc) != "three observed private windows per capture required":
            raise
        query = split["query"]
        rows = [dict(end_s=end, error=-math.log(v/query.baseline_px),
                     local_error=-math.log(v/query.baseline_px), hold_error=-math.log(v/query.baseline_px), supported=False)
                for end,v in zip(query.end_times_s,query.lengths_px) if end > query.baseline_end_s and v is not None]
        hold = float(np.mean([r["hold_error"]**2 for r in rows]))
        return dict(chip=query.chip_group, adaptation_sessions=[s.source_session for s in adaptation],
                    validation_sessions=[s.source_session for s in split["validation"]], query_session=query.source_session,
                    validation_passed=False, validation_log_rmse=None, shared_version=shared["version"],
                    private_version=None, selected_spec=None, shots=shots, prefix_s=prefix,
                    adaptation_fitted=False, failure_reason=str(exc),
                    query_log_mse=hold, local_log_mse=hold, hold_log_mse=hold,
                    supported_pipeline_log_mse=hold, supported_query_log_mse=None, supported_hold_log_mse=None,
                    supported_windows=0, query_windows=len(rows), predictions=rows)
    validation = cs.validate_chip(model, split["validation"])
    query = split["query"]
    assert query.chip_group not in shared["training_chips"]
    assert not ({query.source_session} | {s.source_session for s in split["validation"]}) & set(model["adaptation_sessions"])
    score = score_query(model, query, local_coefficients(adaptation, prefix))
    return dict(chip=query.chip_group, adaptation_sessions=model["adaptation_sessions"],
                validation_sessions=validation["validation_sessions"], query_session=query.source_session,
                validation_passed=validation["passed"], validation_log_rmse=validation["log_rmse"],
                shared_version=shared["version"], private_version=model["version"],
                adaptation_fitted=True, failure_reason=None,
                selected_spec=model["candidates"][0]["spec"], shots=shots, prefix_s=prefix, **score)


def run_rounds(members, seeds, output, progress=print):
    chips = sorted({s.chip_group for s in members})
    if len(chips) < 4 or any(sum(s.chip_group == c for s in members) < 4 for c in chips):
        raise ValueError("four or more chip tasks with four captures each required")
    output.mkdir(parents=True, exist_ok=False)
    def write(name, value):
        with (output/name).open("x", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    records, generations, lineages = [], [], []
    with cached_features() as cache:
        full = {c: cs.train_shared_framework([s for s in members if s.chip_group != c]) for c in chips}
        for round_index, seed in enumerate(seeds):
            for chip_index, chip in enumerate(chips):
                private = [s for s in members if s.chip_group == chip]
                split = private_split(private, seed + chip_index*100003)
                for shots in (1, 2):
                    for prefix in (60., 120., 300.):
                        records.append(dict(round=round_index, seed=seed, **evaluate_case(full[chip], split, shots, prefix)))
            progress(json.dumps(dict(stage="private_round", round=round_index, seed=seed, cases=len(records))), flush=True)
        # Feedback adds captures from the three donor chips; the target chip
        # stays unseen at every generation. No fifth compatible chip exists.
        for round_index, seed in enumerate(seeds[:6]):
            for chip_index, chip in enumerate(chips):
                split = private_split([s for s in members if s.chip_group == chip], seed + chip_index*100003)
                donor_pools = []
                for donor_index, donor in enumerate(c for c in chips if c != chip):
                    rows = sorted([s for s in members if s.chip_group == donor], key=lambda s: s.source_session)
                    order = np.random.default_rng(seed + chip_index*100003 + donor_index*701).permutation(len(rows))
                    donor_pools.append([rows[i] for i in order])
                training = [pool[0] for pool in donor_pools]
                shared = cs.train_shared_framework(training)
                for generation in range(4):
                    generations.append(dict(round=round_index, seed=seed, generation=generation,
                        shared_training_chips=shared["training_chips"], shared_training_records=len(training),
                        **evaluate_case(shared, split, 2, 300.)))
                    if generation < 3:
                        feedback = [pool[generation+1] for pool in donor_pools]
                        assert all(s.chip_group != chip for s in feedback)
                        next_version = evolve_framework(shared, training, feedback,
                            reserved_validation_sessions=tuple(s.source_session for s in
                                [*split["adaptation"], *split["validation"], split["query"], *split["unused"]]))
                        lineages.append(dict(round=round_index, chip=chip, generation=generation+1,
                                             **next_version["feedback"], next_version=next_version["framework"]["version"]))
                        training += feedback
                        shared = next_version["framework"]
            progress(json.dumps(dict(stage="feedback_round", round=round_index, cases=len(generations))), flush=True)
        grouped = [dict(shots=shots, prefix_s=prefix,
                        **summarize([r for r in records if r["shots"] == shots and r["prefix_s"] == prefix]))
                   for shots in (1, 2) for prefix in (60., 120., 300.)]
        evolution = [dict(generation=generation,
                          **summarize([r for r in generations if r["generation"] == generation]))
                     for generation in range(4)]
        pairs = []
        for r in generations:
            if r["generation"] != 3:
                continue
            first = next(a for a in generations if a["round"] == r["round"] and a["chip"] == r["chip"] and a["generation"] == 0)
            pairs.append(dict(round=r["round"], chip=r["chip"], old_mse=first["query_log_mse"],
                              new_mse=r["query_log_mse"], improved=r["query_log_mse"] < first["query_log_mse"]))
        result = dict(private_rounds=len(seeds), feedback_rounds=min(6,len(seeds)), chips=chips,
                      private_cases=len(records), feedback_cases=len(generations), private_summary=grouped,
                      feedback_summary=evolution, feedback_pairs=pairs,
                      feedback_improved_pairs=sum(p["improved"] for p in pairs),
                      cached_feature_arrays=len(cache), raw_new_experiments=0,
                      independent_new_chip_count=len(chips), confidence_intervals_calibrated=False,
                      synthetic_training_samples=0, control_authorized=False, hardware_operations=0)
    write("private_cases.json", records)
    write("feedback_cases.json", generations)
    write("feedback_lineages.json", lineages)
    write("results.json", result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequences", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--seed", type=int, default=20261113)
    args=parser.parse_args(argv)
    if not 1 <= args.rounds <= 20:
        parser.error("one to twenty recorded-data rounds required")
    rows=[RecordedSequence(**s) for s in json.loads(args.sequences.read_text(encoding="utf-8"))["sequences"]]
    hashes=cs.verify_sequence_sources(rows)
    groups=defaultdict(list)
    for s in rows:
        groups[(s.measurement_domain,s.quality_scope)].append(s)
    eligible=[(key,value) for key,value in groups.items() if len({s.chip_group for s in value}) >= 4
              and all(sum(s.chip_group == c for s in value) >= 4 for c in {s.chip_group for s in value})]
    if len(eligible) != 1:
        raise ValueError("select a single compatible four-chip cohort before running")
    key,members=eligible[0]
    repo=Path(__file__).resolve().parents[1]
    files=[Path(__file__), *[repo/'backend/pid_control/model_library'/name for name in
           ('chip_specialization.py','framework_evolution.py','controlled_dynamics.py','trajectory_learning.py',
            'models.py','neural_prior.py','recorded_experts.py')]]
    code={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    start=perf_counter()
    result=run_rounds(members,list(range(args.seed,args.seed+args.rounds)),args.output)
    for p in files:
        dest=args.output/'frozen_source'/p.relative_to(repo)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(p.read_bytes())
    protocol=dict(seeds=list(range(args.seed,args.seed+args.rounds)), cohort=list(key),
        input_records=len(rows), admitted_cohort_records=len(members), excluded_cohort_records=len(rows)-len(members),
        source_sha256=hashes, code_sha256=code, input_file_sha256=hashlib.sha256(args.sequences.read_bytes()).hexdigest(),
        model_settings="unchanged production research defaults: 12 stable dynamic hypotheses; no query-driven tuning",
        private_baseline="private-only linear tau30 delay0, ridge0.001, equal capture weight",
        query="entire independent capture, same query and validation across adaptation budgets",
        feedback="four generations, donor captures only; target chip excluded at every generation",
        representativeness="retrospective re-splits of four candidate chip tasks, not newly collected experiments",
        prediction_kind="recorded-input-conditioned response prediction; not a real closed-loop control test",
        missing_private_windows="record failed adaptation; report initial-baseline hold forecast as operational fallback",
        genuinely_new_donor_then_fifth_unseen_chip_test="insufficient compatible chip tasks",
        physical_size_validated=False,hardware_operations=0)
    (args.output/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    unchanged=hashes==cs.verify_sequence_sources(rows) and code=={
        str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    if not unchanged:
        raise ValueError("source changed; completion withheld")
    (args.output/'completion.json').write_text(json.dumps(dict(completed=True,source_unchanged=True,
        elapsed_s=perf_counter()-start,private_cases=result['private_cases'],feedback_cases=result['feedback_cases'],
        hardware_operations=0),indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
