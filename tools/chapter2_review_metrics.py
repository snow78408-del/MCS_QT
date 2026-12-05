"""Scoring for the expanded historical optics audit."""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def measurements(matches):
    signed_errors = np.array([m["signed_relative_length_error"] for m in matches])
    length_errors = abs(signed_errors)
    return dict(
        matched=len(matches),
        endpoint_mae_px=float(np.mean([m["endpoint_mae_px"] for m in matches])) if matches else None,
        length_signed_rel_mean=float(signed_errors.mean()) if matches else None,
        length_abs_rel_median=float(np.median(length_errors)) if matches else None,
        length_abs_rel_p90=float(np.percentile(length_errors, 90)) if matches else None,
        length_abs_rel_p95=float(np.percentile(length_errors, 95)) if matches else None,
        within_10pct=int(np.count_nonzero(length_errors <= .10 + 1e-12)),
        above_20pct=int(np.count_nonzero(length_errors > .20 + 1e-12)),
    )


def strict_metrics(rows, *, exact_only=True):
    """Keep scoped zero-reference frames separate from fully reviewed negatives."""
    errors, zero_bad, zero_unknown, zero_submitted = 0, 0, 0, 0
    exact_frames = strict = verified_zero = verified_zero_submitted = 0
    references = submitted = zero = 0
    matches = []
    for scored, exact in rows:
        score = scored["score"]
        count = score["reference_count"]
        n = len(scored["proposals"])
        if not count:
            zero += 1
            zero_bad += bool(scored["bad"])
            zero_unknown += bool(scored["unknown"])
            zero_submitted += bool(n)
            verified_zero += bool(scored["zero_reference_scope"])
            verified_zero_submitted += bool(scored["zero_reference_scope"] and n)
        if exact_only and not exact:
            continue
        if not count:
            continue
        references += count
        submitted += n
        exact_frames += 1
        matches.extend(score["matches"])
        err = [abs(m["signed_relative_length_error"]) for m in score["matches"]]
        errors += (n - len(err)) + sum(e > .15 + 1e-12 for e in err)
        strict += bool(
            len(err) >= 0.8 * count and n == len(err) and not scored["bad"] and not scored["unknown"]
            and scored["length_relative_error"] is not None and scored["length_relative_error"] <= .1
            and max(err, default=1) <= .15 + 1e-12
        )
    matched = measurements(matches)
    return dict(
        measured_reference_frames=exact_frames, strict_clean_frames=strict, measured_reference_drops=references,
        measured_submitted_drops=submitted, measurements=matched, bad_or_unknown_frames=sum(
            bool(scored["bad"] or scored["unknown"]) for scored, _ in rows
        ),
        measurement_recall=matched["within_10pct"] / references if references else None,
        measurement_precision=matched["within_10pct"] / submitted if submitted else None,
        submitted_unmatched_or_above_15pct=errors,
        zero_reference_frames=zero, zero_reference_submitted_frames=zero_submitted,
        zero_reference_bad_frames=zero_bad, zero_reference_unknown_frames=zero_unknown,
        fully_scoped_zero_reference_frames=verified_zero,
        fully_scoped_zero_reference_submitted_frames=verified_zero_submitted,
    )


def paired_submissions(records, before, after):
    partitions = defaultdict(list)
    for record in records:
        old, new = (
            {tuple(m["reference"]): m for m in record["arms"][name]["score"]["matches"]}
            for name in (before, after)
        )
        for ref in sorted(old.keys() | new.keys()):
            for arm, matches in ((before, old), (after, new)):
                if ref in matches:
                    common = ref in old and ref in new
                    key = "common" if common else "new_only" if arm == after else "old_only"
                    partitions[(key, arm)].append(matches[ref])
    return {
        name: {arm: measurements(partitions[name, arm]) for arm in arms}
        for name, arms in (("common", (before, after)), ("old_only", (before,)), ("new_only", (after,)))
    }


def paired_endpoint_report(rows):
    flat = [p for group in rows.values() for p in group]
    if not flat:
        return {}
    ref = np.array([p["reference"] for p in flat])
    refs = np.ptp(ref, axis=1)
    variants = {}
    length = {}
    for name in ("raw", "local_mlp", "cnn_multi", "fusion"):
        pairs = np.asarray([p[name] for p in flat])
        length[name] = abs(np.ptp(pairs, axis=1) / refs - 1)
        variants[name] = dict(
            endpoint_mae_px=float(abs(pairs - ref).mean()),
            axial_p95_pct=float(100 * np.percentile(length[name], 95)),
            changed=int(np.count_nonzero(np.any(~np.isclose(pairs, [p["raw"] for p in flat]), axis=1))),
        )
    result = dict(pairs=len(flat), clusters=len(rows), by_arm=variants)
    if len(rows) >= 2:
        offsets = np.cumsum([0, *(len(group) for group in rows.values())])
        rng = np.random.default_rng(20261203)
        deltas = defaultdict(list)
        for sampled in rng.integers(0, len(rows), size=(1000, len(rows))):
            ids = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in sampled])
            raw = np.percentile(length["raw"][ids], 95)
            for arm in ("local_mlp", "cnn_multi", "fusion"):
                deltas[arm].append(100 * (np.percentile(length[arm][ids], 95) - raw))
        result["cluster_bootstrap_delta_p95_pp_ci95_vs_raw"] = {
            k: np.percentile(v, [2.5, 97.5]).tolist() for k, v in deltas.items()
        }
    return result
