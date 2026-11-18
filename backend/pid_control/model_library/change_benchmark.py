"""Paired causal change-detection trials with explicit synthetic event labels."""
from __future__ import annotations

import math

import numpy as np

from .change_detection import BayesianChangeDetector
from .online_learning import ResidualCUSUM


DETECTION_CASES = ("stable_iid", "stable_correlated", "isolated_spike", "mean_shift", "gradual_drift",
                   "variance_shift", "missing_then_shift")


def detection_protocol(seeds: tuple[int, ...] = (551, 552, 553, 554, 555, 556, 557, 558)) -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**31 for s in seeds):
        raise ValueError("distinct nonnegative synthetic detection seeds required")
    return dict(cases=list(DETECTION_CASES), seeds=list(seeds), slots=160, onset_slot=80, slot_s=10,
                detection_window_slots=30, thresholds_tuned_on_results=False,
                detectors=["cusum", "bocpd"], source_kind="synthetic_only")


def evaluate_change_detection(protocol: dict | None = None) -> dict:
    protocol = protocol or detection_protocol()
    if protocol != detection_protocol(tuple(protocol["seeds"])):
        raise ValueError("modified detection protocol")
    rows = []
    for case in protocol["cases"]:
        change = 80 if case in {"mean_shift", "gradual_drift", "variance_shift", "missing_then_shift"} else None
        for seed in protocol["seeds"]:
            rng = np.random.default_rng(seed)
            raw = rng.normal(size=160)
            if case == "stable_correlated":
                for i in range(1, len(raw)):
                    raw[i] = .65 * raw[i - 1] + math.sqrt(1 - .65 ** 2) * raw[i]
            if case == "isolated_spike":
                raw[80] += 12.
            elif case in {"mean_shift", "missing_then_shift"}:
                raw[80:] += 4.
            elif case == "gradual_drift":
                raw[80:] += .075 * np.arange(80)
            elif case == "variance_shift":
                raw[80:] *= 3.
            missing = set(range(78, 86)) if case == "missing_then_shift" else set()
            for method in protocol["detectors"]:
                detector = BayesianChangeDetector() if method == "bocpd" else ResidualCUSUM()
                alarms = [i for i, v in enumerate(raw) if detector.observe(float(v), 1., missing=i in missing)]
                before = [i for i in alarms if change is None or i < change]
                detected = [i for i in alarms if change is not None and change <= i < change + 30]
                exposure = sum(i not in missing for i in range(change if change is not None else 160)) * 10.
                rows.append(dict(case=case, seed=seed, method=method, change_slot=change, alarm_slots=alarms,
                    false_alarms=len(before), prechange_valid_s=exposure,
                    detection_delay_s=10 * (detected[0] - change) if detected else None,
                    event_detected=bool(detected) if change is not None else None,
                    innovation=[None if i in missing else float(v) for i, v in enumerate(raw)]))
    summary = {}
    for case in protocol["cases"]:
        for method in protocol["detectors"]:
            group = [r for r in rows if r["case"] == case and r["method"] == method]
            delays = [r["detection_delay_s"] for r in group if r["detection_delay_s"] is not None]
            labelled = [r for r in group if r["event_detected"] is not None]
            summary[f"{case}/{method}"] = dict(false_alarms_per_valid_hour=3600 * sum(r["false_alarms"] for r in group)
                / sum(r["prechange_valid_s"] for r in group), detection_rate=float(np.mean([r["event_detected"] for r in labelled]))
                if labelled else None, median_detected_delay_s=float(np.median(delays)) if delays else None,
                labelled_events=len(labelled), missed_events=sum(not r["event_detected"] for r in labelled))
    return dict(protocol=protocol, rows=rows, summary=summary, fault_diagnosis_validated=False)
