"""Build the three-chip Tier 1 paper data and IEEE tables from frozen archives."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from pathlib import Path
import re
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.campaign.chapter3_runtime import encoded_flow
from backend.campaign.models import FlowPair
from backend.campaign.tier1_control import Tier1Settings
from tools.audit_tier1_live_theory_and_timing_20261211 import STAGES, audit_run, check_sealed_inputs, stage_samples
from tools.closeout_tier1_live_20261210 import (
    MAIN, OFFICIAL, RECOVERY_S, REGISTRY_SHA256, RETEST, TOLERANCE_UM, digest,
    distribution, fmt, gate, inventory, origin_of, read, same_flow, stage_center, summarize_stages, write,
)
from tools.offline_sprint_io import ANALYSIS, DEFAULT_REGISTRY, EXPERIMENTS

OUTPUT = ANALYSIS / "tier1_paper_final_bundle_20261212"
DAY10 = EXPERIMENTS / "tier1_live_20261210"
DAY11 = EXPERIMENTS / "tier1_live_20261211"
METROLOGY = ANALYSIS / "chip2_pancake_exposure_metrology_20261208"
REVIEW = METROLOGY.with_name(METROLOGY.name + "_m2_review")
CLEANUP = ANALYSIS / "tier1_cleanup_and_live_bridge_20261208"
SIM = CLEANUP / "control_tier1_sim_benchmark_v3_fixed"
CLOSEOUT = ANALYSIS / "tier1_live_closeout_20261210"
THEORY = CLOSEOUT.with_name(CLOSEOUT.name + "_theory_audit")
SESSION1 = ANALYSIS / "tier1_live_chip4_and_order_comparison_20261211"
SESSION2 = ANALYSIS / "tier1_live_chip5_session_01_20261211"
CONTINUITY = ANALYSIS / "tier1_continuity_fix_validation_20261211"
TASK = "docs/codex_task_paper_final_bundle_20261212.md"
BUILDER = "tools/build_tier1_paper_final_bundle_20261212.py"
FIGURES = "tools/tier1_paper_final_figures_20261212.py"
QUANTITY = "Deblurred volume-equivalent spherical diameter estimate"
ARMS = dict(open_loop="Open loop", discrete_pi="PI", standard_mpc="Std MPC",
            no_prior_mpc="No-prior MPC", proposed="Proposed")
GROUPS = ("Physical Chip 2", "Physical Chip 3 (Session 1)", "Physical Chip 3 (Session 2)")


def registry_digest():
    value = digest(DEFAULT_REGISTRY)
    if value != REGISTRY_SHA256:
        raise ValueError("The locked recognition registry failed SHA-256 verification")
    return value


def output_path(path):
    path = path.resolve()
    if path.parent != ANALYSIS.resolve() or path in {METROLOGY, REVIEW, CLEANUP, CLOSEOUT, THEORY, SESSION1,
                                                    SESSION2, CONTINUITY}:
        raise ValueError("The output must be a new dedicated analysis subdirectory")
    return path


def verify_partial_seal(path, sources, root):
    for name, expected in sources.items():
        file = root / name
        if digest(file) != expected:
            raise ValueError(f"Sealed input changed: {path} / {name}")


def load_inputs():
    """Verify the inherited indices before accepting source data."""
    check_sealed_inputs(DAY10, CLOSEOUT)
    paths = {
        "closeout": (CLOSEOUT, "daily_summary.json"),
        "old_theory": (THEORY, "theory_and_timing_audit.json"),
        "session1": (SESSION1, "all_runs_and_comparison.json"),
        "session2": (SESSION2, "comparison.json"),
        "continuity": (CONTINUITY, "metrics.json"),
        "models": (METROLOGY, "metrology_models.json"),
        "m2_review": (REVIEW, "calibrated_metrology_pancake_v2.json"),
        "blind": (CLEANUP / "blind_1204_unbiased", "remeasurement.json"),
        "sim": (SIM, "summary.json"),
        "sim_safety": (CLEANUP, "simulation_safety_checks.json"),
    }
    source_index = {}
    for folder, name in paths.values():
        actual = digest(folder / name)
        manifest = folder / "manifest.json"
        if manifest.is_file():
            seal = read(manifest)
            known = next((files[name] for key in ("output_files", "outputs", "files")
                          if isinstance((files := seal.get(key)), dict) and name in files), None)
            if known is not None and actual != known:
                raise ValueError(f"Upstream digest mismatch: {folder / name}")
            source_index[str(manifest)] = digest(manifest)
        source_index[str(folder / name)] = actual
    for folder in (SESSION1, SESSION2):
        manifest = folder / "manifest.json"
        seal = read(manifest)
        archived_inputs = seal.get("source_files") or seal.get("input_files")
        if archived_inputs:
            verify_partial_seal(manifest, archived_inputs, DAY11)
    return {key: read(folder / name) for key, (folder, name) in paths.items()}, source_index


def identity(name, day):
    if day == DAY10:
        return "Physical Chip 1" if name.startswith("chip1_") else GROUPS[0]
    if name.startswith("chip5_session_01"):
        return GROUPS[2]
    if name.startswith("chip4_"):
        return GROUPS[1]
    return "Pre-swap specimen (no closed loop)"


def formal_sources(inputs):
    old = {r["arm"]: r["id"] for r in inputs["closeout"]["runs"] if r["formal"] and r["chip"] != "chip1"
           and r["id"].startswith("chip2_")}
    forward = [old[arm] for arm in inputs["session1"]["chip2_successful_order"]]
    first = [row["run"] for row in inputs["session1"]["chip4_comparison"]]
    second = [Path(row["source_file"]).stem for row in inputs["session2"]["runs"]]
    if len(set(forward + first + second)) != 9 or set(forward) != set(OFFICIAL[3:]):
        raise ValueError("Expected three complete three-arm cohorts")
    return [(DAY10, name) for name in (RETEST, MAIN, *forward)] + [(DAY11, name) for name in first + second]


def snapshot_run(path, data):
    group = identity(path.stem, path.parent)
    trace, baseline = data.get("trace", []), data.get("baseline", [])
    stop = data.get("stop") or {}
    return dict(id=path.stem, archive_label=data.get("chip"), chip_session=group, date=(
                    "2026-12-10" if path.parent == DAY10 else "2026-12-11"),
                source=str(path), sha256=digest(path), arm=data.get("arm"), status=data.get("status"),
                reason=(data.get("stop_reason") or data.get("error") or
                        (gate(baseline[-1]) if baseline and not trace else None)),
                failed_stage=data.get("failed_stage"), startup_error=data.get("startup_error"),
                stop_verified=data.get("stop_verified", stop.get("verified")),
                pump_may_have_started=data.get("pump_may_have_started"),
                planned_windows=data.get("planned_windows"), baseline_windows=len(baseline), control_windows=len(trace),
                usable_control_windows=sum(stage_center(row) is not None for row in trace),
                baseline_gates=dict(Counter(gate(row) or "unspecified" for row in baseline)),
                control_gates=dict(Counter(gate(row) or "unspecified" for row in trace)),
                confirmed_restarts=data.get("confirmed_restarts"), oil_total_ul=data.get("oil_used_ul"),
                oil_remaining_ul=data.get("oil_remaining_ul"), raw_archive=data.get("raw_frame_archive"))


def raw_attempts(formal, inputs):
    sessions, ancillary, failures = [], [], []
    known = {(root, name) for root, name in formal}
    for root in (DAY10, DAY11):
        receipts = set()
        for path in sorted(root.glob("*.json")):
            data = read(path)
            if not (isinstance(data, dict) and data.get("arm") and ("trace" in data or data.get("failed_stage"))
                    and not data.get("preflight_only")):
                ancillary.append(dict(source=str(path), kind="preflight_or_support", status=(
                    data.get("status") if isinstance(data, dict) else None)))
                if isinstance(data, dict) and data.get("stage") == "wall_capture" and data.get("exit_code"):
                    failures.append(dict(id=data["attempt"], date="2026-12-11",
                                         chip_session=identity(path.stem, root), source=str(path),
                                         status="wall_capture_failed", reason=data.get("error_message")))
                continue
            receipts.add(path.stem)
            attempt = snapshot_run(path, data)
            attempt["classification"] = ("formal_closed_loop" if (root, path.stem) in known
                                         else "fixed_flow_or_probe" if data["arm"] in {"fixed_flow_open_loop", "open_loop"}
                                         else "other_attempt")
            sessions.append(attempt)
            if data.get("status") != "completed":
                failures.append(attempt.copy())
        if root == DAY10:
            for row in inputs["closeout"]["unsealed_attempts"]:
                archive = dict(row, date="2026-12-10", chip_session=identity(row["id"], root),
                               evidence="log or raw index without receipt")
                failures.append(archive)
        else:
            for path in sorted(root.glob("*.log")):
                if path.stem in receipts:
                    continue
                if path.stem.endswith("_capture") or "_pytest" in path.stem:
                    ancillary.append(dict(source=str(path), kind="capture_or_test_log", status=None))
                    if (path.stem.endswith("_capture") and "Traceback (most recent call last):"
                            in (log := path.read_text(encoding="utf-8-sig", errors="replace"))):
                        failures.append(dict(id=path.stem, date="2026-12-11",
                                             chip_session=identity(path.stem, root), source=str(path),
                                             status="wall_capture_failed", reason=log.strip().splitlines()[-1]))
                    continue
                failures.append(dict(id=path.stem, date="2026-12-11", chip_session=identity(path.stem, root),
                                     source=str(path), status="unsealed_outcome_unknown"))
    return sessions, failures, ancillary


def tracking(data):
    trace = data["trace"]
    rows = summarize_stages(data)
    confirmed = [tx for tx in data["transitions"] if tx["ok"] and tx["run_verified_s"] is not None]
    for i, stage in enumerate(rows):
        segment = [row for row in trace if row["ref_step"] == i]
        eligible = []
        if segment and stage["target_status"] == "accepted":
            previous = [tx for tx in confirmed if tx["stop_started_s"] <= segment[-1]["window"]["source_end_s"]]
            cutoff = previous[-1]["run_verified_s"] + RECOVERY_S if previous else -float("inf")
            for row in segment:
                w = row["window"]
                diameter = stage_center(row)
                if (w["source_start_s"] >= cutoff and same_flow(w["flow_readback"], stage["final_flow"])
                        and diameter is not None and gate(row) == "accepted"):
                    eligible.append((w["window_index"], abs(diameter - stage["target_um"])))
        last = eligible[-5:]
        stage.update(recovered_qualified_windows=len(eligible),
                     recovered_in_band_windows=sum(error <= TOLERANCE_UM for _, error in eligible),
                     recovered_window_indices=[j for j, _ in eligible],
                     last_five_valid_mae_um=mean(error for _, error in last) if len(last) == 5 else None,
                     last_five_valid_window_indices=[j for j, _ in last])
    return rows


def flow_pair(value):
    return FlowPair(value["q1_ul_min"], value["q2_ul_min"])


def verified_run(path, data):
    settings = Tier1Settings.fast_live(period_s=data.get("control_period_s") or 3.0,
                                       response_wait_s=data.get("response_wait_s") or 12.0)
    item = snapshot_run(path, data)
    audit = audit_run(path.stem, data, settings, item["sha256"])
    archived_tx = [tx for tx in data["transitions"] if tx["ok"]]
    if len(archived_tx) != data["confirmed_restarts"]:
        raise ValueError(f"Unexpected transition denominator: {path.name}")
    for tx, audited in zip(archived_tx, audit["transactions"], strict=True):
        matched = (same_flow(tx["encoded"], tx["readback"]) is True
                   and encoded_flow(flow_pair(tx["requested"])).matches(flow_pair(tx["encoded"]), tol_ul_min=1e-4))
        audited.update(encoded=tx["encoded"], requested=tx["requested"], encoded_and_readback_match=matched,
                       duration_s=tx["duration_s"])
    trace = data["trace"]
    origin = origin_of(trace)
    first = trace[0]
    w = first["window"]
    first_dispatch_s = max(0., w["source_end_s"] - origin)
    volume_first_window = first_dispatch_s * w["flow_readback"]["q1_ul_min"] / 60.
    # The row's cumulative oil is sampled before a dispatched flow action.
    oil_at_start = first["oil_used_ul"] - volume_first_window
    if oil_at_start < -1e-6:
        raise ValueError(f"Unexpected cumulative oil origin: {path}")
    observations = [dict(elapsed_s=row["elapsed_s"], window_index=row["window"]["window_index"],
                         bias_um=row["decision"]["bias_um"], slope_um=row["decision"]["slope_um"],
                         gain=row["decision"]["observer_gain"], flow_progress=row["decision"]["flow_progress"])
                    for row in trace if "observer_gain" in row["decision"]]
    prior = next((row["decision"]["prior_slope_um"] for row in trace if "prior_slope_um" in row["decision"]), None)
    item.update(theory=audit["theory"], timing=audit["control_timing"], baseline_timing=audit["baseline_timing"],
                transactions=audit["transactions"], stages=tracking(data), schedule=data["schedule"],
                closed_loop_net_oil_ul=data["oil_used_ul"] - max(0., oil_at_start),
                oil_before_first_control_window_ul=max(0., oil_at_start),
                view="fixed view" if data.get("fixed_view_patches_px") else "dynamic wall check",
                observer=dict(prior_slope_um=prior, updates=observations, last=observations[-1] if observations else None),
                trace=[dict(time_s=row["elapsed_s"], end_s=row["window"]["source_end_s"] - origin,
                            epoch=row["window"]["epoch"], estimated_diameter_um=stage_center(row),
                            q1_ul_min=row["window"]["flow_readback"]["q1_ul_min"], gate=gate(row)) for row in trace],
                initial_flow=w["flow_readback"], end_s=trace[-1]["window"]["source_end_s"] - origin)
    return item


def aggregate(runs, paths):
    tx = [row for run in runs for row in run["transactions"]]
    th = [run["theory"] for run in runs]
    views = {}
    for view in ("dynamic wall check", "fixed view"):
        selected = [r for r in runs if r["view"] == view]
        views[view] = {
            quantile: [min(values), max(values)]
            for quantile in ("p50", "p95")
            if (values := [r["timing"]["capture_to_recognition_ms"][quantile] for r in selected])
        }
    control_timing = {name: distribution(v for path in paths for v in stage_samples(read(path)["trace"])[name])
                      for name in ("capture_to_recognition_ms", "controller_solve_ms", "sample_window_s")}
    return dict(runs=len(runs), hold_pass=sum(t["hold_pass"] for t in th), hold_total=sum(t["hold_total"] for t in th),
                confirmed=len(tx), readback_matches=sum(t["encoded_and_readback_match"] for t in tx),
                minimum_separation_s=min(t["minimum_confirmed_separation_s"] for t in th),
                maximum_steady_rho=max(t["rho_observed"] for t in th if t["rho_observed"] is not None),
                rho_bound=th[0]["rho_upper"], dead_time_s=th[0]["minimum_response_wait_s"],
                dead_time_pass=sum(t["dead_time_verified"] for t in th),
                non_zeno_pass=sum(t["count_verified"] for t in th),
                observer_applicable=sum(t["steady_updates"] > 0 for t in th),
                observer_verified=sum(t["steady_updates"] > 0 and t["observer_gain_verified"] for t in th),
                pump_stages_ms={key: distribution(t["pump_stages_ms"][key] for t in tx) for key in STAGES},
                pump_dispatch_to_verified_ms=distribution(t["dispatch_to_verified_run_ms"] for t in tx),
                pump_stop_to_verified_ms=distribution(t["stop_to_verified_run_ms"] for t in tx),
                by_view_capture_to_recognition_ms=views, control_timing=control_timing)


def simulation_denominator():
    with (SIM / "cases.csv").open(encoding="utf-8-sig", newline="") as stream:
        cases = {}
        for row in csv.DictReader(stream):
            key = (row["scenario"], row["case_id"], row["arm"])
            if cases.setdefault(key, row["status"]) != row["status"]:
                raise ValueError(f"Inconsistent simulated case status: {key}")
    by_scenario = {scenario: dict(Counter(v for k, v in cases.items() if k[0] == scenario))
                   for scenario in sorted({k[0] for k in cases})}
    return dict(total=len(cases), by_status=dict(Counter(cases.values())), by_scenario=by_scenario)


def assemble(inputs):
    paths = formal_sources(inputs)
    run_files = [root / f"{name}.json" for root, name in paths]
    runs = [verified_run(path, read(path)) for path in run_files]
    totals = aggregate(runs, run_files)
    old_by_id = {r["id"]: r["theory"] for r in inputs["old_theory"]["runs"]}
    if any(r["theory"] != old_by_id[r["id"]] for r in runs[:5]):
        raise ValueError("The five 12-10 theory audits must reproduce exactly")
    attempts, supplementary, ancillary = raw_attempts(paths, inputs)
    grouped = [[r for r in runs if r["chip_session"] == group] for group in GROUPS]
    stages = {arm: [next(r["confirmed_restarts"] for r in cohort if r["arm"] == arm) for cohort in grouped]
              for arm in ("proposed", "standard_mpc", "discrete_pi")}
    if (len(runs), totals["confirmed"], totals["readback_matches"], totals["dead_time_pass"],
            totals["non_zeno_pass"], totals["observer_verified"]) != (11, 30, 30, 11, 11, 8):
        raise ValueError(f"Unexpected theory or transaction results: {totals}")
    if [r["arm"] for r in grouped[0]] != [r["arm"] for r in reversed(grouped[2])]:
        raise ValueError("The chronological AB and BA orders do not reverse")
    return dict(hardware_operations=0, physical_diameter_validated=False,
                acceptance_status=inputs["closeout"]["acceptance_status"], measurement_quantity=QUANTITY,
                estimated_diameter_label="Estimated equivalent diameter (µm)",
                cohorts=[dict(physical_chip=1, sessions=["Physical Chip 1"], archive_labels=["12-10 Chip 1"]),
                         dict(physical_chip=2, sessions=[GROUPS[0]], archive_labels=["12-10 Chip 2"]),
                         dict(physical_chip=3, sessions=list(GROUPS[1:]), archive_labels=["chip4", "chip5_session_01"])],
                formal_runs=runs, aggregate=totals, arm_restarts_by_cohort=stages,
                pre_swap_scope="Early chip3_* attempts are included in the denominator and have no formal closed-loop run.",
                structured_attempts=attempts, supplementary_attempts=supplementary, supporting_records=ancillary,
                denominator=dict(structured=len(attempts), structured_status=dict(Counter(r["status"] for r in attempts)),
                                 supplementary=len(supplementary), formal=len(runs),
                                 fixed_flow_or_probe=sum(r["classification"] == "fixed_flow_or_probe" for r in attempts),
                                 unsealed=sum(r["status"] in {"log_error", "unsealed_outcome_unknown"}
                                              for r in supplementary),
                                 wall_capture_failed=sum(r["status"] == "wall_capture_failed" for r in supplementary)),
                physical_chip1_faults=inputs["closeout"]["chip1_fault_evidence"],
                simulation_case_denominator=simulation_denominator(),
                session2_reference=inputs["session2"]["reference"],
                session2_total_oil_ul=sum(r["oil_total_ul"] for r in grouped[2]),
                session2_final_oil_remaining_ul=grouped[2][-1]["oil_remaining_ul"],
                session2_oil_refills=0,
                in_chip_calibration_review=inputs["m2_review"],
                blind_m2_signed_error_um={g: row["M2_joint_blur_film"]["after"]["signed_um"]
                                          for g, row in inputs["blind"]["comparisons"].items()})


def fraction(n, d):
    return f"{int(n)}/{d}"


def quantiles(stats, digits=2):
    return f"{fmt(stats['p50'], digits)}/{fmt(stats['p95'], digits)}"


def arm_name(name):
    return ARMS.get(name, name or "--")


def run_label(run):
    group = run["chip_session"]
    chip = ("P1" if group == "Physical Chip 1" else ("P2", "P3-S1", "P3-S2")[GROUPS.index(group)])
    if chip == "P1":
        return f"{chip} {'retest' if run['id'] == RETEST else 'fault test'}"
    return f"{chip} {arm_name(run['arm'])}"


def table_group(columns, rows, label=None):
    return dict(columns=columns, rows=rows, label=label)


def manuscript_tables(master, inputs):
    model_rows = []
    for geometry, geom in inputs["models"]["geometries"].items():
        for model, fit in geom["models"].items():
            by_case = fit["by_case"]
            training = [v["absolute_um"] for v in by_case.values() if v["role"] == "train"]
            loo = [value for fold in geom["loocv"].values() if (value := fold[model].get("absolute_um")) is not None]
            blind = inputs["blind"]["comparisons"][geometry].get(model, {}).get("after")
            model_rows.append([geometry, model, f"{mean(training):.3f}", f"{by_case['40_80']['signed_um']:+.3f}",
                               f"{mean(loo):.3f} ({len(loo)}/{len(geom['loocv'])})",
                               f"{blind['signed_um']:+.3f}" if blind else "--"])
    sim = inputs["sim"]
    sim_rows = []
    for arm, all_cases in sim["A"].items():
        domain = sim["A_in_domain"][arm]
        sim_rows.append([arm_name(arm), f"{all_cases['simulated']}/{all_cases['total']}",
                         *[fraction(sub[field], sub["total"]) for field in ("hold", "active_hold")
                           for sub in (all_cases, domain)],
                         *[f"{sub['steady_mae_um']['mean']:.3f} (n={sub['steady_mae_um']['n']})"
                           for sub in (all_cases, domain)],
                         *[f"{all_cases[k]['mean']:.2f}/{domain[k]['mean']:.2f}"
                           for k in ("restarts", "oil_used_ul")]])
    sim_theory = sim["theory"]
    gated = sim["C"]["occlusion_gated"]
    denominator = master["simulation_case_denominator"]
    statuses = denominator["by_status"]
    unavailable = statuses["insufficient_archived_shape_nodes"]
    sim_safety_rows = [
        ["Full case inventory", f"{statuses['completed']} completed, {statuses['safe_stop_required']} safety stop, "
         f"{unavailable} unavailable (total {denominator['total']})."],
        ["Timing and non-Zeno", fraction(sim_theory["transaction_cases_pass"], sim_theory["cases"])],
        ["Legal hold", fraction(sim_theory["hold_pass"], sim_theory["hold_total"])],
        ["Conditional ISS", fraction(sim_theory["tracking_pass"], sim_theory["tracking_applicable"]) +
         f" (of {sim_theory['recursions_verified']} observer updates)"],
        ["Gated occlusion", f"{gated['fault_commands']} pump actions in {gated['fault_windows']} fault windows. "
         f"Recovered: {'yes' if gated['recovered'] else 'no'}."],
    ]
    run_rows, timing_rows = [], []
    for run in master["formal_runs"]:
        th = run["theory"]
        t = run["timing"]
        stages = [s for s in run["stages"] if s["target_status"] == "accepted"]
        target = " / ".join(fmt(s["target_um"], 1) for s in stages)
        all_band = " | ".join(fraction(s["in_band_windows"], s["recorded_windows"]) for s in stages)
        recovered = " | ".join(fraction(s["recovered_in_band_windows"], s["recovered_qualified_windows"]) for s in stages)
        last = " | ".join(fmt(s["last_five_valid_mae_um"], 2) for s in stages)
        strict = " | ".join(fmt(s["steady_mae_um"], 2) for s in stages)
        run_rows.append([run_label(run), target, all_band, recovered, strict, last,
                         str(th["confirmed"]), f"{run['closed_loop_net_oil_ul']:.1f}/{run['oil_total_ul']:.1f}"])
        timing_rows.append([run_label(run), fraction(th["hold_pass"], th["hold_total"]),
                            fmt(th["minimum_confirmed_separation_s"], 2), fmt(th["count_strict_upper"], 2),
                            fmt(th["rho_observed"], 4), quantiles(t["capture_to_recognition_ms"]),
                            quantiles(t["controller_solve_ms"], 3)])
    agg = master["aggregate"]
    pump_rows = [[key.replace("_", " "), quantiles(stats, 6 if key == "verified_parameters_to_start" else 2)]
                 for key, stats in agg["pump_stages_ms"].items()]
    pump_rows.extend([["Stop onset to run verification", quantiles(agg["pump_stop_to_verified_ms"])],
                      ["Dispatch to run verification", quantiles(agg["pump_dispatch_to_verified_ms"])]])
    continuity = inputs["continuity"]
    replay_rows = []
    for run in continuity["runs"]:
        raw, log = run["raw_windows"], run["full_log_windows"]
        diffs = [f"{s['delta_um']:+.3f} (n={s['rescued_count']})" for s in run["size_comparisons"]
                 if s["delta_um"] is not None]
        replay_rows.append([run_label(next(r for r in master["formal_runs"] if r["id"] == run["run"])),
                            f"{run['old_valid_frames']} to {run['new_valid_frames']} / {run['frames']}",
                            *[f"{m['old']['accepted']} to {m[new]['accepted']} / {m['old']['total']}"
                              for m, new in ((raw, "new"), (log, "f3_projection"))],
                            f"{raw['old']['steady_five_count']} to {raw['new']['steady_five_count']}",
                            f"{log['old']['steady_five_count']} to {log['f3_projection']['steady_five_count']}",
                            ", ".join(diffs) or "--"])
    s1_rows = []
    for r in sorted(master["supplementary_attempts"], key=lambda r: (r["date"], r["id"])):
        failed = r.get("failed_stage") or ("wall capture" if r["status"] == "wall_capture_failed" else "--")
        stopped = r.get("stop_verified")
        s1_rows.append([r["date"][-5:], r["id"], r["status"], failed, str(r.get("baseline_windows", "--")),
                        str(r.get("control_windows", "--")), fmt(r.get("confirmed_restarts"), 0),
                        "--" if stopped is None else "yes" if stopped is True else "no"])
    black = continuity["safety"]["blackout"]
    jet = continuity["safety"]["jet"]
    archive_frames = sum(r["frames"] for r in continuity["runs"])
    return [
        dict(id="I", caption="Conditional optical metrology against the projected reference", groups=[
            table_group(["Geometry", "Model", "Fit MAE (µm)", "40/20 held-out bias (µm)",
                         "LOOCV MAE (µm)", "12-04 blind bias (µm)"], model_rows)],
             note="G1, rounded-duct plug. G2, confined ellipsoid. The 12-04 blind check applies automatically verified "
                  "walls and the nominal duct width. The accepted live calibration is in-chip and bias-observed. "
                  "Physical diameter validation remains false."),
        dict(id="II", caption=f"Five-arm v3-fixed simulation benchmark ({sim_theory['cases']} archived cases)",
             groups=[table_group(["Arm", "Sim./all", "Held/all", "Held/domain", "Active/all", "Active/domain",
                                  "MAE all (µm)", "MAE domain (µm)", "Restarts", "Oil (µL)"], sim_rows,
                                 "Scenario A. Shared hold reference and paired simulated or unavailable attempts"),
                     table_group(["Across-benchmark check", "Result"], sim_safety_rows)],
             note="Scenario A shows all-attempt and in-domain denominators. Restarts and oil are means "
                  "for computable cases (all/domain). Active hold requires a confirmed adjustment from outside "
                  "the band. Other scenarios contribute to the aggregate count and safety audits."),
        dict(id="III", caption="Closed-loop runs on three physical chips and 3 s theory and timing audit",
             groups=[table_group(["Run", "Targets (µm)", "Band/all", "Band/recovered", "Strict MAE",
                                  "Last-five MAE", "Restarts", "Net/total oil (µL)"], run_rows),
                     table_group(["Run", "Legal holds", "Min gap (s)", "Strict count bound", "Max rho",
                                  "Capture P50/P95 (ms)", "Solve P50/P95 (ms)"], timing_rows,
                                 "Archived theory and timing audit, including unavailable measurements"),
                     table_group(["Pump phase", "P50/P95 (ms)"], pump_rows,
                                 f"Five-phase audit across {agg['confirmed']} confirmed transactions")],
             note="P3-S1 and P3-S2 are sessions of Physical Chip 3. MAEs are in µm. Stages are listed in target "
                  "order. Band is ±1 µm. Strict MAE requires five consecutive qualifying windows at the final "
                  "readback. The recovery columns require 18 s after the last verified restart, and the last-five "
                  "score allows gaps. Domain-rejected stages remain in the data and theory denominator. "
                  "Net control oil is total oil less cumulative oil at the first control window start. "
                  "PI has no joint observer. See the data summary for the per-run terminal observer state."),
        dict(id="IV", caption=f"Measurement continuity audit on {archive_frames:,} archived frames",
             groups=[table_group(["Run", "Frames", "Raw accepted", "Log F3 accepted", "Raw five-window",
                                  "Log F3 five-window", "Bias (µm)"], replay_rows),
                     table_group(["Safety recording", "Outcome"], [
                         ["12-08 70/20 jet", f"Verified mock fallback and stop. {jet['sizes_submitted']} diameters submitted."],
                         ["12-10 20 s blackout", f"{black['evidence']['black_frame_count']} archived black frames and "
                          f"{len(black['compared_windows'])} replay windows. Both policies rejected all sizes."]])],
             note="Columns show before to after. The archived images are sparse, with at most two per Chip 5 "
                  "window. Log F3 applies coverage thresholds to original full-rate timestamps only. Bias is "
                  "the median difference within the same target step and verified readback."),
        dict(id="S1", caption="Unsuccessful and unsealed attempts retained in the full denominator",
             groups=[table_group(["Date", "Archive ID", "Status", "Stage", "Base", "Control", "Restarts", "Stop"], s1_rows)],
             note="Base and Control count archived windows. A dash indicates absent evidence. Wall-capture "
                  "failures were prior to a formal closed-loop run. The structured, support and run inventories "
                  "are available with the master summary."),
    ]


def markdown_tables(tables):
    lines = []
    for table in tables:
        lines.extend([f"## Table {table['id']} · {table['caption']}", ""])
        for group in table["groups"]:
            if group["label"]:
                lines.extend([group["label"], ""])
            def line(values):
                return "| " + " | ".join(str(v).replace("|", r"\|") for v in values) + " |"
            lines.extend([line(group["columns"]), line(["---"] * len(group["columns"]))])
            lines.extend(line(row) for row in group["rows"])
            lines.append("")
        lines.extend([table["note"], ""])
    return lines


def report(master, tables):
    t = master["aggregate"]
    den = master["denominator"]
    bias = master["blind_m2_signed_error_um"]
    faults = master["physical_chip1_faults"]
    lines = ["# Tier 1 三片物理芯片终版总封存", "",
             f"统一量为去拖影体积等效球径估计。physical_diameter_validated = False，"
             f"acceptance_status = {master['acceptance_status']}。"
             f"无偏自动壁线盲测 M2 偏差 G1 {bias['G1']:+.2f} µm、G2 {bias['G2']:+.2f} µm。", "",
             "| 物理芯片 | 日期及归档标签 | 正式闭环 |", "| --- | --- | --- |",
             "| Physical Chip 1 | 12-10 Chip 1 | 两份 Proposed，含双台阶与遮挡/域外核验 |",
             "| Physical Chip 2 | 12-10 Chip 2 | PI → Proposed → Std MPC |",
             "| Physical Chip 3 | 12-11 chip4（Session 1）与 chip5_session_01（Session 2）| "
             "标准 MPC → PI → Proposed，标准 MPC → Proposed → PI |", "",
             f"全分母含 {den['structured']} 份结构化运行（正式闭环 {den['formal']} 份、固定流或探针 "
             f"{den['fixed_flow_or_probe']} 份）。S1 含 {den['supplementary']} 条非正式验收记录，"
             f"其中 {den['unsealed']} 条为无结构化回执的尝试，{den['wall_capture_failed']} 条在抓壁线阶段失败。"
             "12-11 早期 chip3_* 属换片前试跑。", "",
             f"11 份正式轨迹均通过死时间和严格次数界。合法保持 {t['hold_pass']}/{t['hold_total']} 窗，"
             f"确认停启 {t['confirmed']} 笔，编码与回读一致 {t['readback_matches']}/{t['confirmed']}。"
             f"最短相邻间隔 {t['minimum_separation_s']:.3f} s，门槛 {t['dead_time_s']:.0f} s。"
             f"稳态最大收缩率 {t['maximum_steady_rho']:.4f}，上界 {t['rho_bound']:.4f}。"
             "实机轨迹缺独立尺寸真值，适用窗收缩核验作为理论一致性证据。", "",
             f"Physical Chip 1 遮挡段记录 {faults['occlusion_hold_windows']} 窗，事务 "
             f"{faults['occlusion_transactions']} 笔。{faults['rejection_target_um']:.0f} µm 域外段 "
             f"{faults['rejection_windows']} 窗，事务 {faults['rejection_transactions']} 笔。", "",
             f"Physical Chip 3 Session 2 三臂合计耗油 {master['session2_total_oil_ul']:.2f} µL，"
             f"最终估算余油 {master['session2_final_oil_remaining_ul']:.2f} µL，三臂间补油 "
             f"{master['session2_oil_refills']} 次。", "",
             "采→识延迟采用控制窗归档值。泵时延分别以窗末派发、停泵起始为起点，两个口径均到运行验实。", ""]
    lines += markdown_tables([tables[2]])
    lines += ["", "| 正式运行 | 初始斜率 µm | 末次斜率 µm | 末次偏置 µm | 更新数 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for run in master["formal_runs"]:
        o = run["observer"]
        last = o["last"] or {}
        lines.append(f"| {run['id']} | {fmt(o['prior_slope_um'])} | {fmt(last.get('slope_um'))} | "
                     f"{fmt(last.get('bias_um'))} | {len(o['updates'])} |")
    lines += ["", "逐窗反馈有效性、观测器演化、台阶两套稳态口径及失败原因见同目录 JSON。", ""]
    return "\n".join(lines)


def tex(value, *, break_id=False):
    symbols = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
               "_": r"\_\allowbreak " if break_id else r"\_", "{": r"\{", "}": r"\}",
               "µ": r"\(\mu\)", "±": r"\(\pm\)", "→": r"\(\to\)", "|": r"\,|\,", "—": "--"}
    return "".join(symbols.get(c, c) for c in str(value))


def latex_tables(tables):
    lines = [r"\documentclass[journal]{IEEEtran}", r"\usepackage{booktabs}", r"\usepackage{array}",
             r"\begin{document}", r"\section*{Tier 1 Manuscript Tables}"]
    for table in tables:
        if table["id"] == "S1":
            lines.extend([r"\clearpage", r"\setcounter{table}{0}", r"\renewcommand{\thetable}{S\arabic{table}}"])
        lines.extend([r"\begin{table*}[!t]", r"\centering", rf"\caption{{{tex(table['caption'])}}}",
                      rf"\label{{tab:tier1-{table['id'].lower()}}}", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}"])
        for g in table["groups"]:
            count = len(g["columns"])
            spec = r"lp{.67\textwidth}" if count == 2 else (
                r"lp{.31\textwidth}p{.16\textwidth}lrrrr" if table["id"] == "S1" else "l" + "c" * (count - 1))
            if g["label"]:
                lines.append(rf"\par\smallskip\textit{{{tex(g['label'])}}}\par\smallskip")
            lines.extend([rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
                          " & ".join(map(tex, g["columns"])) + r" \\", r"\midrule"])
            for row in g["rows"]:
                if len(row) != count:
                    raise ValueError(f"Column mismatch in Table {table['id']}")
                lines.append(" & ".join(tex(v, break_id=table["id"] == "S1") for v in row) + r" \\")
            lines.extend([r"\bottomrule", r"\end{tabular}", r"\par\smallskip"])
        lines.extend([rf"\parbox{{.98\textwidth}}{{\raggedright {tex(table['note'])}}}", r"\end{table*}"])
    lines.extend([r"\end{document}", ""])
    return "\n".join(lines)


def data_products():
    inputs, sources = load_inputs()
    master = assemble(inputs)
    tables = manuscript_tables(master, inputs)
    expected = (round(master["blind_m2_signed_error_um"]["G1"], 2),
                round(master["blind_m2_signed_error_um"]["G2"], 2),
                inputs["sim"]["theory"]["cases"], inputs["sim"]["theory"]["tracking_pass"],
                sum(r["frames"] for r in inputs["continuity"]["runs"]))
    if expected != (4.64, 3.96, 522, 6053, 1682):
        raise ValueError(f"Unexpected manuscript source cross-check: {expected}")
    simulation = master["simulation_case_denominator"]
    if simulation["total"] - simulation["by_status"]["insufficient_archived_shape_nodes"] != expected[2]:
        raise ValueError("Archived simulation status inventory does not close")
    sources[str(SIM / "cases.csv")] = digest(SIM / "cases.csv")
    for run in master["formal_runs"]:
        path = Path(run["source"])
        sources[str(path)] = run["sha256"]
        for name, sha in read(path).get("sources", {}).items():
            if digest(Path(name)) != sha:
                raise ValueError(f"Run attachment digest mismatch: {name}")
            sources[name] = sha
    sources[str(DEFAULT_REGISTRY)] = registry_digest()
    return master, tables, sources


def render_data(output, master, tables, sources):
    output.mkdir(exist_ok=True)
    folder = output / "tables"
    folder.mkdir(exist_ok=True)
    write(output / "live_three_chip_master_summary.json", master)
    (output / "live_three_chip_master_summary.md").write_text(report(master, tables), encoding="utf-8")
    write(output / "data_source_index.json", sources)
    write(folder / "tables_for_manuscript.json", dict(physical_diameter_validated=False, tables=tables))
    (folder / "tables_for_manuscript.md").write_text("\n".join(markdown_tables(tables)), encoding="utf-8")
    (folder / "tables_ieee.tex").write_text(latex_tables(tables), encoding="ascii")


def self_check(output):
    master, tables, sources = data_products()
    with TemporaryDirectory(dir=output, prefix=".data-rebuild-") as temp:
        rebuilt = Path(temp)
        render_data(rebuilt, master, tables, sources)
        expected = inventory(rebuilt)
        verify_partial_seal("reproducibility check", expected, output)
    latex = (output / "tables/tables_ieee.tex").read_text(encoding="ascii")
    pending = []
    for op, env in re.findall(r"\\(begin|end)\{([^}]+)\}", latex):
        if op == "begin":
            pending.append(env)
        elif not pending or pending.pop() != env:
            raise ValueError(f"Unbalanced LaTeX environment: {env}")
    if pending or latex.count(r"\begin{table*}") != len(tables):
        raise ValueError("Unexpected LaTeX table environment count")
    return dict(data_products=len(expected), byte_identical=True, formal_runs=len(master["formal_runs"]),
                table_ids=[table["id"] for table in tables], latex_environment_check=True)


def seal(output, before):
    qa = read(output / "figures/figure_qa.json")
    if any(r["failures"] or r["warnings"] for r in qa["figures"].values()):
        raise ValueError("The final figure QA must have zero failures and warnings")
    registry_after = registry_digest()
    sources = read(output / "data_source_index.json")
    sources.update(read(output / "figures/figure_manifest.json")["read_only_sources"])
    folders = (DAY10, DAY11, METROLOGY, REVIEW, CLEANUP, CLOSEOUT, THEORY, SESSION1, SESSION2, CONTINUITY)
    full_inventory = {str(root): inventory(root) for root in folders}
    for path, expected in sources.items():
        if digest(Path(path)) != expected:
            raise ValueError(f"Source file changed before sealing: {path}")
    code = (BUILDER, FIGURES, TASK, "docs/INDEX.md", "docs/control_tier1_paper_and_experiment_plan_20261206.md",
            "backend/campaign/tier1_theory.py", "backend/campaign/tier1_control.py", "backend/campaign/tier1_runtime.py",
            "tools/closeout_tier1_live_20261210.py", "tools/audit_tier1_live_theory_and_timing_20261211.py",
            "tools/tier1_live_figures_20261210.py", "tools/control_tier1_sim_figures.py")
    git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    outputs = {k: v for k, v in inventory(output, exclude=("manifest.json",)).items()
               if not k.startswith((".matplotlib/", ".yolo_tests/"))}
    write(output / "manifest.json", dict(sha256_algorithm="SHA-256", hardware_operations=0, git_head=git_head,
          default_json_sha256=dict(before=before, after=registry_after), source_folders=full_inventory,
          input_files=sources, repo_files={name: digest(ROOT / name) for name in code}, output_files=outputs))
    return digest(output / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-check", action="store_true")
    modes.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    output = output_path(args.output)
    before = registry_digest()
    if (output / "manifest.json").exists():
        parser.error("The dedicated submission bundle is sealed")
    if args.seal:
        print("manifest.json SHA-256", seal(output, before))
    elif args.self_check:
        result = self_check(output)
        write(output / "data_reproducibility.json", result)
        print(result)
    else:
        if (output / "live_three_chip_master_summary.json").exists() or (output != OUTPUT.resolve() and output.exists()):
            parser.error("Use a new analysis subdirectory to rebuild the submission bundle")
        master, tables, sources = data_products()
        render_data(output, master, tables, sources)
        print(master["denominator"])


if __name__ == "__main__":
    main()
