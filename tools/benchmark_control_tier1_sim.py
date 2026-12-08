"""Sealed, paired Control Tier 1 benchmark with independent simulation plants."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import asdict, replace
from functools import partial
import itertools
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.campaign.chapter3_runtime import encoded_flow
from backend.campaign.decoupled_controller import TargetAuthority
from backend.campaign.models import FlowPair, WindowObservation
from backend.campaign.tier1_control import (
    ARMS, BoundedBiasObserver, HistoricalPrior, PriorGuidedRestartMPCController, Tier1Settings,
)
from backend.campaign.tier1_runtime import ReferenceSchedule, run_tier1_campaign
from backend.campaign.tier1_supervision import Tier1Metrology
from backend.campaign.tier1_theory import ISSInputs, verify_bias_sequence, verify_joint_tracking, verify_transactions
from backend.pid_control.restart_response import RestartResidualModel
from tools.audit_wall_centering_hotfix import PREVIOUS, check
from tools.control_tier1_sim_plant import IndependentPlant, PlantShape
from tools.tier1_historical_prior import fit_historical_prior, optical_nodes as source_optical_nodes
from tools.offline_sprint_io import ANALYSIS, DEFAULT_REGISTRY, SCALE_FILE, evenly_spaced, hashes, manifest_rows, read, seal, write

OUTPUT = ANALYSIS / "tier1_cleanup_and_live_bridge_20261208" / "control_tier1_sim_benchmark_v3_fixed"
DEFAULT_CALIBRATION = OUTPUT.parent / "blind_1204_unbiased" / "calibrated_metrology_pancake_v3.json"
CHIP2_MODELS = ANALYSIS / "chip2_pancake_exposure_metrology_20261208" / "metrology_models.json"
COHORT = ANALYSIS / "library_size_curve_v4_20261205" / "expanded_cohort_20261205.json"
WALL = ANALYSIS / "wall_centering_hotfix_v2_20261205" / "summary.json"
DEFAULT_HASH = "64a368a77dc610f001d08ad6b6dced7dc062bc0cd6e8bcbbda6f56963bed94fc"
GRID = tuple(encoded_flow(FlowPair(q, 20.0)) for q in range(30, 71, 2))
ARCHIVE_GRID = GRID[::5]
METROLOGY = Tier1Metrology()
NOMINAL_RESTART = RestartResidualModel(2.0, 13.0, rebound_amplitude_um=-1.2, rebound_tau_s=60.0)
SETTINGS = Tier1Settings()
BOUNDS = ISSInputs(1.4, 2.5, 5.5, 3.0, .003, 50.0, SETTINGS.tolerance_um)
SEEDS = (1108, 2114, 3779)
PRESSURE = (
    PlantShape("synthetic_centred", tuple(f.q1_ul_min for f in ARCHIVE_GRID), (65.2, 61.4, 58.0, 54.0, 51.3),
               "independent synthetic pressure test", curvature_um=1.1),
    PlantShape("synthetic_small", tuple(f.q1_ul_min for f in ARCHIVE_GRID), (65.2, 61.4, 58.0, 54.0, 51.3),
               "independent synthetic pressure test", offset_um=-2.4, curvature_um=2.8),
    PlantShape("synthetic_large", tuple(f.q1_ul_min for f in ARCHIVE_GRID), (64.6, 60.5, 56.7, 53.8, 50.8),
               "independent synthetic pressure test", offset_um=3.0, curvature_um=-3.0),
)


def optical_diameter(ratio: float, flow: FlowPair) -> float:
    """Map historical axial shape to a conditional simulation scale."""
    return METROLOGY.diameter_um(METROLOGY.width_um * ratio, flow)


def optical_nodes(chip: dict, metrology=METROLOGY) -> list[tuple[FlowPair, float]]:
    return source_optical_nodes(chip, metrology, ARCHIVE_GRID)


def plant_shapes(cohort: dict, metrology=METROLOGY) -> tuple[list[PlantShape], list[dict]]:
    shapes, rejected = [], []
    for chip in cohort["chips"]:
        nodes = optical_nodes(chip, metrology)
        if len(nodes) < 3:
            rejected.append(dict(chip=chip["chip"], status="insufficient_archived_shape_nodes",
                                 usable_nodes=len(nodes), archived_attempts=[row["state"] for row in chip["attempts"]]))
            continue
        flows, diameters = zip(*nodes, strict=True)
        q = tuple(f.q1_ul_min for f in flows)
        # Do not grant a new flow across a failed or unattempted standard setting.
        intervals = tuple((a.q1_ul_min, b.q1_ul_min) for a, b in itertools.pairwise(ARCHIVE_GRID)
                          if a in flows and b in flows)
        intervals += tuple((value, value) for value in q)
        shapes.append(PlantShape(chip["chip"], q, diameters,
                                 "post-replacement archived axial L/W (provisional deblurred physics)",
                                 curvature_um=.8, safe_intervals=intervals))
    return shapes, rejected


def historical_prior(cohort: dict, held_out: str, metrology=METROLOGY) -> HistoricalPrior:
    return fit_historical_prior(cohort, held_out, metrology, GRID, ARCHIVE_GRID)


def permission(shape: PlantShape) -> tuple[FlowPair, TargetAuthority]:
    intervals = shape.safe_intervals or ((shape.q1[0], shape.q1[-1]),)
    eligible = tuple(f for f in GRID if any(a <= f.q1_ul_min <= b for a, b in intervals))
    def domain(a, b):
        q = np.asarray([f.q1_ul_min for f in eligible if a <= f.q1_ul_min <= b])
        diameter = PchipInterpolator(shape.q1, shape.diameter_um)(q)
        diameter += shape.offset_um + shape.curvature_um * np.log(q / 50.0)**2
        return float(min(diameter)), float(max(diameter))
    components: list[tuple[float, float]] = []
    for a, b in sorted(intervals):
        if components and a <= components[-1][1]:
            start, end = components[-1]
            components[-1] = start, max(b, end)
        else:
            components.append((a, b))
    bands = [domain(a, b) for a, b in components]
    band = min(lo for lo, _ in bands), max(hi for _, hi in bands)
    support = tuple((f, band) for (a, b), band in zip(components, bands, strict=True)
                    for f in eligible if a <= f.q1_ul_min <= b)
    return min(eligible, key=lambda f: abs(f.q1_ul_min - 40.0)), TargetAuthority(band, support)


def target_supported(authority: TargetAuthority, target: float) -> bool:
    return any(lo <= target <= hi for _, (lo, hi) in authority.safe_support)


def chip_median_reference(shape: PlantShape, authority: TargetAuthority) -> float:
    q = [f.q1_ul_min for f, _ in authority.safe_support]
    diameters = PchipInterpolator(shape.q1, shape.diameter_um)(q)
    diameters += shape.offset_um + shape.curvature_um * np.log(np.array(q) / 50.0)**2
    target = float(np.median(diameters))
    return target if target_supported(authority, target) else min(map(float, diameters), key=lambda d: abs(d - target))


def run_case(shape: PlantShape, prior: HistoricalPrior, seed: int, arm: str, schedule: ReferenceSchedule,
             *, windows: int = 40, event: str = "none", settings: Tier1Settings = SETTINGS,
             amplitude_scale: float = 1.0, time_scale: float = 1.0, noise_scale: float = 1.0,
             ungated: bool = False, metrology=METROLOGY) -> dict:
    initial, authority = permission(shape)
    if shape.chip in prior.donor_ids:
        raise ValueError("A held-out chip appears in its own historical prior")
    plant = IndependentPlant(shape, initial, metrology, seed=seed, event=event, amplitude_scale=amplitude_scale,
                             time_scale=time_scale, noise_scale=noise_scale)
    controller = PriorGuidedRestartMPCController(grid_flows=GRID, authority=authority, prior=prior,
                                                 restart_model=NOMINAL_RESTART, metrology=metrology,
                                                 settings=settings, arm=arm, ungated_occlusion_comparator=ungated)
    case = run_tier1_campaign(plant, controller, schedule, chip_id=shape.chip, windows=windows)
    case.update(seed=seed, event=event, donor_ids=prior.donor_ids, plant_source=shape.source,
                authority_um=authority.confirmed_band_um, authority_flow_count=len(authority.safe_support),
                initial_flow=initial.as_tuple(),
                prior_slope_um_per_log_ratio=prior.log_length_slope if prior.slope_unit == "diameter_um_per_log_flow_ratio" else None,
                initial_controller_slope_um=controller.initial_gain if case["baseline"] and hasattr(controller, "initial_gain") else None,
                mismatch=dict(amplitude_scale=amplitude_scale, time_scale=time_scale, noise_scale=noise_scale),
                weights=dict(transaction=settings.transaction_weight, oil=settings.oil_weight))
    case["theory"] = verify_transactions(case, settings)
    case["metrics"] = score(case, settings)
    if arm == "proposed":
        support = [flow for flow, _ in authority.safe_support]
        truth_gain = float(np.clip(np.polyfit([math.log(f.ratio) for f in support],
                                              [plant.equilibrium(f) for f in support], 1)[0], *settings.gain_bounds))
        case["iss"] = verify_plant_iss(case, settings, truth_gain)
    return case


def score(case: dict, settings: Tier1Settings) -> dict:
    stages = []
    initial_value = case["baseline"][-1]["window"]["median_um"] if case["baseline"] else None
    for i, (_, target) in enumerate(case["schedule"]):
        rows = [row for row in case["trace"] if row["ref_step"] == i]
        start = rows[0]["elapsed_s"] if rows else None
        errors = [(row["true_diameter_um"] - target) if row["true_diameter_um"] is not None else None for row in rows]
        eligible = [row["target_status"] == "accepted" and row["decision"]["feedback_allowed"]
                    and error is not None and abs(error) <= settings.tolerance_um
                    for row, error in zip(rows, errors, strict=True)]
        first = next((j for j in range(len(eligible) - 5) if all(eligible[j:j + 6])), None)
        held = bool(len(eligible) >= 6 and all(eligible[-6:]))
        tail = [e for e in errors[-6:] if e is not None]
        seen = [e for e in errors if e is not None]
        sign = math.copysign(1.0, target - initial_value) if initial_value is not None else 0.0
        moved = any(row["transaction_id"] for row in rows)
        stages.append(dict(
            step=i, target_um=target, row_count=len(rows), held=held, active_hold=bool(held and moved and
                                initial_value is not None and abs(initial_value - target) > settings.tolerance_um),
            rise_s=next((row["elapsed_s"] - start + settings.period_s for row, good in zip(rows, eligible) if good), None),
            settling_s=rows[first + 5]["elapsed_s"] - start + settings.period_s if first is not None else None,
            steady_mae_um=float(np.mean(np.abs(tail))) if tail else None,
            steady_rmse_um=float(np.sqrt(np.mean(np.square(tail)))) if tail else None,
            steady_scored_windows=len(tail), max_overshoot_um=max([0.0, *(sign * e for e in seen)]) if seen else None,
            restarts=sum(bool(row["transaction_id"]) for row in rows),
        ))
        for row in reversed(rows):
            if row["true_diameter_um"] is not None:
                initial_value = row["true_diameter_um"]
                break
    return dict(stages=stages, active_hold=float(all(st["active_hold"] for st in stages)),
                hold=float(all(st["held"] for st in stages)),
                references_rejected=sum(r["status"] == "out_of_domain_rejected" for r in case["reference"]),
                exploration=sum(row["action_reason"] == "exploration_filament_boundary" and row["command"] is not None
                                for row in case["trace"]),
                shared_anchor_attempts=len(case["baseline"]))


def verify_plant_iss(case: dict, settings: Tier1Settings, truth_gain: float) -> dict:
    rows = [r for r in case["trace"] if "observer_gain" in r["decision"] and r["plant_evidence"]]
    if not rows:
        return dict(accepted_updates=0, tracking_applicable=0, tracking_within=0, samples=[])
    a = rows[0]["plant_evidence"]["initial_steady_um"] - rows[0]["decision"]["anchor_um"]
    time0 = case["baseline"][-1]["window"]["source_end_s"]
    return dict(verify_joint_tracking(rows, settings, BOUNDS, initial_time_s=time0,
                                      initial_bias_um=a + IndependentPlant.drift_at(time0 - 5.0),
                                      equilibrium_gain=truth_gain), equilibrium_audit_gain=truth_gain)


def scenario_c(cohort: dict, metrology=METROLOGY) -> tuple[dict, dict]:
    main = PRESSURE[0]
    prior = historical_prior(cohort, main.chip, metrology)
    execute = partial(run_case, metrology=metrology)
    schedule = ReferenceSchedule(((0, 58.0),))
    cases = {
        "occlusion_gated": execute(main, prior, SEEDS[0], "proposed", schedule, windows=25, event="occlusion"),
        "occlusion_unchecked": execute(main, prior, SEEDS[0], "standard_mpc", schedule, windows=25,
                                        event="occlusion", ungated=True),
        "domain": execute(main, prior, SEEDS[0], "proposed", ReferenceSchedule(((0, 58.0), (120, 130.0), (165, 58.0))),
                           windows=25),
        "transient": execute(main, prior, SEEDS[0], "proposed", schedule, windows=25, event="transient_filament"),
        "persistent": execute(main, prior, SEEDS[0], "proposed", schedule, windows=30, event="persistent_filament"),
    }
    saved = read(WALL)
    manifest = read(WALL.with_name("manifest.json"))
    measured = {}
    for i, run in enumerate(read(PREVIOUS)["runs"]):
        path = Path(run["source"])
        rows = manifest_rows(path)
        for phase, item in run["checks"].items():
            name = f"{'2103' if i == 0 else '2114'}_{phase}"
            frames = [path / row["image"] for row in rows if row["phase"] == phase]
            checked, _ = check(evenly_spaced(frames, 9), item["diagnostic"]["original_walls"])
            measured[name] = dict(status=checked["status"], mode=checked["wall_evidence_mode"], dy_px=checked["dy_px"])
    wall_results = []
    initial, authority = permission(main)
    for fault in saved["faults"]:
        controller = PriorGuidedRestartMPCController(grid_flows=GRID, authority=authority, prior=prior,
                                                     restart_model=NOMINAL_RESTART, metrology=metrology)
        controller.reset(dict(protocol=dict(target_diameter_um=58.0), baseline_flow=initial.to_dict(), baseline_um=61.0))
        for idx, evidence in enumerate(fault["windows"]):
            sample = WindowObservation(0, idx, idx * 10.0, (idx + 1) * 10.0, 20, 20, 70.0, 70.0,
                                       flow_readback=initial,
                                       metrology=metrology.evidence(wall_status=evidence["status"]))
            action = controller.propose(sample, (), ())
            wall_results.append(dict(source=fault["stage"], window=idx, original=evidence,
                                     gate=controller.last_audit["gate"], allowed=controller.last_audit["feedback_allowed"],
                                     action=action.kind, updates=controller.observer.updates))
    return dict(cases=cases, wall=wall_results, raw_rechecks=measured), manifest["inputs"]


def summarize_arm(cases: list[dict], rejected: list[dict]) -> dict:
    fields = ("steady_mae_um", "steady_rmse_um", "rise_s", "settling_s", "max_overshoot_um")
    total = len(cases) + len(rejected)
    by_chip = defaultdict(list)
    for case in [*cases, *rejected]:
        by_chip[case["chip"]].append(case.get("metrics", {}).get("active_hold", 0.0))
    per_chip = {chip: float(np.mean(values)) for chip, values in by_chip.items()}
    def mean_values(values):
        finite = [value for value in values if value is not None]
        return dict(mean=float(np.mean(finite)) if finite else None, n=len(finite))
    out = {field: mean_values([case["metrics"]["stages"][0][field] for case in cases]) for field in fields}
    return dict(out, total=total, simulated=len(cases), unavailable=len(rejected),
                active_hold=sum(case["metrics"]["active_hold"] for case in cases),
                hold=sum(case["metrics"]["hold"] for case in cases),
                restarts=mean_values([c["confirmed_restarts"] for c in cases]),
                oil_used_ul=mean_values([c["oil_used_ul"] for c in cases]),
                exploration=mean_values([c["metrics"]["exploration"] for c in cases]),
                shared_anchor_attempts=mean_values([c["metrics"]["shared_anchor_attempts"] for c in cases]),
                per_chip_active=per_chip, worst_chips=[k for k, v in per_chip.items() if v == min(per_chip.values())])


def paired_ci(group: dict[str, list[dict]], rejected: list[dict]) -> dict:
    rng = np.random.default_rng(20261206)
    metrics = {"active_hold": lambda c: c["metrics"]["active_hold"],
               "steady_mae_um": lambda c: c["metrics"]["stages"][0]["steady_mae_um"],
               "oil_used_ul": lambda c: c["oil_used_ul"], "restarts": lambda c: c["confirmed_restarts"]}
    root = group["proposed"]
    out = {}
    for arm, comparator in group.items():
        if arm == "proposed":
            continue
        out[arm] = {}
        for label, metric in metrics.items():
            by_chip = defaultdict(list)
            for left, right in zip(root, comparator, strict=True):
                assert (left["chip"], left["seed"]) == (right["chip"], right["seed"])
                a, b = metric(left), metric(right)
                if a is not None and b is not None:
                    by_chip[left["chip"]].append(a - b)
            if label == "active_hold":
                for rejected_case in rejected:
                    by_chip[rejected_case["chip"]].append(0.0)
            delta = np.array([np.mean(v) for v in by_chip.values()])
            boot = rng.choice(delta, size=(3000, len(delta)), replace=True).mean(axis=1) if len(delta) else []
            out[arm][label] = dict(chips=len(delta), mean=float(np.mean(delta)) if len(delta) else None,
                                   ci95=np.quantile(boot, [.025, .975]).tolist() if len(delta) else None)
    return out


def scalar_stress() -> dict:
    observer = BoundedBiasObserver(SETTINGS)
    samples = []
    for i in range(1, 61):
        instant = i * 20.0
        latent = 1.4 + .45 * math.sin(instant / 180.0)
        disturbance = .8 * math.sin(instant / 37.0)
        observer.update(latent + disturbance - observer.bias)
        samples.append((instant, latent, disturbance, observer.bias))
    bounds = ISSInputs(.8, 0, 0, 0, .0025, 20.0, 0)
    return verify_bias_sequence(samples, SETTINGS, bounds, initial_time_s=0.0, initial_bias_um=1.4)


def run_benchmark(cohort: dict, *, smoke: bool = False, metrology=METROLOGY) -> tuple[dict, dict, dict]:
    archived, missing = plant_shapes(cohort, metrology)
    execute = partial(run_case, metrology=metrology)
    seeds = SEEDS[:1] if smoke else SEEDS
    plants = (archived[:1] if smoke else archived) + list(PRESSURE)
    priors = {shape.chip: historical_prior(cohort, shape.chip, metrology) for shape in plants}
    authorities = {shape.chip: permission(shape)[1] for shape in plants}
    coverage = {shape.chip: dict(band_um=authorities[shape.chip].confirmed_band_um,
                                 supported_bands_um=sorted({band for _, band in authorities[shape.chip].safe_support}),
                                 safe_flows=len(authorities[shape.chip].safe_support),
                                 common_target_supported=target_supported(authorities[shape.chip], 58.0),
                                 median_target_um=chip_median_reference(shape, authorities[shape.chip]),
                                 donor_slope_um=priors[shape.chip].log_length_slope,
                                 donor_slope_sd_um=priors[shape.chip].slope_sd) for shape in plants}
    groups = {arm: [execute(shape, priors[shape.chip], seed, arm, ReferenceSchedule(((0, 58.0),)),
                             windows=12 if smoke else 42) for shape in plants for seed in seeds] for arm in ARMS}
    median = {arm: [execute(shape, priors[shape.chip], seed, arm,
                             ReferenceSchedule(((0, coverage[shape.chip]["median_target_um"]),)),
                             windows=12 if smoke else 42) for shape in plants for seed in seeds] for arm in ARMS}
    in_domain = {arm: [case for case in cases if coverage[case["chip"]]["common_target_supported"]]
                 for arm, cases in groups.items()}
    rejected = [dict(row, seed=seed) for row in missing for seed in seeds]
    b_schedule = ReferenceSchedule(((0, 62.0), (190, 54.0), (380, 58.0)))
    b = {arm: execute(PRESSURE[0], priors[PRESSURE[0].chip], SEEDS[0], arm, b_schedule,
                       windows=12 if smoke else 56) for arm in ARMS}
    b_off_coarse = {arm: execute(PRESSURE[0], priors[PRESSURE[0].chip], SEEDS[0], arm,
                                  ReferenceSchedule(((0, 61.0), (190, 55.0), (380, 59.0))),
                                  windows=12 if smoke else 56) for arm in ARMS}
    c, wall_inputs = scenario_c(cohort, metrology)
    levels = (0.0,) if smoke else (-.30, -.15, 0.0, .15, .30)
    d_shape = PRESSURE[1]
    d_prior = priors[d_shape.chip]
    d_schedule = ReferenceSchedule(((0, 58.0), (125, 54.0), (250, 59.0)))
    recovery = [execute(d_shape, d_prior, SEEDS[1], "proposed", d_schedule,
                         windows=14 if smoke else 37, amplitude_scale=1 + a, time_scale=1 + t, noise_scale=n)
                for a, t, n in itertools.product(levels, levels, (1.0,) if smoke else (1.0, 2.0, 3.0))]
    weights = [execute(d_shape, d_prior, SEEDS[1], "proposed", d_schedule,
                        windows=14 if smoke else 37, settings=replace(SETTINGS, transaction_weight=tx, oil_weight=oil))
               for tx, oil in itertools.product((.10,) if smoke else (.10, .55, 2.0, 8.0, 24.0, 64.0, 160.0),
                                                (0.0,) if smoke else (0.0, .06, .35, 1.4, 5.0, 16.0))]
    detailed = dict(A=groups, A_median=median, unavailable_A=rejected, B=b, B_off_coarse=b_off_coarse,
                    C=c, D=dict(recovery=recovery, weights=weights),
                    settings=asdict(SETTINGS), plants=[asdict(p) for p in plants])
    flat_a = [case for collection in groups.values() for case in collection]
    all_cases = [*flat_a, *(case for collection in median.values() for case in collection), *b.values(),
                 *b_off_coarse.values(), *c["cases"].values(), *recovery, *weights]
    timing = np.array([row["solve_ms"] for case in all_cases for row in case["trace"]])
    plan_timing = np.array([row["solve_ms"] for case in all_cases for row in case["trace"] if "plan" in row["decision"]])
    per_arm = {arm: summarize_arm(data, rejected) for arm, data in groups.items()}
    def stage_summary(cases):
        return {arm: dict(case["metrics"], restarts=case["confirmed_restarts"],
                          oil_used_ul=case["oil_used_ul"], oil_remaining_ul=case["oil_remaining_ul"])
                for arm, case in cases.items()}
    summary = dict(
        simulation_only=True, physical_diameter_validated=False, hardware_operations=0,
        metrology=metrology.evidence(wall_status="simulated_or_real_archive"),
        encoded_grid=[f.as_tuple() for f in GRID],
        A=per_arm, A_in_domain={arm: summarize_arm(data, []) for arm, data in in_domain.items()},
        A_median={arm: summarize_arm(data, []) for arm, data in median.items()},
        A_authority=coverage, A_unavailable=missing,
        A_strata={label: {arm: summarize_arm([c for c in cases if c["chip"].startswith("synthetic_") == synthetic],
                                                         [] if synthetic else rejected) for arm, cases in groups.items()}
                             for label, synthetic in (("synthetic", True), ("archived", False))},
        paired_A=paired_ci(groups, rejected), paired_A_in_domain=paired_ci(in_domain, []),
        paired_A_median=paired_ci(median, []), B=stage_summary(b), B_off_coarse=stage_summary(b_off_coarse),
        C=summarize_faults(c), D=dict(recovery_cases=len(recovery), pareto_cases=len(weights),
                                      recovery=[parameter_metrics(case) for case in recovery],
                                      pareto=pareto_front(weights), scalar_iss=scalar_stress()),
        theory=dict(hold_pass=sum(c["theory"]["hold_pass"] for c in all_cases),
                    hold_total=sum(c["theory"]["hold_total"] for c in all_cases),
                    transaction_cases_pass=sum(c["theory"]["dead_time_verified"] and c["theory"]["count_verified"]
                                               for c in all_cases), cases=len(all_cases),
                    rho_observed=max(c["theory"]["rho_observed"] for c in all_cases if c["theory"]["rho_observed"] is not None),
                    rho_upper=all_cases[0]["theory"]["rho_upper"],
                    gain_cases_pass=sum(c["theory"]["observer_gain_verified"] for c in all_cases),
                    recursions_verified=sum(c.get("iss", {}).get("recursions_verified", 0) for c in all_cases),
                    tracking_pass=sum(c.get("iss", {}).get("tracking_within", 0) for c in all_cases),
                    tracking_applicable=sum(c.get("iss", {}).get("tracking_applicable", 0) for c in all_cases),
                    accepted_updates=sum(c.get("iss", {}).get("accepted_updates", 0) for c in all_cases)),
        timing_ms=dict(count=len(timing), mean=float(timing.mean()), p95=float(np.quantile(timing, .95)),
                       max=float(timing.max()), plan_count=len(plan_timing),
                       plan_p95=float(np.quantile(plan_timing, .95)) if len(plan_timing) else None),
    )
    return summary, detailed, wall_inputs


def summarize_faults(c: dict) -> dict:
    result = {}
    for key, case in c["cases"].items():
        rows = case["trace"]
        fault = [r for r in rows if r["plant_event"] != "none" or r["target_status"] == "out_of_domain_rejected"]
        recovered = any(r["decision"]["feedback_allowed"] for r in rows[rows.index(fault[-1]) + 1:]) if fault else False
        result[key] = dict(fault_windows=len(fault), fault_commands=sum(bool(r["transaction_id"]) for r in fault),
                           fallback=sum(r["action_reason"] == "filament_safe_anchor_probe" and bool(r["transaction_id"])
                                        for r in fault), recovered=recovered, status=case["status"],
                           stop_verified=case["stop"]["verified"])
    return dict(result, wall=dict(windows=len(c["wall"]), blocked=sum(not r["allowed"] for r in c["wall"]),
                                  commands=sum(r["action"] != "hold" for r in c["wall"]), raw_rechecks=c["raw_rechecks"]))


def parameter_metrics(case: dict) -> dict:
    stages = case["metrics"]["stages"]
    values = [s["steady_mae_um"] for s in stages if s["steady_mae_um"] is not None]
    return dict(**case["weights"], **case["mismatch"], oil_used_ul=case["oil_used_ul"],
                restarts=case["confirmed_restarts"], tail_mae_um=float(np.mean(values)) if values else None,
                held_stages=sum(s["held"] for s in stages), scored_stages=len(values), planned_stages=len(stages))


def pareto_front(weights: list[dict]) -> list[dict]:
    cases = [parameter_metrics(case) for case in weights]
    def vector(c):
        return (c["planned_stages"] - c["held_stages"], c["tail_mae_um"], c["restarts"], c["oil_used_ul"])
    for row in cases:
        point = vector(row)
        alternatives = [vector(c) for c in cases if c["tail_mae_um"] is not None]
        row["nondominated"] = row["tail_mae_um"] is not None and not any(
            all(x <= y for x, y in zip(other, point)) and any(x < y for x, y in zip(other, point))
            for other in alternatives)
    return cases


def write_csv(output: Path, detail: dict) -> None:
    with (output / "cases.csv").open("x", newline="", encoding="utf-8") as cases_stream, \
            (output / "windows.csv").open("x", newline="", encoding="utf-8") as windows_stream:
        case_fields = ("scenario", "case_id", "arm", "chip", "seed", "status", "step", "target_um", "row_count",
                       "held", "active_hold", "rise_s", "settling_s", "steady_mae_um", "steady_rmse_um",
                       "steady_scored_windows", "max_overshoot_um", "restarts", "oil_used_ul", "oil_remaining_ul",
                       "amplitude_scale", "time_scale", "noise_scale", "transaction", "oil")
        window_fields = ("scenario", "case_id", "index", "epoch", "start_s", "end_s", "reference_um", "target_status",
                         "true_um", "observed_um", "coverage", "regime", "gate", "feedback_allowed", "plant_event",
                         "q1", "q2", "action", "reason", "transaction_id", "oil_used_ul", "solve_ms")
        cases_writer = csv.DictWriter(cases_stream, fieldnames=case_fields)
        windows_writer = csv.DictWriter(windows_stream, fieldnames=window_fields)
        cases_writer.writeheader()
        windows_writer.writeheader()
        groups = dict(A=[c for group in detail["A"].values() for c in group],
                      A_median=[c for group in detail["A_median"].values() for c in group],
                      B=list(detail["B"].values()), B_off_coarse=list(detail["B_off_coarse"].values()),
                      C=list(detail["C"]["cases"].values()), D_recovery=detail["D"]["recovery"],
                      D_pareto=detail["D"]["weights"])
        for group, cases in groups.items():
            for i, case in enumerate(cases):
                case_id = f"{group}_{i:03}"
                for stage in case["metrics"]["stages"]:
                    cases_writer.writerow(dict(scenario=group, case_id=case_id, arm=case["arm"], chip=case["chip"],
                                               seed=case["seed"], status=case["status"], **stage,
                                               oil_used_ul=case["oil_used_ul"], oil_remaining_ul=case["oil_remaining_ul"],
                                               **case["mismatch"], **case["weights"]))
                for r in case["trace"]:
                    w, d = r["window"], r["decision"]
                    windows_writer.writerow(dict(
                        scenario=group, case_id=case_id, index=w["window_index"], epoch=w["epoch"],
                        start_s=w["source_start_s"], end_s=w["source_end_s"], reference_um=r["target_um"],
                        target_status=r["target_status"], true_um=r["true_diameter_um"], observed_um=w["median_um"],
                        coverage=w["coverage"], regime=w["regime_label"], gate=d["gate"], feedback_allowed=d["feedback_allowed"],
                        plant_event=r["plant_event"], q1=w["flow_readback"]["q1_ul_min"], q2=w["flow_readback"]["q2_ul_min"],
                        action=r["action"], reason=r["action_reason"], transaction_id=r["transaction_id"],
                        oil_used_ul=r["oil_used_ul"], solve_ms=r["solve_ms"]))
        for arm in ARMS:
            for i, case in enumerate(detail["unavailable_A"]):
                cases_writer.writerow(dict(scenario="A", case_id=f"A_missing_{arm}_{i:03}", chip=case["chip"],
                                           seed=case["seed"], arm=arm, status=case["status"], target_um=58.0,
                                           held=False, active_hold=False))


def report_text(summary: dict) -> str:
    metrology = summary["metrology"]
    model = metrology["model_name"] or "未指定模型"
    lines = ["# 控制一区离线仿真基准 v3_fixed", "",
             "全程零硬件。球径、油量和实机事件时刻均为模拟量。历史轴向 L/W 按实际回读流量扣除拖影。",
             f"计量使用 {model}，条件体积系数 c_film = {metrology['volume_correction_factor']:.6f}，"
             f"滑移系数 κ = {metrology['slip_ratio_kappa']:.6f}。模拟传感器采用相同的 κ。",
             "每折整片排除测试芯片。缺少三个本档节点的芯片保留在场景 A 的主分母。合格对照共享锚点预算、编码档和随机种子。",
             "", "## A · 同一 58 µm 参考的五臂比较", "",
             "| 臂 | 主动保持 / 域内 | 主动保持 / 全案 | 逐片中位主动保持 | 域内 MAE µm | 域内停启 / 案 | 域内耗油 µL / 案 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return f"{value:.3f}" if value is not None else "未定"
    for arm, q in summary["A_in_domain"].items():
        full, median = summary["A"][arm], summary["A_median"][arm]
        cells = [arm, *(f"{int(s['active_hold'])}/{s['total']}" for s in (q, full, median)),
                 *(fmt(q[k]["mean"]) for k in ("steady_mae_um", "restarts", "oil_used_ul"))]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "主动保持须从目标带外经过已确认调泵，并在该参考段连续六窗达标至段末。连续误差、时间和油量的可计算分母、整片配对 95% 区间、最差片和归档 / 合成子群见 `summary.json`。",
              "", "## B · 单管油三台阶", "", "| 臂 | 各台阶保持通过 | 确认停启 | 耗油 µL | 保留 µL |", "|---|---|---:|---:|---:|"]
    for arm, values in summary["B"].items():
        results = " / ".join("通过" if step["held"] else "未达" for step in values["stages"])
        lines.append(f"| {arm} | {results} | {values['restarts']} | {values['oil_used_ul']:.2f} | {values['oil_remaining_ul']:.2f} |")
    off = summary["B_off_coarse"]["proposed"]
    lines += ["", "`scenario_B.png` 三角形标记已确认事务的派发窗末。虚线为参考轨迹和 850 µL 可用油上限。",
              f"保留原独立被控对象。补充粗档非重合轨迹 61→55→59 µm，完整臂稳定 {sum(s['held'] for s in off['stages'])}/3，确认停启 {off['restarts']} 次。",
              "", "## C · 门控、拒接与故障恢复", ""]
    for name, q in summary["C"].items():
        if name == "wall":
            lines.append(f"- 历史壁线窗口阻断 {q['blocked']}/{q['windows']}，动作 {q['commands']}。四组代表窗已从原图重算。")
        else:
            lines.append(f"- `{name}` 共 {q['fault_windows']} 个故障窗，{q['fault_commands']} 次调泵，其中 {q['fallback']} 次受控回锚。最终状态 `{q['status']}`。")
    th, d, timing = summary["theory"], summary["D"], summary["timing_ms"]
    front = {(r["tail_mae_um"], r["restarts"], r["oil_used_ul"]) for r in d["pareto"] if r["nondominated"]}
    lines += ["", "## D · 失配、Pareto、ISS 与耗时", "",
              f"恢复幅度与时间常数失配、视觉噪声交叉组合 {d['recovery_cases']} 案。事务与油量权重交叉组合 {d['pareto_cases']} 案。",
              f"Pareto 前沿去重后 {len(front)} 个结果。图中实心点为前沿，空心点为被支配的可计算结果。右图使用场景 B 的完整臂闭环轨迹。",
              f"合法保持 {th['hold_pass']}/{th['hold_total']} 窗。时间与次数界 {th['transaction_cases_pass']}/{th['cases']} 案。实测观察器收缩率上界 {th['rho_observed']:.4f}，理论上界 {th['rho_upper']:.2f}。",
              f"闭环跟踪界覆盖 {th['tracking_applicable']}/{th['accepted_updates']} 个观察器更新窗，符合界 {th['tracking_pass']}/{th['tracking_applicable']}，其余保留为条件未满足。",
              f"单步决策均值 {timing['mean']:.3f} ms，P95 {timing['p95']:.3f} ms，最大 {timing['max']:.3f} ms。仅实际求解分支 P95 为 {fmt(timing['plan_p95'])} ms。",
              "", "落盘含逐案及逐窗 CSV、原始决策 JSON、曲线 PNG 和版本哈希清单。", ""]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-audit-scripts", type=Path, help="Optional local figure QA tool directory")
    parser.add_argument("--calibration", type=Path, default=DEFAULT_CALIBRATION)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    inputs = hashes([COHORT, COHORT.with_name("manifest.json"), WALL, WALL.with_name("manifest.json"),
                     args.calibration, args.calibration.with_name("manifest.json"), CHIP2_MODELS,
                     SCALE_FILE, PREVIOUS, DEFAULT_REGISTRY])
    if inputs[str(DEFAULT_REGISTRY)] != DEFAULT_HASH:
        raise ValueError("Protected default recognition registry has changed")
    archive = Tier1Metrology.from_calibration_file(args.calibration, allow_unaccepted=True)
    # Preserve the v2 paired 30–70 grid for simulation. Only the live path
    # uses the published applicability range to admit commands.
    simulation = replace(archive, q1_range=None, fixed_q2_ul_min=None)
    cohort = read(COHORT)
    summary, detail, wall_inputs = run_benchmark(cohort, metrology=simulation)
    summary.update(calibration_source=str(args.calibration), live_q1_range=archive.q1_range,
                   simulation_extrapolation="Paired pressure-test grid beyond the nominal live applicability range")
    comparison = read(CHIP2_MODELS)["geometries"]["G1"]["models"]["M1_mean_velocity"]["parameters"]
    single = replace(simulation, model_name="M1_mean_velocity", slip_ratio_kappa=1.,
                     volume_correction_factor=comparison["c_film"], endpoint_offset_um=0.)
    reference_summary, reference_detail, _ = run_benchmark(cohort, metrology=single)
    from tools.control_tier1_sim_figures import figures

    # Stage in a new sibling, verify containment, and publish the sealed folder once.
    parent = output.parent.resolve(strict=True)
    with TemporaryDirectory(prefix=".control_tier1_sealing_", dir=parent) as temp:
        stage = Path(temp).resolve(strict=True)
        if stage.parent != parent or output.resolve().parent != parent or output.exists():
            raise ValueError("Unexpected Tier 1 output location or duplicate run")
        summary["default_recognition_sha256"] = inputs[str(DEFAULT_REGISTRY)]
        write(stage / "summary.json", summary)
        write(stage / "cases.json", detail)
        write(stage / "g1_m1_summary.json", reference_summary)
        write(stage / "g1_m1_cases.json", reference_detail)
        write_csv(stage, detail)
        figures(stage, summary, detail, audit_scripts=args.figure_audit_scripts)
        with (stage / "report.md").open("x", encoding="utf-8") as report:
            report.write(report_text(summary))
        with (stage / "g1_m1_report.md").open("x", encoding="utf-8") as report:
            report.write(report_text(reference_summary))
        if hashes([DEFAULT_REGISTRY])[str(DEFAULT_REGISTRY)] != DEFAULT_HASH:
            raise ValueError("Protected registry changed during the benchmark")
        code = [Path(__file__), ROOT / "tools/audit_wall_centering_hotfix.py", ROOT / "tools/offline_sprint_io.py",
                ROOT / "tools/control_tier1_sim_figures.py", ROOT / "tools/control_tier1_sim_plant.py",
                ROOT / "backend/pump_hardware/invariants.py", ROOT / "backend/vision/plug_geometry.py",
                ROOT / "backend/vision/rectified_measurement.py", ROOT / "backend/pid_control/restart_response.py"]
        code.extend(ROOT / "backend/campaign" / name for name in
                    ("chapter3_controllers.py", "chapter3_runtime.py", "decoupled_controller.py", "live_gateway.py",
                     "models.py", "protocols.py", "tier1_control.py", "tier1_runtime.py", "tier1_supervision.py", "tier1_theory.py"))
        hash_value = seal(stage, code=code, inputs={**wall_inputs, **inputs})
        stage.rename(output)
    print(f"{output}  {hash_value}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
