"""Frozen, paired offline integration of all six research directions."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, replace
import json
import math

import numpy as np

from .active_design import DesignSettings, assimilate_curves, collect_neural_probe, select_dual_probe
from .learning_policy import ReuseIdentity
from .models import canonical
from .multistage_mpc import MultistageMPC, TreeSettings
from .neural_prior import NeuralPrior
from .neural_private import NeuralPrivateLibrary
from .offline_control import (ORIGIN, ScenarioMPC, SimulationCase, calibrated_bank, declared_cases,
                              initial_surrogates, synthetic_anchor)
from .offline_environment import OfflineDropletEnv, run_episode
from .research_tasks import anchor_for_context, physics_conditioned_case, synthetic_context


INTEGRATED_PROFILES = ("legacy_single", "fixed_bayes_expected", "neural_no_physics_tree",
    "neural_physics_nominal", "neural_physics_tree_no_detector", "neural_physics_tree_cusum",
    "neural_physics_tree_bocpd", "neural_dual_tree_bocpd")
FIXED_NODES = ((54., 22.), (60., 25.), (66., 22.), (60., 20.))
TASK_TARGETS = ((76.5, 74.5), (74., 76.), (77., 75.))


def integrated_protocol(*, seeds: tuple[int, ...] = (607, 809), tasks: int = 3, duration_s: int = 240,
                        training_iterations: int = 240) -> dict:
    if (not seeds or len(seeds) > 3 or len(set(seeds)) != len(seeds)
            or any(type(v) is not int or not 0 <= v < 2**31 for v in seeds)
            or type(tasks) is not int or not 1 <= tasks <= 3
            or type(duration_s) is not int or not 180 <= duration_s <= 300 or duration_s % 10
            or type(training_iterations) is not int or not 1 <= training_iterations <= 5000):
        raise ValueError("bounded integrated study protocol required")
    return json.loads(canonical(dict(schema="six-directions-offline-v1", seeds=list(seeds), tasks=tasks,
        duration_s=duration_s, training_iterations=training_iterations,
        meta_train_seed=12001, meta_train_tasks=32, meta_test_seed=99017, meta_test_tasks=16,
        meta_samples_per_task=24, cases=[asdict(c) for c in declared_cases()], profiles=list(INTEGRATED_PROFILES),
        tree_settings=asdict(TreeSettings()), fixed_nodes=FIXED_NODES, targets=TASK_TARGETS,
        context_change_task=3, diagnostic_liquid_budget_per_context_ul=1000., diagnostic_time_budget_per_context_s=720.,
        curve_noise_variance_floor=.0004, dual_settings=asdict(DesignSettings(maximum_probes=4)),
        synthetic_only=True, real_chip_ids_inferred=False, verification_is_blind=False,
        hardware_requested=False, control_authorized=False)))


def _legacy_curves(curves: list[dict], context) -> list[dict]:
    anchor, legacy = anchor_for_context(context), synthetic_anchor()
    converted = []
    for curve in curves:
        labels = []
        for value in curve["log_lengths"]:
            diameter = anchor.diameter(anchor.length_px * math.exp(value)) if value is not None else None
            labels.append(math.log(legacy.length_for_target(diameter) / legacy.length_px) if diameter is not None else None)
        converted.append(dict(curve, log_lengths=labels))
    return converted


def run_integrated_workload(case: SimulationCase, seed: int, profile: str, protocol: dict,
                            priors: dict[str, NeuralPrior]) -> tuple[dict, NeuralPrivateLibrary]:
    if profile not in INTEGRATED_PROFILES:
        raise ValueError("unknown integrated controller profile")
    if protocol != integrated_protocol(seeds=tuple(protocol["seeds"]), tasks=protocol["tasks"],
            duration_s=protocol["duration_s"], training_iterations=protocol["training_iterations"]):
        raise ValueError("modified integrated study protocol")
    private = NeuralPrivateLibrary()
    tasks = []
    context1, context2 = synthetic_context(seed), synthetic_context(seed + 9000)
    # Batch change preserves the chip geometry and changes only fluid properties.
    fluid_names = ("continuous_viscosity_pa_s", "dispersed_viscosity_pa_s", "interfacial_tension_n_m",
                   "continuous_density_kg_m3")
    changes = {name: getattr(context2, name) for name in fluid_names}
    sources = dict(context1.sources)
    sources.update({name: context2.sources[name] for name in fluid_names})
    context2 = replace(context1, **changes, sources=sources)
    spent = defaultdict(float)
    elapsed = defaultdict(float)
    for index in range(protocol["tasks"]):
        context = context1 if index < 2 else context2
        identity = ReuseIdentity(f"synthetic-integrated/{case.name}/{seed}", "delivery-v1", f"fluid-{1 if index < 2 else 2}",
                                 context.measurement_domain, (1.5, context.width_um, context.depth_um))
        world = physics_conditioned_case(case, context)
        env = OfflineDropletEnv(world, seed, duration_s=protocol["duration_s"], noise_seed=seed + 60000 + index)
        baseline, _ = env.reset()
        targets = TASK_TARGETS[index]
        curves, decisions, cache_hit = [], [], False
        neural = profile.startswith("neural")
        prior = priors["without_physics" if profile == "neural_no_physics_tree" else "with_physics"]
        if neural:
            restored = private.restore(identity, context, prior)
            cache_hit = restored is not None
            if restored is not None:
                belief, curves = restored
            else:
                belief = prior.belief()
                belief.noise_variance = max(belief.noise_variance, protocol["curve_noise_variance_floor"])
            new_curves = []
            if profile == "neural_dual_tree_bocpd":
                design = DesignSettings(**protocol["dual_settings"])
                design = replace(design, horizon_tasks=max(1, min(2 - index, protocol["tasks"] - index)))
                while True:
                    decision = select_dual_probe(prior, belief, context, target_um=targets[0],
                        used=[c["q_after"] for c in curves],
                        remaining_liquid_ul=max(0., protocol["diagnostic_liquid_budget_per_context_ul"] - spent[identity.key]),
                        remaining_time_s=max(0., protocol["diagnostic_time_budget_per_context_s"] - elapsed[identity.key]),
                        settings=design)
                    decisions.append(decision)
                    if decision["flow"] is None:
                        break
                    curve = collect_neural_probe(world, seed, len(curves), decision["flow"], context,
                                                 noise_seed=seed + 20000 + index * 100 + len(curves))
                    assimilate_curves(prior, belief, context, [curve])
                    curves.append(curve)
                    new_curves.append(curve)
                    spent[identity.key] += curve["declared_cost_ul"]
                    elapsed[identity.key] += 180.
            elif not cache_hit:
                curves = [collect_neural_probe(world, seed, i, q, context, noise_seed=seed + 20000 + index * 100 + i)
                          for i, q in enumerate(FIXED_NODES)]
                assimilate_curves(prior, belief, context, curves)
                new_curves = curves
            detector = "cusum" if profile.endswith("cusum") else "bocpd" if profile.endswith("bocpd") else "none"
            settings = TreeSettings(robust_horizon=0 if profile.endswith("nominal") else 2, detector=detector)
            controller = MultistageMPC(prior, context, baseline_um=baseline.mean_um, belief=belief, settings=settings)
        else:
            new_curves = []
            if profile == "fixed_bayes_expected":
                curves = [collect_neural_probe(world, seed, i, q, context, noise_seed=seed + 20000 + index * 100 + i)
                          for i, q in enumerate(FIXED_NODES)]
                new_curves = curves
                bank, _ = calibrated_bank(_legacy_curves(curves, context), "bayesian")
            else:
                bank = initial_surrogates()
            controller = ScenarioMPC(bank, mode="single" if profile == "legacy_single" else "expected", baseline_um=baseline.mean_um)
        run = run_episode(env, controller, target_pair=targets)
        version, evidence = None, {}
        if neural:
            history = [dict(measured=row["measured"], flow=row["decision"]["flow"], at_s=row["decision_at_s"])
                       for row in run["trace"]]
            snapshot = private.remember(identity, context, prior, controller.belief, curves,
                                          measured_history=history, changes=controller.events)
            version, evidence = snapshot["version"], controller.evidence
        diagnostic_cost = sum(c["declared_cost_ul"] for c in new_curves)
        total_cost = diagnostic_cost + sum(run["metrics"]["control_volume_ul"]) + sum(ORIGIN)
        tasks.append(dict(task_index=index, identity=asdict(identity), context=asdict(context),
                          cache_hit=cache_hit, new_probes=len(new_curves), diagnostic_volume_ul=diagnostic_cost,
                          total_volume_ul=total_cost, total_time_s=protocol["duration_s"] + 180 * len(new_curves),
                          curves=curves, acquisition=decisions, private_version=version, evidence=evidence, **run))
    return dict(case=case.name, split=case.split, seed=seed, profile=profile, tasks=tasks,
                source_kind="synthetic_only", control_authorized=False), private


def integrated_summary(workloads: list[dict]) -> dict:
    grouped = defaultdict(list)
    for workload in workloads:
        grouped[workload["profile"]].extend(workload["tasks"])
    return {profile: dict(tasks=len(rows), mean_mae_um=float(np.mean([r["metrics"]["mae_um"] for r in rows])),
                         mean_band_fraction=float(np.mean([r["metrics"]["band_fraction"] for r in rows])),
                         mean_total_volume_ul=float(np.mean([r["total_volume_ul"] for r in rows])),
                         probes=sum(r["new_probes"] for r in rows), cache_hits=sum(r["cache_hit"] for r in rows),
                         solver_failures=sum(r["metrics"]["solver_failures"] for r in rows),
                         solve_p95_ms=float(np.quantile([t["decision"]["solve_ms"] for r in rows for t in r["trace"]], .95)),
                         constraint_violations=sum(r["metrics"]["constraint_violations"] for r in rows))
            for profile, rows in grouped.items()}
