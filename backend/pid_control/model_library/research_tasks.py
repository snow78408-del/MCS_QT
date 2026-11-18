"""Declared synthetic task generation and strict external task-manifest intake."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
import math
from pathlib import Path

import numpy as np

from ..historical_adapter import MeasurementAnchor
from ..historical_adapter import flow_features
from .neural_prior import GaussianBelief
from .neural_prior import MetaTask, NeuralPrior
from .offline_control import DOMAIN, ORIGIN, SimulationCase, TwoLagPlant
from .physical_features import PhysicalContext


def synthetic_context(seed: int) -> PhysicalContext:
    rng = np.random.default_rng(seed)
    values = dict(width_um=float(rng.uniform(40., 65.)), depth_um=float(rng.uniform(35., 60.)),
                  orifice_um=float(rng.uniform(25., 40.)), orifice_length_um=float(rng.uniform(25., 60.)),
                  continuous_viscosity_pa_s=float(rng.uniform(.0015, .008)),
                  dispersed_viscosity_pa_s=float(rng.uniform(.0008, .003)),
                  interfacial_tension_n_m=float(rng.uniform(.012, .035)),
                  continuous_density_kg_m3=float(rng.uniform(850., 1100.)), continuous_channel=1)
    return PhysicalContext("synthetic-offline-v1", **values,
                           sources={k: f"declared-synthetic-context/{seed}" for k in values})


def anchor_for_context(context: PhysicalContext) -> MeasurementAnchor:
    if context.width_um is None or context.depth_um is None:
        raise ValueError("declared measurement geometry required for conditional diameter conversion")
    initial = MeasurementAnchor(*ORIGIN, 100., 1.5, context.width_um, context.depth_um,
                                context.measurement_domain, "declared synthetic measurement convention")
    return MeasurementAnchor(*ORIGIN, initial.length_for_target(75.), 1.5, context.width_um, context.depth_um,
                              context.measurement_domain, initial.source)


def physics_conditioned_case(case: SimulationCase, context: PhysicalContext) -> SimulationCase:
    if None in (context.width_um, context.continuous_viscosity_pa_s, context.interfacial_tension_n_m):
        raise ValueError("synthetic generator requires its declared generating physical conditions")
    # These are declared synthetic correlations, not inferred microfluidic laws.
    scale1 = (50. / context.width_um) * (context.continuous_viscosity_pa_s / .003) ** .2
    scale2 = (context.interfacial_tension_n_m / .02) ** .15 * (context.width_um / 50.) ** .3
    return replace(case, q1_gain=case.q1_gain * scale1, q2_gain=case.q2_gain * scale2,
                   switched_q2_gain=case.switched_q2_gain * scale2)


def synthetic_meta_tasks(seed: int, count: int, *, prefix: str, samples: int = 24) -> tuple[list[MetaTask], list[dict]]:
    if (type(count) is not int or not 1 <= count <= 128 or type(samples) is not int or not 12 <= samples <= 64
            or type(seed) is not int or not 0 <= seed < 2**31 or not prefix):
        raise ValueError("bounded explicit synthetic task dataset required")
    rng = np.random.default_rng(seed)
    tasks, records = [], []
    for index in range(count):
        task_seed = int(rng.integers(2**30))
        context = synthetic_context(task_seed)
        anchor = anchor_for_context(context)
        case = physics_conditioned_case(SimulationCase(f"meta/{prefix}/{index}", "development"), context)
        case = replace(case, q1_gain=case.q1_gain * rng.uniform(.8, 1.2),
                       q2_gain=case.q2_gain * rng.uniform(.8, 1.2), curvature=float(rng.uniform(.001, .009)))
        world = TwoLagPlant(case, task_seed)
        flows = []
        while len(flows) < samples:
            q = (float(rng.uniform(50., 70.)), float(rng.uniform(20., 25.)))
            if DOMAIN.contains(q):
                flows.append(q)
        labels = [math.log(anchor.length_for_target(world.scoring_equilibrium(q)) / anchor.length_px)
                  + float(rng.normal(0., .003)) for q in flows]
        task_id = f"synthetic/{prefix}/{seed}/{index}"
        task = MetaTask(task_id, task_id, np.asarray([context.encode(q) for q in flows]), np.asarray(labels),
                        tuple(f"{task_id}/independent-static/{i}" for i in range(samples)))
        tasks.append(task)
        records.append(dict(task_id=task_id, chip_id=task_id, context=asdict(context), seed=task_seed,
                            case=asdict(case), flows=flows, labels=labels, sample_ids=list(task.sample_ids),
                            source_kind="synthetic_only"))
    return tasks, records


def assert_task_holdout(training: list[MetaTask], testing: list[MetaTask]) -> None:
    for key in ("task_id", "chip_id"):
        if {getattr(t, key) for t in training} & {getattr(t, key) for t in testing}:
            raise ValueError("meta holdout leaks a chip or task identity")
    if {s for t in training for s in t.sample_ids} & {s for t in testing for s in t.sample_ids}:
        raise ValueError("meta holdout leaks experimental source samples")
    if {t.source_kind for t in training} != {t.source_kind for t in testing}:
        raise ValueError("synthetic/experimental evidence domains must be reported separately")


def evaluate_meta_adaptation(prior: NeuralPrior, training: list[MetaTask], testing: list[MetaTask],
                             budgets: tuple[int, ...] = (0, 1, 2, 4, 8)) -> dict:
    assert_task_holdout(training, testing)
    rows = []
    for task in testing:
        phi = prior.features(task.features)
        for count in budgets:
            if type(count) is not int or not 0 <= count <= len(task.labels) - 2:
                raise ValueError("adaptation must leave independent query observations")
            belief = prior.belief()
            for i in range(count):
                belief.observe(phi[i], float(task.labels[i]))
            mean, variance = belief.predict(phi[8:])
            if count > 8:
                raise ValueError("fixed held-out query suffix starts after eight adaptation samples")
            truth = task.labels[8:]
            std = np.sqrt(variance + belief.noise_variance)
            rows.append(dict(task_id=task.task_id, chip_id=task.chip_id, budget=count,
                rmse_log_length=float(np.sqrt(np.mean((mean - truth) ** 2))),
                coverage90=float(np.mean(abs(mean - truth) <= 1.644853626951 * std)),
                width90=float(np.mean(2 * 1.644853626951 * std)), confidence_calibrated=False,
                prediction=mean.tolist(), truth=truth.tolist(), variance=(variance + belief.noise_variance).tolist()))
    return dict(rows=rows, source_kind=testing[0].source_kind,
                summary={str(n): {key: float(np.mean([r[key] for r in rows if r["budget"] == n]))
                                 for key in ("rmse_log_length", "coverage90", "width90")} for n in budgets})


def evaluate_fixed_adaptation(training: list[MetaTask], testing: list[MetaTask],
                              budgets: tuple[int, ...] = (0, 1, 2, 4, 8)) -> dict:
    assert_task_holdout(training, testing)
    rows = []
    for task in testing:
        flows = np.exp(task.features[:, :2]) * np.asarray(ORIGIN)
        phi = np.asarray([flow_features(q, True) - flow_features(ORIGIN, True) for q in flows])
        for count in budgets:
            if type(count) is not int or not 0 <= count <= 8 or len(task.labels) < 10:
                raise ValueError("independent suffix after eight support positions required")
            belief = GaussianBelief([-.5, .25, .04, .05, -.03], np.eye(5) * .25**2, .02**2)
            for i in range(count):
                belief.observe(phi[i], float(task.labels[i]))
            mean, variance = belief.predict(phi[8:])
            truth = task.labels[8:]
            std = np.sqrt(variance + belief.noise_variance)
            rows.append(dict(task_id=task.task_id, chip_id=task.chip_id, budget=count,
                rmse_log_length=float(np.sqrt(np.mean((mean - truth)**2))),
                coverage90=float(np.mean(abs(mean - truth) <= 1.644853626951 * std)),
                width90=float(np.mean(2 * 1.644853626951 * std)), confidence_calibrated=False,
                prediction=mean.tolist(), truth=truth.tolist(), variance=(variance + belief.noise_variance).tolist()))
    return dict(rows=rows, source_kind=testing[0].source_kind,
                summary={str(n): {key: float(np.mean([r[key] for r in rows if r["budget"] == n]))
                                 for key in ("rmse_log_length", "coverage90", "width90")} for n in budgets})


def read_task_manifest(path: Path) -> list[MetaTask]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "registered-neural-tasks-v1" or not isinstance(payload.get("tasks"), list):
        raise ValueError("explicit registered neural task manifest required")
    if payload.get("reference_flow_ul_min") != list(ORIGIN) or payload.get("output") != "log_length_ratio":
        raise ValueError("manifest must declare reference Q=(60,22) and log-length ratio units")
    tasks = []
    for item in payload["tasks"]:
        if (not isinstance(item.get("admission_evidence"), str) or not item["admission_evidence"].strip()
                or item.get("pump_status") != "verified_post_replacement"):
            raise ValueError("registered post-replacement pump status and admission evidence required")
        context = PhysicalContext(**item["physical_context"])
        if context.continuous_channel != 1:
            raise ValueError("this trained feature convention requires declared continuous phase at channel1")
        samples = item["samples"]
        # Each row must be an independently sourced curve summary. Adjacent
        # video bins cannot become separate support/query experiments.
        sessions = [s["session_id"] for s in samples]
        if len(set(sessions)) != len(sessions) or not all(isinstance(v, str) and v for v in sessions):
            raise ValueError("meta samples must not split one experimental session")
        if any(not DOMAIN.contains(s["flow_ul_min"]) for s in samples):
            raise ValueError("registered task flows exceed the declared research model domain")
        for sample in samples:
            fingerprint = sample.get("source_sha256", "")
            if (not isinstance(sample.get("source"), str) or not sample["source"].strip()
                    or len(fingerprint) != 64 or any(c not in "0123456789abcdef" for c in fingerprint)
                    or sample.get("quality_accepted") is not True or sample.get("role") != "adaptation"):
                raise ValueError("source hash, accepted quality and explicit adaptation role required")
        tasks.append(MetaTask(item["task_id"], item["chip_id"],
            np.asarray([context.encode(s["flow_ul_min"]) for s in samples]),
            np.asarray([s["log_length_ratio"] for s in samples]), tuple(s["source_id"] for s in samples),
            source_kind="registered_experimental", post_replacement_registered=item["post_replacement_registered"],
            measurement_valid=item["measurement_valid"], measurement_domain=context.measurement_domain))
    return tasks
