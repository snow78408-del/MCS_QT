"""Reproducible randomized target coverage with explicit bounded transitions."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np

from backend.pid_control.model_library.models import digest, valid_flows


@dataclass(frozen=True)
class RandomSurveyConfig:
    seed: int
    q1_min: float = 30.
    q1_max: float = 90.
    q2: float = 20.
    reference_q1: float = 60.
    target_count: int = 7
    targets_per_block: int = 2
    max_step_fraction: float = .25
    max_step_ul_min: float = 10.
    targets: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if (type(self.seed) is not int or not 0 <= self.seed < 2**32
                or type(self.target_count) is not int or not 3 <= self.target_count <= 24
                or type(self.targets_per_block) is not int or not 1 <= self.targets_per_block <= 2
                or any(isinstance(v, bool) or not math.isfinite(v) for v in
                       (self.q1_min, self.q1_max, self.q2, self.reference_q1, self.max_step_fraction, self.max_step_ul_min))
                or not 30 <= self.q1_min < self.q1_max <= 110
                or self.q2 != 20. or not self.q1_min <= self.reference_q1 <= self.q1_max
                or not .01 <= self.max_step_fraction <= .25
                or not .1 <= self.max_step_ul_min <= 25.
                or not valid_flows((self.q1_min, self.q2))):
            raise ValueError("bounded random survey settings and current pump flow gap required")
        if self.targets and (len(self.targets) != self.target_count
                or len(set(self.targets)) != len(self.targets)
                or any(isinstance(v, bool) or not math.isfinite(v)
                       or not self.q1_min <= v <= self.q1_max for v in self.targets)):
            raise ValueError("unique explicit targets within declared range required")


def _route(before: float, after: float, fraction: float, maximum: float) -> list[float]:
    result = []
    while abs(after - before) > min(fraction * before, maximum) + 1e-8:
        step = min(fraction * before, maximum)
        before = round(before + (step if after > before else -step), 6)
        result.append(before)
        if len(result) > 128:
            raise ValueError("transition route exceeds action budget")
    return result


def random_campaign(config: RandomSurveyConfig, context_key: str) -> dict:
    if not context_key:
        raise ValueError("private chip context required")
    rng = np.random.default_rng(config.seed)
    if config.targets:
        targets = list(map(float, config.targets))
    else:
        # Endpoints plus one sample from each interior stratum; preserve gaps.
        edges = np.linspace(config.q1_min, config.q1_max, config.target_count - 1)
        targets = [config.q1_min, config.q1_max]
        targets += [round(float(rng.uniform(a + .05*(b-a), b - .05*(b-a))), 3)
                    for a, b in zip(edges[:-1], edges[1:])]
    order = rng.permutation(targets).tolist()
    configuration = dict(asdict(config), targets=list(config.targets))
    blocks = []
    for start in range(0, len(order), config.targets_per_block):
        stages = [dict(label="reference", stage_kind="reference", q1_ul_min=config.reference_q1,
                       q2_ul_min=config.q2, duration_s=180.)]
        previous = config.reference_q1
        for position, target in enumerate(order[start:start + config.targets_per_block], start):
            for ramp in _route(previous, target, config.max_step_fraction, config.max_step_ul_min):
                stages.append(dict(label=f"transition_{len(stages)}", stage_kind="conditioning_transition",
                                   q1_ul_min=ramp, q2_ul_min=config.q2, duration_s=0.))
            stages.append(dict(label=f"target_{position}", stage_kind="adaptation", target_index=position,
                               q1_ul_min=target, q2_ul_min=config.q2, duration_s=180.))
            previous = target
        if len(stages) > 128:
            raise ValueError("fill block exceeds 128 actions; increase step size or reduce targets")
        design = dict(schema="randomized-fixed-q2-v1", config=configuration, seed=config.seed,
                      context_key=context_key, block_index=len(blocks), randomized_target_order=order,
                      stages_sha256=digest(stages), reference_policy="measured_start_of_each_fill_block",
                      interpretation="continuous_input_history_with_verified_stop_restart_transactions")
        blocks.append(dict(sampling_design=design, identification_stages=stages))
    payload = dict(schema="randomized-chip-campaign-v1", context_key=context_key, config=configuration,
                   target_order=order, blocks=blocks, control_authorized=False, hardware_requested=False)
    return dict(**payload, campaign_id=digest(payload))


def design_errors(stages: list[dict], design: dict, context_key: str) -> list[str]:
    try:
        cfg = RandomSurveyConfig(**{**design["config"], "targets": tuple(design["config"].get("targets", ()))})
        expected = random_campaign(cfg, context_key)["blocks"][design["block_index"]]
        if (type(design["block_index"]) is not int or design["block_index"] < 0
                or design != expected["sampling_design"] or stages != expected["identification_stages"]):
            raise ValueError("randomized sequence differs from frozen seed/block")
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        return [f"Random survey design rejected: {exc}"]
    return []


def observation_seconds(stage: dict) -> float:
    return 0. if stage.get("stage_kind") == "conditioning_transition" else 180.


def delivery_budget(stages: list[dict], transaction_s: float) -> tuple[float, float]:
    """Upper flow during each stop/write/restart, observation, and final stop."""
    used = np.zeros(2)
    previous = np.array([stages[0]["q1_ul_min"], stages[0]["q2_ul_min"]], float)
    for stage in stages:
        target = np.array([stage["q1_ul_min"], stage["q2_ul_min"]], float)
        used += (np.maximum(previous, target) + .5) * transaction_s / 60.
        used += (target + .5) * observation_seconds(stage) / 60.
        previous = target
    used += (previous + .5) * .5
    return tuple(map(float, used))
