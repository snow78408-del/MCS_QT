"""Deterministic, zero-hardware Chapter 3 evaluation on archived optical curves."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, replace
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
from typing import Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.campaign import CampaignProtocol, FlowPair, MockTSPumpPlant, WindowObservation, run_multi_arm_closed_loop
from backend.campaign.chapter3_controllers import (
    AdaptiveSparseMPCController, CalibratedPIController, FixedModelMPCController, StandardOnlineMPCController,
)
from backend.campaign.chapter3_runtime import encoded_flow
from backend.campaign.decoupled_controller import diameter_um_to_log_ratio, log_ratio_to_diameter_um
from backend.pid_control.model_library.steady_specialization import SteadyNode

COHORT = Path("E:/MCS_QT_Data/analysis/quality_calibration_20261128_v1/cohort.json")
OUTPUT = Path("E:/MCS_QT_Data/analysis/chapter3_local_mpc_20261203")
ARM_NAMES = ("pi", "fixed_mpc", "adaptive_mpc", "online_mpc_no_gate")
BASELINE_WAIT_S = 140.0
BASELINE_DURATION_S = BASELINE_WAIT_S + 60.0
DYNAMICS = ((12.0, 15.0), (16.0, 22.5), (20.0, 30.0))


@dataclass(frozen=True, slots=True)
class ChipCurve:
    name: str
    nodes: tuple[SteadyNode, ...]
    holdout: int

    @property
    def diameters(self) -> tuple[float, ...]:
        return tuple(log_ratio_to_diameter_um(math.log(node.mean_ratio)) for node in self.nodes)


def load_curves(path: Path) -> tuple[list[ChipCurve], dict[str, str]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    curves, exclusions = [], {}
    for chip in payload["chips"]:
        name = chip["chip"]
        nodes = {}
        for attempt in chip.get("attempts", []):
            if attempt["state"] != "usable" or not attempt.get("node"):
                continue
            raw = attempt["node"]
            q1, q2 = raw["flow"]
            if not 30.0 <= q1 <= 80.0 or abs(q2 - 20.0) > 0.05:
                continue
            flow = encoded_flow(FlowPair(q1, q2)).as_tuple()
            nodes[flow] = SteadyNode(
                chip=name, domain=raw["domain"], flow=flow, mean_ratio=raw["mean_ratio"],
                standard_error=max(raw["standard_error"], 0.003),
                source_sha256=tuple(raw["source_sha256"]), quality_scope=raw["quality_scope"],
            )
        points = tuple(nodes[key] for key in sorted(nodes))
        if not chip["donor_eligible"] or len(points) < 4:
            exclusions[name] = "archive scope excludes donor use or fewer than four usable low-oil nodes"
            continue
        diameters = [log_ratio_to_diameter_um(math.log(node.mean_ratio)) for node in points]
        low, high = min(diameters), max(diameters)
        viable = [i for i in range(1, len(points) - 1) if low + .8 < diameters[i] < high - .8]
        if not viable:
            exclusions[name] = "no interior observed target with distinct directional starting sizes"
            continue
        holdout = min(viable, key=lambda i: (abs(diameters[i] - (low + high) / 2), i))
        curves.append(ChipCurve(name, points, holdout))
    if len(curves) < 2:
        raise ValueError("At least two archived curves must support independent interior targets")
    return curves, exclusions


@dataclass(frozen=True, slots=True)
class Case:
    chip: str
    family: str
    direction: str
    model_gain_error: float
    drift_um: float
    delay_s: float
    tau_s: float
    seed: int
    order: tuple[str, ...]

    @property
    def case_id(self) -> str:
        return f"{self.chip}/{self.direction}/{self.family}/{self.seed}"


def planned_cases(curves: list[ChipCurve], seed: int) -> Iterable[tuple[ChipCurve, Case]]:
    configs = (
        *(( "mismatch", gain, 0.0) for gain in (0.0, -0.05, 0.05, -0.10, 0.10)),
        *(("drift", 0.0, drift) for drift in (-2.5, -1.8, 1.8, 2.5)),
        ("vision", 0.0, 0.0), ("rotation", 0.0, 0.0),
    )
    permutations = tuple(itertools.permutations(ARM_NAMES))
    for index, (curve, direction, (family, gain, drift)) in enumerate(
        itertools.product(curves, ("increase", "decrease"), configs)
    ):
        delay, tau = DYNAMICS[index % len(DYNAMICS)]
        yield curve, Case(curve.name, family, direction, gain, drift, delay, tau, seed + index,
                          permutations[index % len(permutations)])


class Simulation:
    """First-order response driven by delayed run-confirmed pump setpoints."""

    def __init__(self, curve: ChipCurve, case: Case, baseline: FlowPair):
        self.case = case
        self._x = tuple(n.flow[0] for n in curve.nodes)
        self._y = curve.diameters
        self._clock = 0.0
        self._input = baseline.q1_ul_min
        self._center = float(np.interp(self._input, self._x, self._y))
        self._pending: list[tuple[float, float]] = []
        self._window = 0
        self._origin = BASELINE_DURATION_S
        self._pump = MockTSPumpPlant(initial_flow=baseline)
        self.trace: list[dict] = []
        generator = np.random.default_rng(case.seed)
        self._noise = generator.normal(0.0, 0.045, 100)

    def current_flow(self) -> FlowPair:
        return self._pump.current_flow

    def remaining_volume_ul(self) -> tuple[float, float]:
        return self._pump.remaining_volume_ul()

    def _evolve(self, end: float) -> None:
        goal = float(np.interp(self._input, self._x, self._y))
        self._center = goal + (self._center - goal) * math.exp(-(end - self._clock) / self.case.tau_s)
        self._clock = end

    def _advance(self, end: float) -> None:
        while self._pending and self._pending[0][0] <= end:
            instant, new_flow = self._pending.pop(0)
            self._evolve(instant)
            self._input = new_flow
        self._evolve(end)

    def apply_flow(self, flow: FlowPair, *, kind: str):
        # The shared pump supplies stop, verify, write/read, start, and run milestones.
        self._pump.advance_time(0.1)
        tx = self._pump.apply_flow(flow, kind=kind)
        self._pending.append((float(tx.run_verified_s) + self.case.delay_s, tx.readback.q1_ul_min))
        self._advance(self._pump.clock_s)
        if kind == "baseline_reset":
            self._origin = self._pump.clock_s + BASELINE_DURATION_S
        return tx

    def observe_window(self) -> WindowObservation:
        start = self._pump.clock_s
        end = start + 10.0
        mid = start + 5.0
        self._window += 1
        self._advance(mid)
        t = mid - self._origin
        truth = self._center + self.case.drift_um * min(1.0, max(0.0, (t - 360.0) / 120.0))
        sample = truth + float(self._noise[min(99, max(0, int(t // 10)))]) if t >= 0 else truth
        label, valid, cv, drops, interference = "complete_droplet", 20, 0.45, 24, None
        if self.case.family == "vision":
            if 380.0 <= t < 400.0:
                sample += 1.8
                cv, drops, interference = 10.0, 3, "noise"
            elif 430.0 <= t < 460.0:
                label, valid, interference = "occluded", 6, "occluded"
            elif 500.0 <= t < 520.0:
                label, valid, interference = "unbroken_filament", 0, "filament"
        self._advance(end)
        self._pump.advance_time(10.0)
        self.trace.append({"window_index": self._window, "t_s": t, "true_diameter_um": truth,
                           "interference": interference})
        return WindowObservation(
            self._pump.epoch_id, self._window, start, end, valid, 20, sample if valid else None,
            sample if valid else None, cv_percent=cv, regime_label=label,
            flow_readback=self.current_flow(), effective_droplet_count=drops,
            filament_frame_fraction=1.0 if label == "unbroken_filament" else 0.0,
        )

    def verify_stop(self) -> dict:
        return self._pump.verify_stop()


def build_run(curve: ChipCurve, case: Case):
    diameters = curve.diameters
    choose = min if case.direction == "increase" else max
    endpoint = choose(range(len(diameters)), key=diameters.__getitem__)
    baseline_node = curve.nodes[endpoint]
    baseline = FlowPair(*baseline_node.flow)
    start_diameter = diameters[endpoint]
    target = diameters[curve.holdout]
    fitted = tuple(
        replace(node, mean_ratio=math.exp(diameter_um_to_log_ratio(
            start_diameter + (diameters[i] - start_diameter) * (1.0 + case.model_gain_error)
        ))) for i, node in enumerate(curve.nodes) if i != curve.holdout
    )
    fit_flow = np.array([n.flow[0] for n in fitted])
    fit_size = np.array([log_ratio_to_diameter_um(math.log(n.mean_ratio)) for n in fitted])
    ordered = sorted(range(len(fitted)), key=lambda i: abs(fit_flow[i] - baseline.q1_ul_min))[:3]
    gain = float(np.polyfit(fit_flow[ordered], fit_size[ordered], 1)[0])
    if abs(gain) < 1e-6:
        raise ValueError(f"Degenerate PI gain for {case.case_id}")
    grid = sorted(
        set(FlowPair(*node.flow) for node in curve.nodes)
        | {encoded_flow(FlowPair(q1, baseline.q2_ul_min))
           for q1 in range(math.ceil(curve.nodes[0].flow[0]), math.floor(curve.nodes[-1].flow[0]) + 1, 2)},
        key=lambda flow: flow.q1_ul_min,
    )
    # Same declared design estimates for all feedback arms. The plant parameters remain evaluation inputs.
    estimated_delay, estimated_tau = 16.0, 22.5
    shared = dict(grid_flows=grid, calibration_nodes=fitted, delay_s=estimated_delay, max_step_ul_min=12.0)
    controllers = (
        CalibratedPIController(grid_flows=grid, local_gain_um_per_ul_min=gain, delay_s=estimated_delay,
                               tau_s=estimated_tau, max_step_ul_min=12.0),
        FixedModelMPCController(**shared), AdaptiveSparseMPCController(**shared),
        StandardOnlineMPCController(**shared),
    )
    protocol = CampaignProtocol(
        case.case_id, "sjr1", "multi_arm_closed_loop", curve.name, "archived water-in-oil surrogate",
        baseline, target, .01 * target, fixed_q2_ul_min=baseline.q2_ul_min,
        metadata={"chapter3": {"baseline_wait_s": BASELINE_WAIT_S, "baseline_timeout_s": 270.0,
                               "watch_duration_s": 600.0, "max_step_ul_min": 12.0}},
    )
    simulator = Simulation(curve, case, baseline)
    result = run_multi_arm_closed_loop(simulator, protocol, {arm.name: arm for arm in controllers}, order=case.order)
    return protocol, result, simulator.trace


def _write_json(path: Path, data) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)


def benchmark(cohort: Path, output: Path, seed: int) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    curves, exclusions = load_curves(cohort)
    cases = list(planned_cases(curves, seed))
    output.mkdir(exist_ok=False, parents=True)
    sources = [Path(__file__), *Path(__file__).resolve().parents[1].joinpath("backend", "campaign").glob("*.py")]
    provenance = {
        "offline_simulation": True, "hardware_operations": 0, "seed": seed,
        "cohort": str(cohort.resolve()), "cohort_sha256": hashlib.sha256(cohort.read_bytes()).hexdigest(),
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},
        "size_scope": "Archive axial L/W converted to conditional equivalent diameter with assumed 50 x 50 um geometry",
        "dynamics_scope": "First-order lag and delay are scenario assumptions; pump stages use the project TS mock",
        "exclusions": exclusions,
        "cases": [{name: getattr(case, name) for name in Case.__dataclass_fields__} for _, case in cases],
    }
    _write_json(output / "protocol.json", provenance)
    rows, paired = [], []
    with (output / "trajectories.ndjson").open("x", encoding="utf-8") as trajectory:
        for curve, case in cases:
            protocol, result, trace = build_run(curve, case)
            observed = {r["window_index"]: r for r in trace}
            for name, arm in result["arms"].items():
                stop_during_vision = sum(
                    evidence["kind"] in ("nominal_step", "feedback_correction")
                    and observed.get(evidence["window_index"], {}).get("interference") is not None
                    for evidence in arm.get("decisions", [])
                )
                rows.append({"case": case.case_id, "chip": case.chip, "family": case.family, "direction": case.direction,
                             "arm": name, "status": arm["status"], "active_arrival": arm["active_arrival_proven"],
                             "comparable": result["comparable"], "stop_verified": result["stop_verified"],
                             "restarts": arm.get("confirmed_restarts"), "corrections": arm.get("feedback_corrections"),
                             "oil_ul": arm.get("cumulative_oil_ul"), "hold_s": arm.get("time_to_confirmed_hold_s"),
                             "ratio": arm.get("final_q1_q2_ratio"), "vision_action_requests": stop_during_vision})
            paired.extend({"case": case.case_id, **p} for p in result["pairwise_win_ratio"])
            record = {"case": case.case_id, "family": case.family, "protocol": protocol.to_dict(),
                      "curve_q1": [n.flow[0] for n in curve.nodes], "curve_diameter_um": curve.diameters,
                      "result": result, "plant_trace": trace}
            trajectory.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    with (output / "per_scenario.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    def arm_summary(subset):
        return {
            name: {
                "planned": len(batch), "active_arrivals": sum(r["active_arrival"] for r in batch),
                **{key: float(np.mean(values)) if values else None for key in ("restarts", "oil_ul", "hold_s")
                   if (values := [r[key] for r in batch if r[key] is not None]) or batch},
            }
            for name in ARM_NAMES if (batch := [r for r in subset if r["arm"] == name])
        }
    result = {"offline_simulation": True, "hardware_operations": 0, "scenarios": len(cases),
              "arms": arm_summary(rows),
              "by_chip": {curve.name: arm_summary([r for r in rows if r["chip"] == curve.name]) for curve in curves},
              "pairwise": paired, "exclusions": exclusions}
    _write_json(output / "summary.json", result)
    report = ["# 第三章本片局部 MPC 离线对比", "", "offline_simulation=True, hardware_operations=0",
              "", provenance["size_scope"], provenance["dynamics_scope"], "",
              "| Arm | Active holds / planned | Mean restarts | Mean oil (µL) | Mean hold time (s) |",
              "| --- | --- | --- | --- | --- |"]
    for name, row in result["arms"].items():
        report.append(f"| {name} | {row['active_arrivals']}/{row['planned']} | {row['restarts']} | {row['oil_ul']} | {row['hold_s']} |")
    report += ["", "Each planned arm contributes to the arrival denominator. Hold-time means use observed holds.",
               "Per-chip results, all failures and paired outcomes are in summary.json and per_scenario.csv.", ""]
    with (output / "report.md").open("x", encoding="utf-8") as handle:
        handle.write("\n".join(report))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    result = benchmark(args.cohort, args.output, args.seed)
    print(json.dumps({"scenarios": result["scenarios"], "arms": result["arms"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
