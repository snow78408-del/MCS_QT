"""Run paired attribution and rejection scenarios against saved PNGs and a mock TS plant."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import math
from pathlib import Path

from backend.campaign.decoupled_controller import DecoupledQualityMPCController, TargetAuthority, diameter_um_to_log_ratio
from backend.campaign.gates import evaluate_hold_qualification
from backend.campaign.live_gateway import ChronologicalFrameStream, MockTSPumpPlant, ReplayFrameBenchGateway
from backend.campaign.models import CampaignProtocol, FlowPair
from backend.pid_control.model_library.decoupled_quality_mpc import ChannelGeometry
from backend.pump_hardware.invariants import q1_is_strictly_above_q2
from backend.vision.default_recognition import load_yolo_bundle
from backend.vision.route1_recognition import Route1Optics, route1_proposal_inputs
from tools.analyze_generation_observation_pair import generation_walls
from tools.benchmark_library_size_curve import (
    COMMON_GRID, DEFAULT_COHORT, HistoricalShape, SteadyNode, TransitionReference, quality_profile,
)
from tools.offline_sprint_io import (
    ANALYSIS, CHIP_B, DEFAULT_REGISTRY, GENERATION, ROOT, SCALE_FILE, digest, hashes, offline_models, read,
    scale, seal, write,
)

OUTPUT = ANALYSIS / "fig3_attribution_dryrun_20261205"


class ConditionalReplayStream:
    """Explicit diagnostic mode for already-cropped recorded images."""

    def __init__(self, stream: ChronologicalFrameStream) -> None:
        self.stream = stream

    def next_frame(self, *, wrap: bool):
        sf = self.stream.next_frame(wrap=wrap)
        return replace(sf, geometry_status="offline_diagnostic_crop")


def optional_prior(mode: str) -> tuple[dict, list[str]]:
    if mode == "none":
        return {}, []
    cohort = read(DEFAULT_COHORT)
    donors = [chip for chip in cohort["chips"] if chip["donor_eligible"]]
    shapes = [HistoricalShape([SteadyNode(**row["node"]) for row in chip["attempts"] if row["state"] == "usable"])
              for chip in donors]
    return dict(prior_quality=quality_profile(donors), donor_reference=TransitionReference(shapes)), [
        donor["chip"] for donor in donors]


def simulate(scenario: str, mode: str, analyzer, *, binding: dict) -> dict:
    geometry_blocked = scenario == "geometry_offset_unresolved"
    stream = (ChronologicalFrameStream(CHIP_B / "chapter3_target76p4_20261204_210329/adaptive_mpc",
                                       phase_filter=("storage_pilot",))
              if geometry_blocked else
              ChronologicalFrameStream(GENERATION, phase_filter=("generation",), stride=10,
                                       phase_elapsed_range_s=(60., 180.),
                                       walls=generation_walls((540, 720))))
    start = FlowPair(50., 20.)
    pump = MockTSPumpPlant(initial_flow=start)
    optics = (stream if geometry_blocked else ConditionalReplayStream(stream))
    blackout = (5, 6) if scenario == "occlusion_20s" else ()
    gate = ReplayFrameBenchGateway(optics, pump, analyzer, frames_per_window=5, window_duration_s=10.,
                                   channel_width_um=binding["channel_width_um"],
                                   channel_height_um=binding["channel_depth_um"],
                                   volume_correction_factor=binding["volume_correction_factor"],
                                   inject_occluded_window_indices=blackout, reference_flow_q1=start.q1_ul_min,
                                   flow_diameter_shift_um_per_ul=binding["mock_static_diameter_slope"],
                                   reviewed_optical_intervals=binding.get("reviewed_optical_intervals", False))
    history = []
    transactions = []
    ledger = dict(exploration=0., switching=0., holding=0., failed=0.)
    readiness = [gate.observe_window()]
    while (len(readiness) < 3 and scenario != "out_of_domain" and not geometry_blocked
           and not readiness[-1].is_valid(binding["min_window_coverage"])):
        readiness.append(gate.observe_window())
    for window in readiness:
        bucket = "exploration" if window.is_valid(binding["min_window_coverage"]) else "failed"
        ledger[bucket] += window.flow_readback.q1_ul_min * 10. / 60.
    preflight = readiness[-1]
    prior, donors = optional_prior(mode)
    target = binding["target_diameter_um"]
    if scenario == "out_of_domain":
        target = 150.
    elif scenario == "occlusion_20s" and preflight.center_um is not None:
        target = preflight.center_um
    grid = tuple(FlowPair(*pair) for pair in COMMON_GRID)
    baseline = preflight.center_um
    chip_id = "fixed_flow_generation_20261204_diagnostic"
    nodes = ()
    if baseline is not None and (preflight.is_valid(binding["min_window_coverage"]) or scenario == "out_of_domain"):
        axial_ratio = math.exp(diameter_um_to_log_ratio(baseline, binding["channel_width_um"],
                                                       binding["channel_depth_um"], binding["volume_correction_factor"]))
        nodes = (SteadyNode(chip=chip_id, domain="source axial L/W", quality_scope="unvalidated_optical_candidate",
                            flow=start.as_tuple(), mean_ratio=axial_ratio, standard_error=.015 * axial_ratio,
                            source_sha256=tuple(sorted({r["source_sha256"] for r in gate.frame_audit_log}))),)
    controller = DecoupledQualityMPCController(
        grid_flows=grid, channel_geometry=ChannelGeometry(width_um=binding["channel_width_um"],
                                                        height_um=binding["channel_depth_um"]),
        volume_correction_factor=binding["volume_correction_factor"],
        calibration_nodes=nodes,
        target_authority=TargetAuthority((69., 83.), tuple((flow, (69., 83.)) for flow in grid)),
        **binding["controller"], **prior,
    )
    protocol = CampaignProtocol(protocol_id="fig3_offline_attribution", paper_track="sjr1", mode="paired_closed_loop",
                                chip_id=chip_id, fluid_system="archived_png_replay",
                                baseline_flow=start, target_diameter_um=target, tolerance_um=binding["tolerance_um"],
                                hold_windows=6, min_window_coverage=binding["min_window_coverage"],
                                window_period_s=10., max_acquisition_s=180.)
    if nodes:
        controller.reset(dict(baseline_um=baseline, baseline_flow=start.to_dict(), baseline_metrology=gate.metrology,
                              protocol=dict(target_diameter_um=target, tolerance_um=protocol.tolerance_um,
                                            min_window_coverage=protocol.min_window_coverage, fixed_q2_ul_min=20.,
                                            chip_id=chip_id)))
    actions = []
    for _ in range(14 if scenario in ("closed_loop", "occlusion_20s") else 3):
        observation = gate.observe_window()
        history.append(observation)
        action = controller.propose(observation, history, transactions)
        if geometry_blocked and action.reason == "missing_measured_baseline":
            reason = observation.measurement_quality
        else:
            reason = action.reason
        mark = observation.window_index in blackout
        bucket = "holding" if observation.is_valid(protocol.min_window_coverage) else "failed"
        ledger[bucket] += observation.flow_readback.q1_ul_min * 10. / 60.
        actions.append(dict(window=observation.window_index, action=action.kind, reason=reason, blackout=mark))
        if action.target_flow is not None:
            before = gate.remaining_volume_ul()[0]
            txn = gate.apply_flow(action.target_flow, kind=action.kind)
            ledger["switching" if txn.ok else "failed"] += before - gate.remaining_volume_ul()[0]
            transactions.append(txn)
            for candidate in (txn.requested, txn.encoded, txn.readback):
                if not q1_is_strictly_above_q2(*candidate.as_tuple()):
                    raise RuntimeError("Mock transaction violated requested, encoded or readback gap")
    stop = gate.verify_stop()
    hold = evaluate_hold_qualification(history, target_um=protocol.target_diameter_um,
                                       tolerance_um=protocol.tolerance_um,
                                       required_windows=protocol.hold_windows,
                                       min_coverage=protocol.min_window_coverage)
    readback_audit = [{kind: getattr(t, kind).q1_ul_min - getattr(t, kind).q2_ul_min
                       for kind in ("requested", "encoded", "readback")} for t in transactions]
    return dict(scenario=scenario, prior_mode=mode, donor_chips=donors, initial_flow=start.to_dict(),
                binding=binding, target_diameter_um=target, preflight=preflight.to_dict(),
                readiness_windows=[window.to_dict() for window in readiness],
                geometry_precheck=stream.geometry_precheck, metrology=gate.metrology,
                observations=[w.to_dict() for w in history], actions=actions, decisions=controller.decision_trace,
                transactions=[r.to_dict() for r in transactions], gap_ul_min=readback_audit, mock_stop=stop,
                hold=hold, oil_ul=ledger, flow_attempts=len(transactions),
                stop_restarts=sum(t.ok for t in transactions), corrections=sum(t.kind == "feedback_correction" and t.ok
                                                                               for t in transactions),
                frame_audit=gate.frame_audit_log,
                occlusion=dict(windows=list(blackout), seconds=len(blackout) * 10,
                               invalid_windows=sum(w.window_index in blackout and not w.is_valid(.9) for w in history),
                               wrong_adjustments=sum(a["blackout"] and a["action"] != "hold" for a in actions),
                               recovered=any(blackout and w.window_index > blackout[-1] and w.is_valid(.9) for w in history)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-mode", choices=("library", "none"), help="Run one attribution arm; omit for the full pair")
    parser.add_argument("--reviewed-replay", action="store_true",
                        help="Replay the steady archive through the reviewed optical chain in a new subdirectory")
    args = parser.parse_args()
    output = OUTPUT
    if args.reviewed_replay:
        if not (OUTPUT / "manifest.json").is_file():
            raise FileNotFoundError("A sealed primary replay is required")
        output = OUTPUT / "steady_baseline_replay"
    output.mkdir()
    offline_models(output)
    registry = read(DEFAULT_REGISTRY)
    base, model_hashes = load_yolo_bundle(Path(registry["bundle"]))
    if model_hashes[str(Path(registry["bundle"]))] != registry["sha256"]:
        raise ValueError("Default recognition bundle changed")
    optics = Route1Optics(refine_endpoints=False, cnn_supplements=False)

    def analyzer(gray):
        if args.reviewed_replay:
            return base.predict(gray, ignored_ranges=((367., 398.),))
        if gray.max() == gray.min():
            return dict(candidates=[])
        prepared = base.prepare(gray)
        proposals, native = route1_proposal_inputs(prepared, base.parameters["variant"], .45,
                                                   optics=optics, gray=gray)
        return dict(candidates=proposals, cnn_prob_native=native)

    um_per_px, u = scale()
    binding = dict(vision_sha256=model_hashes, scale_sha256=digest(SCALE_FILE), scale_um_per_px=um_per_px,
                   scale_u_um_per_px=u, channel_width_um=generation_width(um_per_px), channel_depth_um=50.,
                   volume_correction_factor=1., target_diameter_um=74.6 if args.reviewed_replay else 76., tolerance_um=1.,
                   min_window_coverage=.9, hold_windows=6, mock_static_diameter_slope=-.058,
                   reviewed_optical_intervals=args.reviewed_replay, capture_steady_elapsed_s=(60., 180.),
                   controller=dict(max_step_ul_min=22., settle_windows_after_move=2, persistent_error_windows=2,
                                   quality_floor=.45))
    runs = [simulate("closed_loop", mode, analyzer, binding=binding)
            for mode in ((args.prior_mode,) if args.prior_mode else ("library", "none"))]
    if args.prior_mode is None:
        runs.extend(simulate(name, "library", analyzer, binding=binding)
                    for name in ("occlusion_20s", "out_of_domain", "geometry_offset_unresolved"))
    write(output / "scenarios.json", runs)
    short = [{k: run[k] for k in ("scenario", "prior_mode", "preflight", "target_diameter_um", "hold", "oil_ul",
                                 "flow_attempts", "stop_restarts", "corrections", "occlusion")}
             | {"actions": dict(Counter(row["reason"] for row in run["actions"]))} for run in runs]
    write(output / "summary.json", dict(scenarios=short, hardware_operations=0, physical_diameter_validated=False,
                                       attribution_scope="Fixed recorded images with a synthetic static diameter shift "
                                                         "of −0.058 µm/(µL/min). Conditional optical diagnostic mode "
                                                         "is separate from the real recorded wall fault test."))
    code = [Path(__file__), ROOT / "tools/offline_sprint_io.py", ROOT / "backend/campaign/live_gateway.py",
            ROOT / "backend/campaign/decoupled_controller.py", ROOT / "backend/campaign/gates.py",
            ROOT / "backend/vision/special_case_gate.py", ROOT / "backend/vision/yolo_recognition.py"]
    originals = {row["source"]: row["source_sha256"] for run in runs for row in run["frame_audit"]}
    seal(output, code=code, inputs={**model_hashes, **hashes([SCALE_FILE, DEFAULT_REGISTRY, DEFAULT_COHORT,
                                                           GENERATION / "frame_manifest.ndjson"]),
                                   **originals})


def generation_width(um_per_px: float) -> float:
    up, lower = generation_walls((540, 720))
    dy = (lower["y1"] + lower["y2"] - up["y1"] - up["y2"]) * 540 / 2
    slope = (up["y2"] - up["y1"]) * 540 / ((up["x2"] - up["x1"]) * 720)
    return dy / math.hypot(1., slope) * um_per_px


if __name__ == "__main__":
    main()
