from __future__ import annotations

from dataclasses import replace

import pytest

from backend.campaign.chapter3_runtime import encoded_flow
from backend.campaign.decoupled_controller import TargetAuthority
from backend.campaign.models import FlowPair, PumpTransactionRecord, WindowObservation
from backend.campaign.tier1_control import ARMS, HistoricalPrior, JointAnchorObserver, PriorGuidedRestartMPCController
from backend.campaign.tier1_runtime import ReferenceSchedule
from backend.campaign.tier1_supervision import FaultTolerantSupervisoryGate, Tier1Metrology
from backend.campaign.tier1_theory import ISSInputs, iss_envelope
from backend.vision.plug_geometry import motion_blur_length_um, plug_length_px_from_equivalent_diameter
from tools.benchmark_control_tier1_sim import COHORT, SETTINGS, read, run_benchmark, scalar_stress
from tools.control_tier1_sim_plant import IndependentPlant, PlantShape

METROLOGY = Tier1Metrology(volume_correction_factor=.60, slip_ratio_kappa=1.10)
GRID = tuple(encoded_flow(FlowPair(q, 20.)) for q in (30, 40, 50, 60))


def observation(index: int, *, flow: FlowPair = GRID[1], regime: str = "complete_droplet",
                epoch: int = 0, wall: str = "centered", valid: int = 20, static: bool = False,
                optical: bool = False, fraction: float = 0.0, size: float = 61.0) -> WindowObservation:
    return WindowObservation(epoch, index, index * 10.0, (index + 1) * 10.0, valid, 20, size, size,
                             regime_label=regime, flow_readback=flow, filament_frame_fraction=fraction,
                             metrology=METROLOGY.evidence(wall_status=wall, static_artifact=static, optical_fault=optical))


def controller(arm: str = "proposed", *, second_anchor=None, settings=SETTINGS) -> PriorGuidedRestartMPCController:
    from backend.pid_control.restart_response import RestartResidualModel

    a = TargetAuthority((53., 64.), tuple((f, (53., 64.)) for f in GRID))
    c = PriorGuidedRestartMPCController(grid_flows=GRID, authority=a,
                                         prior=HistoricalPrior(-.55, .1, (.7,) * 4, (65., 61., 57., 53.)),
                                         restart_model=RestartResidualModel(2.7, 13., rebound_amplitude_um=-1.6),
                                         arm=arm, metrology=METROLOGY, settings=settings)
    c.reset(dict(protocol=dict(target_diameter_um=57.0), baseline_um=61.0, baseline_flow=GRID[1].to_dict(),
                 second_anchor=second_anchor))
    return c


def test_provisional_blur_adapter_uses_all_conversion_terms() -> None:
    q = GRID[2]
    corrected = plug_length_px_from_equivalent_diameter(56.0, 50.0, 50.0, .60)
    apparent = corrected + motion_blur_length_um(q.total, 50., 50., 80e-6, 1.1)
    assert METROLOGY.diameter_um(apparent, q) == pytest.approx(56.0)
    metadata = METROLOGY.evidence(wall_status="centered")
    assert (metadata["volume_correction_factor"], metadata["exposure_s"], metadata["slip_ratio_kappa"]) == (.60, 80e-6, 1.10)
    assert metadata["physical_diameter_validated"] is False
    with pytest.raises(ValueError):
        METROLOGY.diameter_um(10., q)


@pytest.mark.parametrize("plant_kappa", [None, 1.10])
def test_independent_sensor_matches_metrology_unless_mismatch_is_requested(monkeypatch, plant_kappa) -> None:
    metrology = Tier1Metrology(volume_correction_factor=.848, slip_ratio_kappa=.932)
    flow = GRID[1]
    shape = PlantShape("sensor-test", tuple(q.q1_ul_min for q in GRID), (65., 61., 57., 53.), "test")
    monkeypatch.setattr(IndependentPlant, "drift_at", staticmethod(lambda _: 0.0))
    plant = IndependentPlant(shape, flow, metrology, seed=1108, noise_scale=0., plant_kappa=plant_kappa)
    observation = plant.observe_window()
    applied = metrology.slip_ratio_kappa if plant_kappa is None else plant_kappa
    physical_length = plug_length_px_from_equivalent_diameter(61., 50., 50., .848)
    apparent = physical_length + motion_blur_length_um(flow.total, 50., 50., 80e-6, applied)
    assert plant.last_truth_um == pytest.approx(61., abs=1e-9)
    assert observation.median_um == pytest.approx(metrology.diameter_um(apparent, flow), abs=1e-9)
    if plant_kappa is None:
        assert observation.median_um == pytest.approx(61., abs=1e-9)
    else:
        assert observation.median_um > 61.


@pytest.mark.parametrize("changes, reason", [
    ({"regime": "occluded"}, "occlusion_hold"), ({"optical": True}, "occlusion_hold"),
    ({"wall": "auto_centered"}, "wall_evidence_blocked"),
    ({"wall": "geometry_offset_unresolved"}, "wall_evidence_blocked"),
    ({"static": True}, "static_artifact_blocked"), ({"valid": 17}, "measurement_hold"),
    ({"fraction": .01}, "filament_confirmation_hold"),
])
def test_bad_window_never_updates_numeric_observer(changes: dict, reason: str) -> None:
    c = controller()
    action = c.propose(observation(1, **changes), (), ())
    assert action.reason == reason and action.target_flow is None
    assert c.observer.updates == 0 and not c.last_audit["feedback_allowed"]


def test_exploration_bad_flow_is_excluded_from_subsequent_candidates() -> None:
    c = controller()
    c.set_exploring(True)
    assert c.propose(observation(1, flow=GRID[2], fraction=1.), (), ()).kind == "hold"
    action = c.propose(observation(2, flow=GRID[2], fraction=1.), (), ())
    assert action.reason == "exploration_filament_boundary" and action.target_flow != GRID[2]
    assert GRID[2] not in c._reachable(GRID[1]) and c.observer.updates == 0


def test_filament_recovery_does_not_count_and_safe_anchor_is_only_tried_once() -> None:
    gate = FaultTolerantSupervisoryGate(filament_windows=2)
    def run(index, flow=GRID[2], epoch=1, restarting=False):
        return gate.evaluate(observation(index, flow=flow, epoch=epoch, fraction=1.), restarting=restarting,
                             exploring=False, safe_anchor=GRID[1])
    assert run(1, restarting=True).state == "restart_transient_hold"
    assert run(2).state == "filament_confirmation_hold"
    decision = run(3)
    assert decision.fallback == GRID[1] and not decision.allow_measurement
    assert run(4, flow=GRID[1], epoch=2, restarting=True).state == "restart_transient_hold"
    assert run(5, flow=GRID[1], epoch=2).state == "filament_confirmation_hold"
    assert run(6, flow=GRID[1], epoch=2).state == "safe_stop_required"


def test_predictive_cost_compares_hold_and_real_restart_and_refuses_ood() -> None:
    c = controller(second_anchor=(GRID[2], 57.0))
    assert c.gain < -10.0
    c.propose(observation(1), (), ())
    c.propose(observation(2), (), ())
    costs = c.last_audit["plan"]
    assert costs[0]["flow"] == GRID[1].as_tuple() and costs[0]["transaction_cost"] == 0
    assert all(cost["transaction_cost"] > 0 for cost in costs[1:])
    count = c.observer.updates
    assert c.set_target(140.) == "out_of_domain_rejected"
    assert c.propose(observation(3), (), ()).reason == "out_of_domain_rejected"
    assert c.observer.updates == count
    assert c.set_target(59.0) == "accepted"
    c.propose(observation(4), (), ())
    assert c.observer.updates == count + 1


def test_joint_observer_uses_off_anchor_innovation_for_slope_and_inflates_transient_noise() -> None:
    transient = JointAnchorObserver(SETTINGS, -6.0, 14.0, 61.0)
    settled = JointAnchorObserver(SETTINGS, -6.0, 14.0, 61.0)
    unsettled = transient.update(-4.0, .25, .3, steady_x=.25, time_s=30., anchored_value_um=57.0)
    learned = settled.update(-4.0, .25, .99, steady_x=.25, time_s=70., anchored_value_um=57.0)
    assert learned["measurement_variance_um2"] < unsettled["measurement_variance_um2"]
    assert learned["observer_gain"] > unsettled["observer_gain"]
    assert settled.slope < -12 and abs(settled.bias) < .10
    assert set(transient.steady_points) == {0.0}
    assert set(settled.steady_points) == {0.0, .25}
    p = settled.covariance
    assert p[0, 0] * p[1, 1] > p[0, 1]**2


def test_transaction_weight_can_select_hold_without_terminal_exclusion() -> None:
    cheap = controller(settings=replace(SETTINGS, transaction_weight=.01))
    expensive = controller(settings=replace(SETTINGS, transaction_weight=1e4))
    assert cheap._plan(GRID[1], 10., 61.0, [], 56.5)[0] != GRID[1]
    assert expensive._plan(GRID[1], 10., 61.0, [], 56.5)[0] == GRID[1]
    assert cheap.last_audit["plan"][0]["flow"] == expensive.last_audit["plan"][0]["flow"] == GRID[1].as_tuple()


def test_benchmark_uses_readback_deblur_and_common_fine_encoding() -> None:
    from tools.benchmark_control_tier1_sim import GRID as fine_grid, METROLOGY as benchmark, optical_diameter

    assert len(set(fine_grid)) == 21
    assert all(f == encoded_flow(f) and f.q2_ul_min == 20.0 and f.q1_ul_min - f.q2_ul_min >= .2 for f in fine_grid)
    assert optical_diameter(2.1, fine_grid[-1]) < optical_diameter(2.1, fine_grid[0])
    assert optical_diameter(2.1, fine_grid[0]) == pytest.approx(benchmark.diameter_um(105., fine_grid[0]))
    assert benchmark.physical_diameter_validated is False


def test_restart_wait_then_committed_two_stage_window_mean() -> None:
    c = controller()
    tx = PumpTransactionRecord("tx", "nominal_step", GRID[2], GRID[2], GRID[2], True, 10., 11., 12., 13., 14.)
    assert c.propose(observation(2, flow=GRID[2], epoch=1), (), (tx,)).reason == "restart_transient_hold"
    c.propose(observation(5, flow=GRID[2], epoch=1), (), (tx,))
    assert c.last_audit["restart_residual_um"] == pytest.approx(c.restart_model.window_mean(50., 60., [14.]))
    assert c.observer.updates == 1
    assert c.last_audit["observer_log_flow_delta"] < c.last_audit["log_flow_delta"]
    with pytest.raises(ValueError):
        FlowPair(20.19, 20.0)
    for q in GRID:
        assert encoded_flow(q) == q and q.q1_ul_min - q.q2_ul_min >= .2


def test_references_and_scalar_iss_envelope() -> None:
    schedule = ReferenceSchedule(((0, 62.), (90, 54.), (180, 58.)))
    assert [schedule.index_at(t) for t in (0, 89, 90, 179, 180)] == [0, 0, 1, 1, 2]
    with pytest.raises(ValueError):
        ReferenceSchedule(((4, 54.),))
    result = scalar_stress()
    assert result["count"] == 60 and result["all_assumptions_verified"] and result["all_within_bound"]
    inputs = ISSInputs(.4, .4, .5, .3, .01, 40., 1.)
    assert iss_envelope(SETTINGS, inputs, 7., 50)["rho_upper"] < 1
    assert iss_envelope(SETTINGS, replace(inputs, max_accepted_gap_s=80), 7., 50)["bias_invariant_um"] > 3.


def test_independent_simulation_smoke_and_regression_fault_cases() -> None:
    if not COHORT.is_file():
        pytest.skip("sealed offline archive is not installed")
    summary, detail, _ = run_benchmark(read(COHORT), smoke=True)
    assert tuple(summary["A"]) == ARMS
    assert summary["physical_diameter_validated"] is False and summary["hardware_operations"] == 0
    assert summary["C"]["wall"]["windows"] == summary["C"]["wall"]["blocked"] == 205
    assert summary["C"]["occlusion_gated"]["fault_commands"] == 0
    assert summary["C"]["occlusion_gated"]["recovered"]
    assert summary["C"]["occlusion_unchecked"]["fault_commands"] > 0
    assert summary["C"]["domain"]["fault_commands"] == 0
    assert summary["C"]["persistent"]["fallback"] == 1
    assert summary["C"]["persistent"]["status"] == "safe_stop_required"
    assert summary["C"]["transient"]["fault_commands"] == 0
    assert summary["theory"]["hold_pass"] == summary["theory"]["hold_total"]
    assert summary["theory"]["transaction_cases_pass"] == summary["theory"]["cases"]
    assert summary["theory"]["recursions_verified"] == summary["theory"]["accepted_updates"]
    assert summary["theory"]["gain_cases_pass"] == summary["theory"]["cases"]
    for cases in detail["A"].values():
        assert all(case["chip"] not in case["donor_ids"] for case in cases)


def test_frozen_three_step_simulation_holds_without_same_target_reversals() -> None:
    from tools.benchmark_control_tier1_sim import PRESSURE, SEEDS, historical_prior, run_case

    if not COHORT.is_file():
        pytest.skip("sealed offline archive is not installed")
    shape = PRESSURE[0]
    frozen_v2 = Tier1Metrology(volume_correction_factor=.80, slip_ratio_kappa=1.10)
    prior = historical_prior(read(COHORT), shape.chip, frozen_v2)
    reference = ReferenceSchedule(((0, 62.0), (190, 54.0), (380, 58.0)))
    case = run_case(shape, prior, SEEDS[0], "proposed", reference, windows=56, metrology=frozen_v2)
    assert [step["held"] for step in case["metrics"]["stages"]] == [True, True, True]
    assert [step["restarts"] for step in case["metrics"]["stages"]] == [0, 1, 1]
    assert case["oil_remaining_ul"] >= 150.0
    assert case["iss"]["tracking_within"] == case["iss"]["accepted_updates"] > 0
