from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from backend.pid_control.commissioning_mpc import HistoricalCommissioningMPCController
from backend.pid_control.config import PIDConfig
from backend.pid_control.historical_adapter import HistoricalResponseAdapter, MeasurementAnchor
from backend.pid_control.models import PIDInput
from backend.pid_control.mpc import DiameterMPCController
from backend.vision.plug_geometry import plug_length_px_from_equivalent_diameter


def controller(points=None):
    adapter = HistoricalResponseAdapter(
        dict(
            output_unit="candidate_axial_strip_px",
            quadratic=True,
            coefficients=[-0.4, 0.2, 0.01, 0.02, 0.03],
            tau_s=30.0,
            delay_s=0.0,
        ),
        points or [[50, 20], [70, 20], [50, 25], [70, 25]],
        "test-current-view",
    )
    anchor = MeasurementAnchor(
        60.0,
        22.0,
        plug_length_px_from_equivalent_diameter(75.0, 50.0, 50.0) / 1.5,
        1.5,
        50.0,
        50.0,
        "test-current-view",
        "synthetic-test-online-baseline",
    )
    return HistoricalCommissioningMPCController(
        PIDConfig(max_flow_change_per_cycle=5.0),
        adapter,
        anchor,
        10.0,
        experiment_id="unit-test",
        model_source="synthetic-test-only",
        experimental_authorized=True,
    )


def measurement(**changes):
    return replace(PIDInput(78.0, 75.0, 60.0, 22.0, 10.0, 1, True, True, droplet_count=10), **changes)


def test_speculative_state_is_discardable_and_plan_is_bounded():
    original = controller()
    candidate, command = original.propose_input(measurement())
    assert not command.freeze_feedback, command.reason
    assert command.control_owner == "MPC_COMMISSIONING"
    assert original.last_plan == () and original._last_frame_id is None
    assert candidate._last_frame_id == 1 and candidate.last_plan
    plan = np.asarray(candidate.last_plan)
    moves = np.diff(np.vstack([[60.0, 22.0], plan]), axis=0)
    assert np.max(abs(moves)) <= 1.0 + 1e-7
    assert np.all(plan[:, 0] >= 2 * plan[:, 1] - 1e-7)
    assert np.all(plan[:, 0] <= 100.0) and np.all(plan[:, 1] <= 25.0)
    assert all(candidate.adapter.supports(q) for q in plan)
    assert candidate.evidence["formal_mpc_qualified"] is False
    assert candidate.evidence["historical_delay_s"] == 0.0
    assert candidate.evidence["delay_is_measured_device_response"] is False


def test_historical_analytic_gradient_matches_exact_model():
    c = controller()
    q = np.array([60.0, 22.0])
    g = c._gradient(q)
    for axis in (0, 1):
        delta = np.zeros(2)
        delta[axis] = 1e-4
        finite = (c.steady_diameter(q + delta) - c.steady_diameter(q - delta)) / 2e-4
        assert g[axis] == pytest.approx(finite, rel=1e-6)


def test_triangular_support_does_not_turn_into_box_authority():
    c = controller([[50, 20], [70, 20], [70, 25]])
    proposal, command = c.propose_input(measurement(target_diameter_um=90.0))
    assert not command.freeze_feedback, command.reason
    assert all(proposal.adapter.supports(q) for q in proposal.last_plan)
    assert not c.adapter.supports([50.0, 25.0])
    assert c.update_input(measurement(current_q1=50.0, current_q2=25.0)).freeze_feedback


def test_single_input_hull_never_allocates_second_input():
    c = controller([[50, 22], [70, 22]])
    proposal, command = c.propose_input(measurement())
    assert not command.freeze_feedback, command.reason
    assert command.q2 == pytest.approx(22.0, abs=1e-8)
    assert all(q2 == pytest.approx(22.0, abs=1e-8) for q1, q2 in proposal.last_plan)


@pytest.mark.parametrize(
    "changes",
    [
        dict(vision_valid=False),
        dict(pump_communication_ok=False),
        dict(system_running=False),
        dict(current_diameter_um=None),
        dict(target_diameter_um=float("nan")),
        dict(current_q1=0.0),
        dict(current_q1=101.0),
        dict(current_q2=26.0),
        dict(frame_id=0),
        dict(dt=float("nan")),
        dict(measurement_noise_est=-1.0),
    ],
)
def test_invalid_live_evidence_holds_without_state_commit(changes):
    c = controller()
    candidate, command = c.propose_input(measurement(**changes))
    assert command.freeze_feedback
    assert candidate.last_plan == () and c.last_plan == ()
    if changes.get("current_q1") == 0.0:
        assert command.suggested_stop


def test_duplicate_source_frame_cannot_advance_state():
    c = controller()
    command = c.update_input(measurement())
    assert not command.freeze_feedback
    plan = c.last_plan
    assert c.update_input(measurement()).freeze_feedback
    assert c.last_plan == plan


def test_solver_failure_is_a_hold_not_authority(monkeypatch):
    import backend.pid_control.commissioning_mpc as module

    monkeypatch.setattr(
        module,
        "minimize",
        lambda *args, **kwargs: SimpleNamespace(success=False, x=np.zeros(20), message="test failure"),
    )
    c = controller()
    command = c.update_input(measurement())
    assert command.freeze_feedback and "solver failed" in command.reason
    assert c.last_plan == ()


def test_formal_mpc_constructor_remains_unchanged():
    from test_mpc_controller import record

    with pytest.raises(ValueError, match="independent MPC validation"):
        DiameterMPCController(PIDConfig(), record(validated_for_mpc=False), 10.0)


def test_explicit_experimental_authorization_is_required():
    c = controller()
    with pytest.raises(ValueError, match="authorization"):
        HistoricalCommissioningMPCController(
            c.config,
            c.adapter,
            c.anchor,
            10.0,
            experiment_id="test",
            model_source="test",
            experimental_authorized=False,
        )
