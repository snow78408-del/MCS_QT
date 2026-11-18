from __future__ import annotations

from types import SimpleNamespace

import pytest

from test_settled_response import window
from tools.benchmark_adaptive_predictive import controller_for
from tools.run_live_historical_mpc_trial import HistoricalTrialSession


@pytest.mark.parametrize("measured,expected,relative,transaction_failure", [
    (72.5, True, None, False), (69.0, False, None, False), (68.0, True, 0.05, False),
    (72.5, False, None, True)])
def test_experimental_tracking_publishes_source_based_goal_outcome_without_devices(
    tmp_path, measured, expected, relative, transaction_failure
):
    clock = [60.0]
    current = [60.0, 22.0]
    origin = [60.0]
    saved = {}
    worker = object.__new__(HistoricalTrialSession)
    worker.args = SimpleNamespace(
        target_um=70.0 if relative else 72.5,
        controller="predictive-feedback",
        max_search_moves=None,
        single_response=False,
        target_relative_tolerance=relative,
    )
    worker.output_dir = tmp_path
    worker._clock = lambda: clock[0]
    worker._wait_live = lambda seconds: clock.__setitem__(0, clock[0] + seconds)
    worker._verify_running = lambda: None
    worker._write_json = lambda name, payload: saved.update({name: payload})
    worker._switch_phase = lambda *args, **kwargs: None
    worker.active_segment = None
    worker.transactions = 0
    worker._reader_stop = SimpleNamespace(is_set=lambda: False)
    worker.controller = controller_for(
        "parameter_adaptive_mpc", dict(diameter_deadband=1.0, transaction_penalty_um2=0.05, relative_tolerance=relative)
    )
    worker.controller.initialize_baseline(window(tuple(current), 75.0, 0.0, 1), tuple(current))
    worker.adapter = worker.controller.adapter

    def periods():
        count = int((clock[0] - origin[0]) // 10)
        return [
            dict(
                index=i,
                epoch=1,
                q1=current[0],
                q2=current[1],
                complete=True,
                mean_um=measured,
                cv_percent=2.0,
                invalid_fraction=0.0,
                valid_frames=100,
                mean_length_px=100.0,
                max_source_gap_s=0.1,
                window_start=origin[0] + 10 * i,
                window_end=origin[0] + 10 * (i + 1),
                source_start=origin[0] + 10 * i + 0.01,
                source_end=origin[0] + 10 * (i + 1) - 0.01,
            )
            for i in range(count)
        ]

    def set_workpoint(q1, q2, at):
        current[:] = [q1, q2]
        origin[0] = at

    worker.sink = SimpleNamespace(
        observer=SimpleNamespace(
            periods=periods, set_workpoint=set_workpoint, snapshot=lambda: dict(processed_frame_id=int(clock[0] * 100))
        )
    )

    def commit(candidate, proposed, before, evidence):
        if transaction_failure:
            raise RuntimeError('simulated transaction rejection')
        worker.transactions += 1
        candidate.commit_applied(f"transaction-{worker.transactions}", clock[0], proposed)
        worker.controller = candidate
        evidence["transaction_committed"] = True
        return tuple(proposed), clock[0]

    worker._apply_mpc_transaction = commit
    worker._observe_final = lambda *args: dict(metrics=dict(mean_um=measured))
    if transaction_failure:
        with pytest.raises(RuntimeError, match='simulated transaction rejection'):
            worker._run_predictive_tracking(600.0, tuple(current))
        assert saved['mpc_solves.json']['solves'][-1]['controller_state_committed'] is False
        assert saved['control_path_audit.json']['counts']['adopted_parameter_updates'] == 0
        assert saved['control_path_audit.json']['counts']['verified_transactions'] == 0
        return
    worker._run_predictive_tracking(600.0, tuple(current))
    assert saved['controller_runtime.json']['resolved']['parameter_learning_enabled'] is True
    assert saved['control_path_audit.json']['counts']['state_commit_unknown'] == 0
    outcome = saved["target_control_outcome.json"]
    assert outcome["measured_target_success"] == expected
    assert outcome["final_verification_in_target_band"] == expected
    assert saved["trial_result.json"]["physical_target_success"] is False
    assert saved["trial_result.json"]["formal_mpc_qualified"] is False
    assert worker.run_finished
    if expected:
        assert outcome["active_arrival_proven"]
    else:
        assert outcome["phase"] == "timed_out"
