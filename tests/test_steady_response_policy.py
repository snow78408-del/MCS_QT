from __future__ import annotations

import numpy as np
import pytest

from backend.optimization.offline_policy import features
from backend.optimization.steady_response_policy import RegularizedSteadyPolicy


def records() -> list[dict]:
    return [
        dict(
            uid=str(i),
            group=f"group{i // 2}",
            date="20261008",
            q0=[60.0, 20.0],
            q1=[flow, 20.0],
            before=70.0,
            after=70.0 * np.exp((flow - 60.0) / 500.0),
            pre_cv=0.01,
            pre_trend=0.001,
            post_cv=0.015,
            terminal=True,
            steady_window_accepted=True,
            measurement_domain="synthetic-test",
        )
        for i, flow in enumerate([55.0, 60.0, 65.0, 70.0])
    ]


@pytest.mark.parametrize("mode,width", [("response", 0), ("response", 4), ("direct", 4)])
def test_small_policy_roundtrip_and_execution_gates(tmp_path, mode, width):
    pytest.importorskip("torch")
    model = RegularizedSteadyPolicy(mode=mode, width=width)
    model.fit(records(), epochs=20)
    x = np.array([features(r, 0.05) for r in records()])
    assert np.isfinite(model.values(x)).all()
    path = tmp_path / "model.pt"
    model.save(path)
    restored = RegularizedSteadyPolicy.load(path)
    np.testing.assert_array_equal(model.values(x), restored.values(x))
    suggestion = restored.recommend(records()[0], 0.05)
    assert suggestion["supported"] and not suggestion["execute"] and not suggestion["control_authorized"]
    for row in [
        dict(records()[0], steady_window_accepted=False),
        dict(records()[0], measurement_domain="new-chip"),
        dict(records()[0], q0=[150.0, 20.0]),
    ]:
        assert not restored.recommend(row, 0.05)["supported"]


def test_response_learning_does_not_fit_separate_outcomes_for_different_goals():
    pytest.importorskip("torch")
    model = RegularizedSteadyPolicy()
    model.fit(records(), epochs=20)
    row = records()[0]
    x = np.array([features(row, g) for g in [-0.1, 0.0, 0.1]])
    prediction = model.predictions(x)
    np.testing.assert_array_equal(prediction[0], prediction[1])
    np.testing.assert_array_equal(prediction[1], prediction[2])
    # The incoming observation has no known future endpoint. Suggestions must not
    # read any evaluation-only after/CV values supplied alongside its pre-state.
    query = dict(row)
    del query["after"]
    del query["post_cv"]
    assert model.recommend(query, 0.05) == model.recommend(row, 0.05)


def test_reject_unsettled_nonterminal_or_mixed_domain_training():
    pytest.importorskip("torch")
    for change in [dict(steady_window_accepted=False), dict(terminal=False), dict(measurement_domain="other")]:
        with pytest.raises(ValueError):
            RegularizedSteadyPolicy().fit([records()[0], dict(records()[1], **change)], epochs=1)


def test_reject_corrupt_normalisation_or_authorized_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    model = RegularizedSteadyPolicy()
    model.fit(records(), epochs=1)
    path = tmp_path / "model.pt"
    model.save(path)
    data = torch.load(path, weights_only=True)
    data["scale"][0] = 0.0
    torch.save(data, path)
    with pytest.raises(ValueError, match="normalisation"):
        RegularizedSteadyPolicy.load(path)
    model.save(path)
    data = torch.load(path, weights_only=True)
    data["control_authorized"] = True
    torch.save(data, path)
    with pytest.raises(ValueError, match="contract"):
        RegularizedSteadyPolicy.load(path)
