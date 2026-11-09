from __future__ import annotations

import numpy as np
import pytest

from backend.optimization.offline_policy import ConservativeSteadyPolicy, EpisodicSteadyPolicy, features, reward
from tools.train_offline_steady_rl import tail_stats


def records():
    return [
        dict(
            uid=str(i),
            group="g" + str(i // 2),
            date="20261008",
            q0=[50.0, 20.0],
            q1=[q, 20.0],
            before=70.0,
            after=70.0 + (q - 50) * 0.2,
            pre_cv=0.01,
            pre_trend=0.001,
            post_cv=0.01,
            measurement_domain="test",
            terminal=True,
            steady_window_accepted=True,
        )
        for i, q in enumerate([50.0, 55.0, 60.0, 50.0])
    ]


def test_steady_tail_accepts_bounded_variation_but_rejects_drift_and_gaps():
    assert tail_stats([70.0, 71.0, 70.0, 71.0, 70.0, 71.0])["accepted"]
    assert not tail_stats([60.0, 64.0, 68.0, 72.0, 76.0, 80.0])["accepted"]
    assert tail_stats([70.0, 70.0, 70.0, np.nan, 70.0, 70.0]) is None


def test_rewards_use_steady_outcomes_and_do_not_reward_useless_movement():
    row = records()[0]
    assert features(row, 0.0).shape == (7,)
    assert reward(row, 0.0) > reward(row, 0.10)
    assert reward(row, 0.0) > reward(dict(row, q1=[55.0, 20.0]), 0.0)


def test_train_roundtrip_and_restrict_suggestions_to_support(tmp_path):
    pytest.importorskip("torch")
    model = ConservativeSteadyPolicy(1)
    model.fit(records(), epochs=30)
    assert all(np.isfinite(x["total"]) for x in model.loss)
    path = tmp_path / "q.pt"
    model.save(path)
    loaded = ConservativeSteadyPolicy.load(path)
    x = np.array([features(r, 0.0) for r in records()])
    np.testing.assert_array_equal(model.values(x), loaded.values(x))
    result = loaded.recommend(records()[0], 0.0)
    assert result["supported"] and not result["execute"] and not result["control_authorized"]
    assert result["q1"] >= 2 * result["q2"]
    for row in [dict(records()[0], q0=[150.0, 20.0]), dict(records()[0], measurement_domain="new-chip")]:
        blocked = loaded.recommend(row, 0.0)
        assert not blocked["supported"] and not blocked["execute"]


def test_episodic_q_memory_uses_distinct_record_neighbours_and_requires_steady_state(tmp_path):
    model = EpisodicSteadyPolicy()
    model.fit(records())
    x = np.array([features(r, 0.05) for r in records()])
    values = model.values(x)
    assert values.shape == (4,) and np.isfinite(values).all()
    path = tmp_path / "memory.json"
    model.save(path)
    np.testing.assert_array_equal(values, EpisodicSteadyPolicy.load(path).values(x))
    blocked = model.recommend(dict(records()[0], steady_window_accepted=False), 0.0)
    assert not blocked["supported"] and not blocked["execute"]


def test_domains_and_tampered_contract_rejected(tmp_path):
    torch = pytest.importorskip("torch")
    m = ConservativeSteadyPolicy()
    with pytest.raises(ValueError, match="domains"):
        m.fit([records()[0], dict(records()[1], measurement_domain="other")], epochs=1)
    m.fit(records(), epochs=1)
    path = tmp_path / "q.pt"
    m.save(path)
    d = torch.load(path, weights_only=True)
    d["control_authorized"] = True
    torch.save(d, path)
    with pytest.raises(ValueError, match="contract"):
        ConservativeSteadyPolicy.load(path)
