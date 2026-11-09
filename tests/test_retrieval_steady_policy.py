from __future__ import annotations

import json

import numpy as np
import pytest

from backend.optimization.offline_policy import features
from backend.optimization.retrieval_steady_policy import RetrievalPolicyEnsemble, RetrievalSteadyPolicy
from tools.train_retrieval_steady_rounds import split


def records() -> list[dict]:
    return [
        dict(
            uid=str(i),
            group=f"g{i // 2}",
            date=f"202610{8 + i // 2:02d}",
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


@pytest.mark.parametrize(
    "config",
    [dict(), dict(bandwidth=1.0, learn_metric=True), dict(width=4), dict(width=4, bandwidth=1.0, learn_metric=True)],
)
def test_retrieval_roundtrip_and_bounds(tmp_path, config):
    torch = pytest.importorskip("torch")
    model = RetrievalSteadyPolicy(**config)
    model.fit(records(), epochs=5)
    x = np.array([features(r, 0.05) for r in records()])
    before = model.values(x)
    assert np.isfinite(before).all()
    with torch.inference_mode():
        _, correction = model._scores(model._queries(x))
        metric = torch.exp(np.log(2.0) * torch.tanh(model.metric_logits))
    assert abs(correction.numpy()).max() <= model.config["correction_limit"]
    assert torch.all((metric >= 0.5) & (metric <= 2.0))
    path = tmp_path / "retrieval.pt"
    model.save(path)
    loaded = RetrievalSteadyPolicy.load(path)
    np.testing.assert_array_equal(before, loaded.values(x))
    assert loaded.training_epoch == model.training_epoch


def test_training_retrieval_excludes_every_record_from_same_acquisition_group():
    torch = pytest.importorskip("torch")
    rows = records()
    first = RetrievalSteadyPolicy()
    first.fit(rows)
    changed = [dict(r, after=r["after"] * 2) if r["group"] == "g0" else dict(r) for r in rows]
    second = RetrievalSteadyPolicy()
    second.fit(changed)
    x = np.array([features(rows[0], 0.0)])
    mask = torch.tensor([[True, True, False, False]])
    with torch.inference_mode():
        a, _ = first._scores(first._queries(x), mask)
        b, _ = second._scores(second._queries(x), mask)
    np.testing.assert_array_equal(a.numpy(), b.numpy())
    assert not np.allclose(first.values(x), second.values(x))


def test_checkpoint_is_exact_training_prefix():
    pytest.importorskip("torch")
    full = RetrievalSteadyPolicy(width=4, seed=7)
    full.fit(records(), epochs=10, checkpoint_epochs=(5,))
    x = np.array([features(r, 0.05) for r in records()])
    at_ten = full.values(x)
    full.select_checkpoint(5)
    prefix = RetrievalSteadyPolicy(width=4, seed=7)
    prefix.fit(records(), epochs=5)
    np.testing.assert_array_equal(prefix.values(x), full.values(x))
    full.select_checkpoint(10)
    np.testing.assert_array_equal(at_ten, full.values(x))


def test_ensemble_reproduces_mean_and_preserves_steady_domain_support_gates(tmp_path):
    pytest.importorskip("torch")
    members = []
    for seed in (101, 202):
        m = RetrievalSteadyPolicy(width=4, seed=seed)
        m.fit(records(), epochs=5)
        members.append(m)
    ensemble = RetrievalPolicyEnsemble(members)
    x = np.array([features(r, 0.05) for r in records()])
    np.testing.assert_array_equal(ensemble.values(x), np.mean([m.values(x) for m in members], axis=0))
    path = tmp_path / "ensemble"
    ensemble.save(path)
    loaded = RetrievalPolicyEnsemble.load(path)
    np.testing.assert_array_equal(ensemble.values(x), loaded.values(x))
    row = dict(records()[0])
    row.pop("after")
    row.pop("post_cv")
    result = loaded.recommend(row, 0.05)
    assert result["supported"] and not result["execute"] and not result["control_authorized"]
    assert result["ensemble_disagreement"] >= 0 and not result["disagreement_is_confidence_bound"]
    for change in [dict(steady_window_accepted=False), dict(measurement_domain="new-chip"), dict(q0=[150.0, 20.0])]:
        assert not loaded.recommend(dict(row, **change), 0.05)["supported"]
    with pytest.raises(ValueError, match="overwrite"):
        ensemble.save(path)
    members[1].training_epoch = 6
    with pytest.raises(ValueError, match="distinct seeds"):
        RetrievalPolicyEnsemble(members)


def test_ensemble_rejects_authorization_and_path_escape(tmp_path):
    data = dict(
        schema="retrieval-steady-ensemble-v1", aggregation="mean_Q", files=["../outside.pt"], control_authorized=False
    )
    path = tmp_path / "ensemble.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="contract"):
        RetrievalPolicyEnsemble.load(tmp_path)
    data.update(files=[], control_authorized=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="contract"):
        RetrievalPolicyEnsemble.load(tmp_path)


def test_neural_training_requires_independent_groups():
    pytest.importorskip("torch")
    with pytest.raises(ValueError, match="two acquisition groups"):
        RetrievalSteadyPolicy(width=4).fit(records()[:2], epochs=1)
    with pytest.raises(ValueError, match="Terminal accepted"):
        RetrievalSteadyPolicy().fit([dict(records()[0], steady_window_accepted=False)])


def test_forward_partition_has_no_future_training_or_diagnostic_records():
    rows = [dict(records()[i % 4], uid=str(i), group=f"g{i // 2}", date=f"202610{1 + i // 2:02d}") for i in range(16)]
    dataset = dict(rows=rows, training_ids=[r["uid"] for r in rows[:14]], evaluation_ids=[r["uid"] for r in rows[14:]])
    training, diagnostic, folds = split(dataset)
    assert len(training) == 14 and len(diagnostic) == 2 and len(folds) == 4
    for date, train, validation in folds:
        assert max(r["date"] for r in train) < date
        assert {r["date"] for r in validation} == {date}
        assert not {r["uid"] for r in train + validation} & set(dataset["evaluation_ids"])
    dataset["evaluation_ids"].append(dataset["training_ids"][0])
    with pytest.raises(ValueError, match="disjoint"):
        split(dataset)
