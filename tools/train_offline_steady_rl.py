"""Train offline Q policy from admitted existing responses; never starts devices."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.optimization.offline_policy import ConservativeSteadyPolicy, EpisodicSteadyPolicy, GOALS, features, reward
from tools.evaluate_response_transfer import build_pairs
from tools.full_vision_replay import read, write, sha


def tail_stats(values: list[float] | np.ndarray) -> dict[str, float | bool] | None:
    x = np.asarray(values, float)[-6:]
    if len(x) != 6 or not np.isfinite(x).all() or np.any(x <= 0):
        return None
    z = np.arange(6) - 2.5
    y = np.log(x)
    slope = float(z @ (y - y.mean()) / (z @ z))
    noise = float(np.sqrt(np.sum((y - y.mean() - slope * z) ** 2) / 4))
    cv = float(np.std(x) / np.mean(x))
    trend = abs(slope) * 5
    return dict(center=float(np.median(x)), cv=cv, trend=trend, accepted=cv <= 0.05 and trend <= max(0.03, 2 * noise))


def run(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise ValueError("Refusing overwrite")
    root = args.root
    audit_path = root / "mpc_historical_validation_20261107_v2/results.json"
    audit = read(audit_path)
    dataset = next(Path(p) for p in audit["source_sha256"] if p.endswith("dataset.json"))
    if sha(dataset) != audit["source_sha256"][str(dataset)]:
        raise ValueError("Dataset changed")
    admitted = {s["uid"] for s in audit["source_checks"]}
    stages = [s for s in read(dataset)["stages"] if s["uid"] in admitted]
    pairs, excluded = build_pairs(stages, "main")
    forbidden = {r["uid"] for r in audit["pair_exclusions"]}
    rows = []
    for p in pairs:
        pre, post = tail_stats(p["pre"]), tail_stats(p["post"])
        reason = (
            "excluded_by_audit"
            if p["uid"] in forbidden
            else "missing_tail"
            if pre is None or post is None
            else "tail_not_settled"
            if not pre["accepted"] or not post["accepted"]
            else ""
        )
        if not reason:
            for q in (p["q0"], p["q1"]):
                if not (20 <= q[0] <= 200 and 5 <= q[1] <= 25 and q[0] >= 2 * q[1] and q.sum() <= 225):
                    reason = "outside_current_flow_constraints"
        if reason:
            excluded.append(dict(uid=p["uid"], reason=reason))
            continue
        rows.append(
            dict(
                uid=p["uid"],
                group=p["group"],
                date=p["date"],
                q0=p["q0"].tolist(),
                q1=p["q1"].tolist(),
                before=pre["center"],
                after=post["center"],
                pre_cv=pre["cv"],
                pre_trend=pre["trend"],
                post_cv=post["cv"],
                measurement_domain="historical_registered_candidate_axial_px",
                terminal=True,
                steady_window_accepted=True,
            )
        )
    last = max(r["date"] for r in rows)
    training = [r for r in rows if r["date"] < last]
    test = [r for r in rows if r["date"] == last]
    if not training or not test:
        raise ValueError("Independent chronological split required")
    assert not {r["group"] for r in training} & {r["group"] for r in test}
    args.output.mkdir(parents=True)
    write(
        args.output / "dataset.json",
        dict(
            rows=rows,
            excluded=excluded,
            registered_stages=len(stages),
            dynamic_pairs=len(pairs),
            relative_targets_log_length=GOALS,
            unit="candidate length ratios, NOT physical diameter",
            training_ids=[r["uid"] for r in training],
            evaluation_ids=[r["uid"] for r in test],
            evaluation_date=last,
            source_dataset_sha256=sha(dataset),
            source_audit_sha256=sha(audit_path),
            real_action_records=len(rows),
            goal_copies_are_not_independent_experiments=True,
        ),
    )
    write(
        args.output / "training_protocol.json",
        dict(
            algorithm="terminal goal-conditioned conservative fitted-Q",
            gamma=0.0,
            epochs=800,
            alpha=0.2,
            seeds=[101, 202, 303],
            holdout_date=last,
            scope="One logged action, steady outcome; no synthetic next states and no stitched cross-refill trajectories.",
            missing_data="No empty frame converted to zero diameter.",
            control_authorized=False,
        ),
    )
    tx = np.vstack([features(r, g) for r in training for g in GOALS])
    ty = np.array([reward(r, g) for r in training for g in GOALS])
    ex = np.vstack([features(r, g) for r in test for g in GOALS])
    truth = np.array([reward(r, g) for r in test for g in GOALS])
    # A nearest-log baseline tests whether a neural critic adds predictive value.
    sd = np.maximum(tx.std(0), 0.02)
    dist = (((ex[:, None, :] - tx[None, :, :]) / sd) ** 2).sum(2)
    nearest = np.mean(ty[np.argsort(dist, axis=1)[:, :3]], axis=1)
    evaluation = []
    for seed in (101, 202, 303):
        model = ConservativeSteadyPolicy(seed)
        model.fit(training)
        model.save(args.output / f"holdout_policy_{seed}.pt")
        pred = model.values(ex)
        metrics = dict(
            seed=seed,
            reward_prediction_mae=float(np.mean(abs(pred - truth))),
            reward_prediction_rmse=float(np.sqrt(np.mean((pred - truth) ** 2))),
            training_loss=model.loss,
            suggestions=[dict(uid=r["uid"], goal=g, **model.recommend(r, g)) for r in test for g in GOALS],
        )
        evaluation.append(metrics)
        print(seed, metrics["reward_prediction_mae"], flush=True)
    final = ConservativeSteadyPolicy(101)
    final.fit(rows)
    final.save(args.output / "policy_all_data.pt")
    loaded = ConservativeSteadyPolicy.load(args.output / "policy_all_data.pt")
    np.testing.assert_allclose(final.values(ex), loaded.values(ex), rtol=0, atol=0)
    memory = EpisodicSteadyPolicy()
    memory.fit(training)
    memory.save(args.output / "episodic_holdout.json")
    memory_predictions = memory.values(ex)
    memory_all = EpisodicSteadyPolicy()
    memory_all.fit(rows)
    memory_all.save(args.output / "episodic_policy_all_data.json")
    np.testing.assert_array_equal(
        memory_all.values(ex), EpisodicSteadyPolicy.load(args.output / "episodic_policy_all_data.json").values(ex)
    )
    write(
        args.output / "results.json",
        dict(
            eligible_records=len(rows),
            nonzero_actions=sum(not np.allclose(r["q0"], r["q1"]) for r in rows),
            hold_controls=sum(np.allclose(r["q0"], r["q1"]) for r in rows),
            dates=dict(Counter(r["date"] for r in rows)),
            training_records=len(training),
            heldout_records=len(test),
            evaluation=evaluation,
            baseline_mean_reward_mae=float(np.mean(abs(ty.mean() - truth))),
            nearest_logged_reward_mae=float(np.mean(abs(nearest - truth))),
            episodic_memory_reward_mae=float(np.mean(abs(memory_predictions - truth))),
            episodic_memory_predictions=memory_predictions.tolist(),
            final_policy_uses_all_eligible_records=True,
            heldout_metrics_apply_to_training_split_models_only=True,
            final_weights_sha256=sha(args.output / "policy_all_data.pt"),
            production_changed=False,
            hardware_requested=False,
            physical_control_benefit_verified=False,
            measurement_labels_are_manual_truth=False,
            note="Critic calibration on held-out logged actions is not off-policy control-performance evaluation. No counterfactual outcomes or real improvement claims. Current-chip visual calibration and unsupported actions remain outside this policy.",
        ),
    )
    snap = args.output / "source_snapshot"
    snap.mkdir()
    for p in [Path(__file__), Path("backend/optimization/offline_policy.py")]:
        shutil.copyfile(p, snap / p.name)
    print("Final policy trained on", len(rows), "steady records; held out", len(test), "during evaluation", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args())
