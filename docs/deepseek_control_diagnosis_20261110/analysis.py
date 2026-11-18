"""Read-only analysis of the 2026-11-10 72.5 um live run (no repository writes).

The per-frame value used here is the mean of `conditional_diameters_um` of that
frame, so a 10 s window mean reproduces the pipeline's `mean_um` exactly.
Outputs into the temp OUT dir: stats.json + 3 PNG.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy import stats as sps

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# usage: python analysis.py [<run dir>] [<output dir>]
DEFAULT_RUN = r"E:/MCS_QT_Data/experiments/live_validation_20261110_round1/next_cv10_target72p5_run01"
RUN = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_RUN
if not RUN.endswith(("/", "\\")):
    RUN += os.sep
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)

summary = json.load(open(RUN + "analysis_summary.json", encoding="utf-8"))
periods = summary["periods"]
target = float(summary["result"]["target_um"])
hold = summary["hold_metrics"]

# ---------------------------------------------------------------- frames
rows = []
with open(RUN + "online/online_measurements.ndjson", encoding="utf-8") as fh:
    for line in fh:
        r = json.loads(line)
        ds = r.get("conditional_diameters_um") or []
        if not ds:
            continue
        rows.append(
            (
                float(r["completed_monotonic"]),
                float(r["q1"]),
                float(r["q2"]),
                int(r["epoch"]),
                float(np.mean(ds)),
                int(len(ds)),
            )
        )

t = np.array([r[0] for r in rows])
ep = np.array([r[3] for r in rows])
val = np.array([r[4] for r in rows])
ndrop = np.array([r[5] for r in rows])

# ------------------------------------------------------------ transactions
solves = json.load(open(RUN + "mpc_solves.json", encoding="utf-8"))
if isinstance(solves, dict):
    solves = solves.get("solves") or []
tx = []
for rec in solves:
    if rec.get("transaction_committed") and rec.get("transaction_completed_monotonic"):
        guard = rec.get("response_guard") or {}
        tx.append(
            dict(
                started=float(rec.get("transaction_started_monotonic") or 0.0),
                t=float(rec["transaction_completed_monotonic"]),
                flows=[float(v) for v in rec["verified_flows_ul_min"]],
                guard=guard,
            )
        )
tx.sort(key=lambda r: r["t"])

w0 = float(periods[0]["window_start"])
w_end = float(periods[-1]["window_end"])
tx_start = tx[0]["started"] if tx else w_end

# ------------------------------------------------- 1 s series (timing only)
bins = np.floor(t - w0).astype(int)
bt, bv, bn = [], [], []
for b in range(0, int(math.ceil((w_end - w0))) + 1):
    m = bins == b
    if m.sum() >= 15:
        bt.append(w0 + b + 0.5)
        bv.append(float(np.mean(val[m])))
        bn.append(int(m.sum()))
bt = np.array(bt)
bv = np.array(bv)

stable = (bt < tx_start - 2)
sbt, sbv = bt[stable], bv[stable]
best = None
for i in range(10, len(sbv) - 10):
    a1, a2 = sbv[:i], sbv[i:]
    s = math.sqrt(a1.var(ddof=1) / len(a1) + a2.var(ddof=1) / len(a2))
    if s <= 0:
        continue
    stat = abs(a1.mean() - a2.mean()) / s
    if best is None or stat > best["stat"]:
        best = dict(stat=float(stat), index=int(i), time_s=float(sbt[i] - w0),
                    before=float(a1.mean()), after=float(a2.mean()),
                    delta=float(a2.mean() - a1.mean()))
sd_1s_pre = float(np.std(sbv[: best["index"]], ddof=1))
sd_1s_post = float(np.std(sbv[best["index"]:], ddof=1))
ac1 = float(np.corrcoef(sbv[:-1], sbv[1:])[0, 1])

# ------------------------------------------------- window-level statistics
e1 = [p for p in periods if int(p["epoch"]) == 1]
e1_means = np.array([p["mean_um"] for p in e1])
n_step_w = max(2, best["index"] // 10)
pre_w, post_w = e1_means[:n_step_w], e1_means[n_step_w:]
sd_w_pre = float(np.std(pre_w, ddof=1))
sd_w_post = float(np.std(post_w, ddof=1))
sd_w_all = float(np.std(e1_means, ddof=1))

# ------------------------------------------------------------ response
def level(lo, hi):
    m = (t >= lo) & (t < hi)
    return float(np.mean(val[m])) if m.sum() > 20 else float("nan")


prof = []
for k, r in enumerate(tx):
    pre_lv = level(r["t"] - 14, r["t"] - 2)
    seq = []
    for a in range(5, 75, 10):
        seq.append(dict(dt=a, level=level(r["t"] + a, r["t"] + a + 10)))
    prof.append(dict(index=k + 1, flows=r["flows"], pre_level=pre_lv,
                     guard=dict(nominal=r["guard"].get("nominal_change_um"),
                                observed=r["guard"].get("observed_change_um")),
                     seq=seq))

pre_all = level(tx[0]["started"] - 26, tx[0]["started"] - 4) if tx else float("nan")
end_level = level(w_end - 12, w_end)
net_change = end_level - pre_all

# exponential fit after the last transaction: reported to show identifiability
last = tx[-1]["t"]
seg_t = bt[(bt > last) & (bt < last + 80)]
seg_v = bv[(bt > last) & (bt < last + 80)]
y_pre = level(last - 14, last - 2)
fit = None
for tau in np.arange(5.0, 160.0, 2.5):
    x = 1.0 - np.exp(-(seg_t - last) / tau)
    denom = float(np.dot(x, x))
    amp = float(np.dot(seg_v - y_pre, x) / denom) if denom else 0.0
    sse = float(np.sum((seg_v - (y_pre + amp * x)) ** 2))
    if fit is None or sse < fit["sse"]:
        fit = dict(tau=float(tau), amp=amp, sse=sse, n=int(len(seg_t)), edge=bool(tau > 155))

# ------------------------------------------------------------- criteria
sigma = sd_w_all
detect = {}
for dv in (2.0, 1.0, 0.5, 0.25):
    n = 2.0 * (sps.norm.ppf(0.975) + sps.norm.ppf(0.8)) ** 2 * sigma**2 / dv**2
    detect[dv] = dict(n_windows=float(n), seconds=float(n * 10.0))


def p_qualify(delta, half=0.5, n=6, sd=sigma):
    sem = sd / math.sqrt(n)
    return float(sps.norm.cdf((half - delta) / sem) - sps.norm.cdf((-half - delta) / sem))


def p_hold(delta, half=1.0, n=12, need=11, sd=sigma):
    p = float(sps.norm.cdf((half - delta) / sd) - sps.norm.cdf((-half - delta) / sd))
    return float(sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(need, n + 1)))


curves = [dict(delta_um=dv, p_qualify=p_qualify(dv), p_hold=p_hold(dv)) for dv in (0.0, 0.5, 1.0, 1.5, 2.0)]
deadband = 0.5
p_chatter = float(2 * sps.norm.cdf(-deadband / sigma))
false_move = dict(deadband_um=deadband, p_window_outside=p_chatter,
                  decisions_240s=24, expected_outside=float(p_chatter * 24))

# droplet-sampling floor vs observed window scatter
cv = float(summary["baseline_metrics"]["combined_cv_percent"]) / 100.0
n_drop_window = float(np.mean(ndrop)) * 1000.0
sem_droplets = float(np.mean(e1_means)) * cv / math.sqrt(n_drop_window)

out = dict(
    run=RUN, target_um=target, elapsed_s=summary["result"]["elapsed_s"],
    n_frames=int(len(t)), drops_per_frame=float(np.mean(ndrop)),
    tx=[dict(index=i + 1, started=r["started"], completed=r["t"], flows=r["flows"],
             guard=dict(nominal=r["guard"].get("nominal_change_um"),
                        observed=r["guard"].get("observed_change_um"),
                        residual=r["guard"].get("residual_um"))) for i, r in enumerate(tx)],
    periods=[dict(t=float(p["window_start"] - w0), epoch=int(p["epoch"]), q1=p["q1"], q2=p["q2"],
                  mean=p["mean_um"], cv=p["cv_percent"], px=p["mean_length_px"]) for p in periods],
    task1=dict(changepoint=best, sd_1s_pre=sd_1s_pre, sd_1s_post=sd_1s_post, lag1_1s=ac1,
               sd_window_pre=sd_w_pre, sd_window_post=sd_w_post, sd_window_all=sd_w_all,
               pre_windows=[float(v) for v in pre_w], post_windows=[float(v) for v in post_w],
               window_mean_pre=float(np.mean(pre_w)), window_mean_post=float(np.mean(post_w)),
               step_um=float(np.mean(pre_w) - np.mean(post_w)), sem_droplets_um=sem_droplets),
    task2=dict(profile=prof, pre_all_level=pre_all, end_level=end_level, net_change_um=net_change,
               exp_fit=fit, y_pre=y_pre),
    task3=dict(sigma_window_um=sigma, detectable=detect, curves=curves,
               false_move=false_move, hold_metrics=hold),
)
json.dump(out, open(os.path.join(OUT, "stats.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- figures
pt = [p["window_start"] - w0 for p in periods]
pm = [p["mean_um"] for p in periods]
fig, ax = plt.subplots(figsize=(9.6, 4.6))
ax.axhspan(target - 1, target + 1, color="#dfe9f5", label="acceptance +-1 um")
ax.axhspan(target - 0.5, target + 0.5, color="#b9cfe8", label="target zone +-0.5 um")
ax.plot(pt, pm, "o-", color="#12355b", lw=1.2, ms=4, label="10 s window mean")
for i, r in enumerate(tx):
    ax.axvline(r["t"] - w0, color="#b03030", ls="--", lw=1)
    ax.text(r["t"] - w0 + 1.2, 74.3, f"TX{i+1} {r['flows'][0]:.1f}/{r['flows'][1]:.1f}", color="#b03030", fontsize=8)
ax.axhline(target, color="#444", lw=0.8, ls=":")
ax.set_xlabel("elapsed since first monitored window (s)")
ax.set_ylabel("droplet diameter (um)")
ax.set_title("2026-11-10 72.5 um run: window means and the two pump writes")
ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_periods.png"), dpi=160)

fig, axes = plt.subplots(len(tx), 1, figsize=(9.6, 3.3 * len(tx)))
axes = np.atleast_1d(axes)
for i_tx, (ax, r) in enumerate(zip(axes, tx)):
    m = (t > r["t"] - 30) & (t < r["t"] + 90)
    ax.plot(t[m] - r["t"], val[m], ".", ms=2.5, color="#12355b", alpha=0.6)
    ax.axvline(0, color="#b03030", ls="--")
    ax.axhline(target, color="#888", ls=":", lw=0.9)
    ax.set_xlabel("seconds after pump write"); ax.set_ylabel("diameter (um)")
    ax.set_title(f"TX{i_tx+1}: {r['flows'][0]:.2f}/{r['flows'][1]:.2f} uL/min (frame means)")
    ax.grid(alpha=0.2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_transactions.png"), dpi=160)

fig, ax = plt.subplots(figsize=(7.4, 4.2))
ds = [r["delta_um"] for r in curves]
ax.plot(ds, [r["p_qualify"] for r in curves], "o-", label="pass 6-window qualification (aggregate in +-0.5)")
ax.plot(ds, [r["p_hold"] for r in curves], "s-", label="pass 120 s hold (>=11/12 windows in +-1)")
ax.set_xlabel("true offset from target (um)"); ax.set_ylabel("probability")
ax.set_ylim(0, 1.02); ax.grid(alpha=0.25); ax.legend(fontsize=7)
ax.set_title(f"criterion behaviour at measured window sd = {sigma:.2f} um")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_criteria.png"), dpi=160)

print(json.dumps(out["task1"], ensure_ascii=False, indent=1))
print(json.dumps({k: v for k, v in out["task2"].items() if k != "profile"}, ensure_ascii=False, indent=1))
print(json.dumps(out["tx"], ensure_ascii=False, indent=1))
print(json.dumps(dict(sigma=sigma, curves=curves, false_move=false_move, detect=detect), ensure_ascii=False, indent=1))
