"""Figures for the sealed Control Tier 1 simulation suite."""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backend.campaign.tier1_control import ARMS

COLORS = ("#596273", "#B46B1D", "#14627B", "#8A5183", "#187B53")
LABELS = ("Open loop", "Discrete PI", "Standard MPC", "No-prior MPC", "Proposed")


def timeline(results: dict):
    fig, axes = plt.subplots(4, 1, figsize=(7.25, 8.15), sharex=True)
    fig.subplots_adjust(left=.16, right=.98, top=.91, bottom=.075, hspace=.24)
    for arm, color, label in zip(ARMS, COLORS, LABELS, strict=True):
        rows = results[arm]["trace"]
        start = [r["elapsed_s"] for r in rows]
        times = np.asarray(start) + 5
        truth = [r["true_diameter_um"] for r in rows]
        visual = [r["window"]["median_um"] for r in rows]
        axes[0].plot(times, truth, color=color, lw=1.4 if arm == "proposed" else .85, label=label)
        axes[1].plot(times, visual, color=color, lw=.75, marker=".", markersize=1.4, alpha=.90)
        ratios = [r["window"]["flow_readback"]["ratio"] for r in rows]
        axes[2].step(start, ratios, where="post", color=color, lw=1.05)
        events = [i for i, r in enumerate(rows) if r["transaction_id"]]
        axes[2].scatter(times[events] + 5, np.asarray(ratios)[events], color=color, s=12, marker="v", zorder=4)
        axes[3].plot(times + 5, [r["oil_used_ul"] for r in rows], color=color, lw=.95)
    proposed = results["proposed"]["trace"]
    axes[0].step([r["elapsed_s"] for r in proposed], [r["target_um"] for r in proposed],
                 where="post", color="#171A1E", lw=1.0, ls="--", label="Reference")
    axes[0].legend(ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(.5, 1.32))
    axes[3].axhline(850, color="#424954", lw=.9, ls="--")
    axes[3].set_ylim(0, 900)
    for axis, label in zip(axes, ("Plant diameter (µm)", "Visual diameter (µm)",
                                  "Encoded oil/water", "Cumulative oil (µL)"), strict=True):
        axis.set_ylabel(label)
        axis.grid(axis="y", color="#E8EBED", linewidth=.6)
    axes[-1].set_xlabel("Time since baseline (s)")
    return fig


def hold_comparison(summary: dict):
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.65))
    fig.subplots_adjust(left=.17, right=.98, top=.96, bottom=.23, wspace=.48)
    for ax, field, title in zip(axes, ("active_hold", "steady_mae_um", "restarts"),
                               ("In-domain active holds (%)", "Tail MAE (µm)", "Verified restarts / case"), strict=True):
        rows = [summary["A_in_domain"][arm] for arm in ARMS]
        values = ([100 * r[field] / r["total"] for r in rows] if field == "active_hold"
                  else [r[field]["mean"] for r in rows])
        ax.barh(range(5), values, color=COLORS, height=.60)
        ax.set_xlabel(title)
        ax.set_yticks(range(5), LABELS if ax is axes[0] else [""] * 5)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#E8EBED", linewidth=.6)
        ax.set_axisbelow(True)
    return fig


def robustness(detail: dict, summary: dict):
    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.75))
    fig.subplots_adjust(left=.092, right=.985, top=.94, bottom=.22, wspace=.62)
    recovery = detail["D"]["recovery"]
    for scale, color in zip((1., 2., 3.), ("#14627B", "#B46B1D", "#8A5183"), strict=True):
        data = [c for c in recovery if c["mismatch"]["noise_scale"] == scale]
        values = []
        for mult in sorted({c["mismatch"]["amplitude_scale"] for c in data}):
            errors = [stage["steady_mae_um"] for c in data if c["mismatch"]["amplitude_scale"] == mult
                      for stage in c["metrics"]["stages"] if stage["steady_mae_um"] is not None]
            values.append((round(100 * (mult - 1)), *np.quantile(errors, [.25, .5, .75]).tolist()))
        if values:
            x, lo, mid, hi = np.array(values).T
            axes[0].plot(x, mid, marker="o", markersize=2.6, color=color, label=f"{scale:.0f}× noise")
            axes[0].fill_between(x, lo, hi, color=color, alpha=.12, linewidth=0)
    axes[0].set(xlabel="Pulse amplitude shift (%)", ylabel="Tail MAE (µm)")
    axes[0].legend(frameon=False, loc="best")
    pareto = {(r["oil_used_ul"], r["tail_mae_um"], r["restarts"], r["nondominated"])
              for r in summary["D"]["pareto"] if r["tail_mae_um"] is not None}
    for count in sorted({p[2] for p in pareto}):
        points = sorted(p for p in pareto if p[2] == count)
        for x, y, _, front in points:
            axes[1].scatter(x, y, facecolor=COLORS[count % len(COLORS)] if front else "none",
                            edgecolor=COLORS[count % len(COLORS)], s=21 if front else 12,
                            marker=("o", "s", "^", "D")[count % 4], alpha=.95 if front else .5)
        axes[1].scatter([], [], color=COLORS[count % len(COLORS)], s=16,
                        marker=("o", "s", "^", "D")[count % 4], label=str(count))
    axes[1].set(xlabel="Cumulative oil (µL)", ylabel="Mean tail MAE (µm)")
    axes[1].legend(frameon=False, loc="best", ncol=2, title="Verified restarts", fontsize=6)
    samples = detail["B"]["proposed"]["iss"]["samples"]
    axes[2].plot([r["index"] for r in samples], [r["tracking_error_um"] for r in samples],
                 color=COLORS[-1], label="Closed-loop error")
    axes[2].plot([r["index"] for r in samples],
                 [r["tracking_bound_um"] if r["tracking_applicable"] else np.nan for r in samples], ls="--", color="#343944",
                 label="ISS bound")
    axes[2].axhline(1, color="#9B7950", lw=.7, ls=":", label="Tracking tolerance")
    axes[2].set(xlabel="Accepted update (scenario B)", ylabel="Absolute tracking error (µm)")
    axes[2].legend(frameon=False, loc="best")
    return fig


def figures(output: Path, summary: dict, detail: dict, *, audit_scripts: Path | None) -> None:
    matplotlib.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.spines.top": False,
                                "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none", "figure.facecolor": "white",
                                "axes.titlepad": 6})
    if audit_scripts is not None:
        sys.path.insert(0, str(audit_scripts.resolve()))
        from audit_panel_alignment import require_matplotlib_panel_alignment
    panels = {"scenario_A": hold_comparison(summary), "scenario_B": timeline(detail["B"]),
              "scenario_D": robustness(detail, summary)}
    with TemporaryDirectory(prefix="tier1_figures_") as temp:
        for name, fig in panels.items():
            if audit_scripts is not None:
                require_matplotlib_panel_alignment(fig, json_out=output / f"{name}.alignment.json")
                pdf = Path(temp) / f"{name}.pdf"
                fig.savefig(pdf)
                text_audit = subprocess.run([sys.executable, str(audit_scripts / "audit_pdf_text.py"), str(pdf), "--json"],
                                            check=True, capture_output=True)
                (output / f"{name}.text.json").write_bytes(text_audit.stdout)
                subprocess.run([sys.executable, str(audit_scripts / "audit_figure_collisions.py"), str(pdf),
                                "--json-out", str(output / f"{name}.collisions.json")], check=True)
            fig.savefig(output / f"{name}.svg")
            fig.savefig(output / f"{name}.png", dpi=600)
            plt.close(fig)
