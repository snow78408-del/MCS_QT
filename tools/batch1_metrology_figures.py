"""Publication layout for the paired metrology and stage-wise source audits."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from tools.batch1_metrology_calibration import MODELS
from tools.batch1_metrology_observation import BACKGROUND_UM, FACTORS
from tools.offline_sprint_io import read

Q = ("30", "40", "50", "60", "70")
COLORS = ("#496CAD", "#24788A", "#137F6C", "#A87630", "#895984")


def _density(ax, obs):
    grid = np.linspace(35, 107, 540)
    bins = np.arange(35., 110., 1.7)
    for i, (key, color) in enumerate(zip(Q, COLORS, strict=True)):
        row = obs[key]["steady"]
        data = np.asarray(obs[key]["steady_diameters_um"])
        counts, edges = np.histogram(data, bins=bins)
        density = counts / (len(data) * np.diff(edges))
        offset = .155 * (4 - i)
        ax.stairs(density + offset, edges, baseline=offset, color=color, alpha=.32, fill=True)
        centers = row["d1_um"] * FACTORS
        sd = row["relative_sd"] * centers
        gaussian = np.exp(-.5 * ((grid[:, None] - centers) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        projected = gaussian @ row["weights"][:3] + row["weights"][3] / np.diff(BACKGROUND_UM)[0]
        ax.plot(grid, projected + offset, color=color, lw=1.)
        for component, x in enumerate(centers[:2]):
            ax.vlines(x, offset, offset + (.103 if component == 0 else .081), color=color,
                      linewidth=.7, linestyle="-" if component == 0 else "--")
        flag = "*" if key == "60" else ""
        ax.text(112, offset + .025, f"{key} | {100 * row['coalesced_fraction']:.0f}%{flag}", color=color,
                fontsize=6, ha="left")
    ax.set(xlim=(35, 126), ylim=(0, .82), xlabel="Observation diameter (µm)", ylabel="Density + vertical offset")
    ax.set_yticks([])
    ax.text(.97, .95, "Q1 | merged", transform=ax.transAxes, ha="right", va="top", fontsize=6)
    ax.legend(handles=[Line2D([0], [0], color="#333333", label="D1"),
                       Line2D([0], [0], color="#333333", linestyle="--", label="1.260 × D1")],
              loc="upper left", frameon=False, ncol=2, fontsize=6)


def _blind(ax, data):
    cases, main = data["cases"], data["main"]
    grid = np.array([47., 65.])
    ax.fill_between(grid, grid - 2., grid + 2., color="#e6eef1")
    ax.fill_between(grid, grid - 1., grid + 1., color="#c4dce2")
    ax.plot(grid, grid, color="#687380", lw=.7)
    marks = {"training": "o", "clean_holdout": "s", "perturbed_holdout": "^", "independent_1204": "D"}
    colors = ("#a3a5ac", "#c17a35", "#096c81")
    for model, color in zip(MODELS[:3], colors, strict=True):
        for key, case in cases.items():
            point = main[model]["by_case"][key]
            if point["predicted_um"] is not None:
                ax.scatter(point["reference_um"], point["predicted_um"], marker=marks[case["group"]],
                           s=25, color=color, edgecolor="white", linewidth=.45, zorder=3)
    models = [Line2D([0], [0], marker="o", ls="", color=c, label=m[:2], markersize=4.4)
              for c, m in zip(colors, MODELS, strict=False)]
    groups = [Line2D([0], [0], color="#454b52", marker=m, ls="", label=label, markersize=4.4)
              for m, label in zip(marks.values(), ("Train", "Clean", "Perturbed", "12-04"), strict=True)]
    ax.legend(handles=models + groups, ncol=2, fontsize=5.6, frameon=False, loc="lower right",
              handletextpad=.35, columnspacing=.9, borderaxespad=.6)
    ax.set(xlim=(45, 67), ylim=(45, 67), xlabel="Observation single-sphere diameter (µm)",
           ylabel="Predicted diameter (µm)")
    ax.text(.04, .95, "±1 / ±2 µm", transform=ax.transAxes, fontsize=6, va="top")


def _decomposition(ax, data):
    xpos = np.arange(len(Q))
    rows = [data["main"][MODELS[2]]["by_case"][q] for q in Q]
    l_app = np.asarray([row["apparent_um"] for row in rows])
    blur = np.asarray([row["blur_um"] for row in rows])
    ax.bar(xpos, l_app - blur, .64, color="#1c7c8b", label="Deblurred length")
    ax.bar(xpos, blur, .64, bottom=l_app - blur, color="#c5d5dd", label="Exposure travel (80 µs)")
    ax.set(xticks=xpos, xticklabels=Q, xlabel="Requested Q1 (µL/min)", ylabel="Axial length (µm)",
           ylim=(0., max(l_app) * 1.31))
    ax.legend(loc="upper left", frameon=False, fontsize=6)


def _pitch(ax, data):
    main = data["main"][MODELS[2]]
    x = np.arange(len(Q))
    ax.axhline(main["parameters"]["kappa"], color="#687380", lw=.9, linestyle="--", label="Fitted κ")
    cases = [data["cases"][q] for q in Q]
    center = np.asarray([row["kappa_pitch"] for row in cases])
    bounds = np.asarray([row["kappa_pitch_iqr"] for row in cases]).T
    ax.errorbar(x, center, yerr=np.maximum(0., np.array([center - bounds[0], bounds[1] - center])),
                color="#137f6c", fmt="o", ms=3.5, capsize=2., label="Pitch κ (IQR)")
    twin = ax.twinx()
    twin.spines["right"].set_visible(True)
    residuals = [main["by_case"][q]["signed_um"] for q in Q]
    twin.plot(x + .12, residuals, "-s", color="#ac6933", ms=3., lw=.85, label="Diameter residual")
    ax.set_xlim(-.25, 4.37)
    max_abs = max(2., max(abs(float(k)) for k in residuals)) * 1.4
    twin.set(ylim=(-max_abs, max_abs), ylabel="Prediction − reference (µm)")
    twin.yaxis.label.set_color("#ac6933")
    twin.tick_params(axis="y", colors="#ac6933")
    ax.set(xlabel="Requested Q1 (µL/min)", ylabel="Slip ratio", xticks=x, xticklabels=Q)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + .35 * (hi - lo))
    handles, labels = ax.get_legend_handles_labels()
    extra, names = twin.get_legend_handles_labels()
    ax.legend(handles + extra, labels + names, loc="lower left", bbox_to_anchor=(0., 1.02),
              ncol=3, columnspacing=.8, handletextpad=.35, borderaxespad=0, frameon=False, fontsize=5.8)


def _timeline(output, generation):
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(7.2, 6.0), layout="constrained")
    model_path = output / "generation_phase_check.json"
    audited = read(model_path) if model_path.exists() else None
    for q, ax, color in zip(Q, axes, COLORS, strict=True):
        row = generation[q]
        t = [sum(v["bounds_s"]) / 2 for v in row["timeline"]]
        ax.plot(t, [v["activity_dn"] for v in row["timeline"]], lw=1, color=color)
        for lo, hi in row["steady_windows_s"]:
            ax.axvspan(lo, hi, color="#a6c7cf", alpha=.25)
        ax.axhline(row["activity_cutoff_dn"], color="#979797", linestyle=":", lw=.7)
        ax.set_ylabel(f"{q}  DN")
        if audited is not None:
            coverage = ax.twinx()
            windows = audited[q]["sliding_bins"]
            coverage.plot(t, [100 * v["candidate_frame_fraction"] for v in windows],
                          color="#333b43", ls="--", lw=.6, alpha=.8)
            coverage.set(ylim=(-5, 105), yticks=[0, 100])
            coverage.tick_params(axis="y", labelsize=5.8)
    if audited is not None:
        axes[0].set_title("Solid: all-frame activity   |   Dashed: default-chain frame coverage (%)", fontsize=7)
    axes[-1].set(xlabel="Time from verified pump start (s)", xlim=(0, 180))
    fig.savefig(output / "generation_activity.png", dpi=300)
    plt.close(fig)


def render_figures(output, generation, obs, data):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 7.3, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": .7})
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6))
    fig.subplots_adjust(left=.087, right=.89, bottom=.105, top=.943, wspace=.40, hspace=.47)
    for ax, label in zip(axs.ravel(), "abcd", strict=True):
        ax.text(-.15, 1.06, label, transform=ax.transAxes, fontsize=9, va="bottom", fontweight="bold")
    _density(axs[0, 0], obs)
    _blind(axs[0, 1], data)
    _decomposition(axs[1, 0], data)
    _pitch(axs[1, 1], data)
    skill_scripts = os.environ.get("NATURE_FIGURE_SCRIPTS")
    if skill_scripts:
        sys.path.insert(0, skill_scripts)
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(fig, axes=list(axs.ravel()),
                                           json_out=str(output / "calibration_validation_figure.alignment.json"),
                                           tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(output / "calibration_validation_figure.png", dpi=600)
    fig.savefig(output / "calibration_validation_figure.svg")
    fig.savefig(output / "calibration_validation_figure.pdf")
    plt.close(fig)
    _timeline(output, generation)
