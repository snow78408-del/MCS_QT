"""Render and verify the two 2026-12-10 Tier 1 real-bench paper figures."""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.transforms import ScaledTranslation
import numpy as np
from PIL import Image

from closeout_tier1_live_20261210 import MAIN, OFFICIAL, RETEST, digest, origin_of, raw_rows, read, stage_center, write
from control_tier1_sim_figures import COLORS


FIG4 = "fig4_chip1_live_adaptation_and_faults"
FIG5 = "fig5_chip2_three_arm_live_comparison"
INK, PI, PROPOSED, _, _ = COLORS
MPC = INK
REFERENCE = "#343B45"
BAND = "#EDF0F2"
BLACKOUT = "#DEE3EB"
REJECTION = "#F4E8D8"
ARM_NAMES = ("Discrete PI", "Standard MPC", "Proposed")
ARM_COLORS = (PI, MPC, PROPOSED)
ARM_LINES = ("-.", "--", "-")
RESTART = Line2D([], [], marker="^", ls="none", color=REFERENCE, markersize=4, label="Verified restart")
REF = Line2D([], [], ls="--", color=REFERENCE, lw=.9, label="Reference")
TOL = Patch(facecolor=BAND, edgecolor="none", label="±1 µm")


def panel(ax, letter: str, title: str) -> None:
    offset = ScaledTranslation(-17 / 72, 6 / 72, ax.figure.dpi_scale_trans)
    ax.text(0, 1, letter.lower(), transform=ax.transAxes + offset, ha="left", va="bottom",
            fontsize=9, fontweight="bold")
    ax.set_title(title, loc="left", pad=7, fontweight="bold", fontsize=8.5)


def series(data: dict) -> dict:
    trace = data["trace"]
    origin = origin_of(trace)
    windows = [dict(start_s=row["elapsed_s"], end_s=row["window"]["source_end_s"] - origin,
                    window_index=row["window"]["window_index"], epoch=row["window"]["epoch"],
                    diameter_um=stage_center(row), target_um=row["target_um"], target_status=row["target_status"],
                    action_reason=row["action_reason"], flow_readback=row["window"]["flow_readback"]) for row in trace]
    transitions = [dict(transaction_id=tx["transaction_id"], kind=tx["kind"], time_s=tx["run_verified_s"] - origin,
                        q1_ul_min=tx["readback"]["q1_ul_min"], q2_ul_min=tx["readback"]["q2_ul_min"])
                   for tx in data["transitions"] if tx["ok"] and tx["run_verified_s"] is not None]
    return dict(windows=windows, transitions=transitions, end_s=windows[-1]["end_s"], schedule=data["schedule"],
                initial_q1=windows[0]["flow_readback"]["q1_ul_min"])


def plot_diameter(ax, series_data: dict, *, color: str, line="-", start_s=0.) -> None:
    xs, ys = [], []
    last_epoch = None
    for window in series_data["windows"]:
        center = (window["start_s"] + window["end_s"]) / 2
        if center < start_s:
            continue
        if last_epoch != window["epoch"]:
            xs.append(center)
            ys.append(np.nan)
        xs.append(center)
        ys.append(window["diameter_um"])
        last_epoch = window["epoch"]
    ax.plot(xs, np.array(ys, dtype=float), color=color, ls=line, lw=1.15, marker="o", ms=2, zorder=3)


def plot_reference(ax, schedule, end_s: float) -> None:
    x, target = map(np.asarray, zip(*schedule, [end_s, schedule[-1][1]]))
    ax.fill_between(x, target - 1., target + 1., color=BAND, step="post", linewidth=0, zorder=0)
    ax.step(x, target, where="post", color=REFERENCE, lw=.9, ls="--", zorder=1)


def plot_flow(ax, series_data: dict, *, color: str, line="-", filled=True, start_s=0.) -> None:
    tx = series_data["transitions"]
    visible = [row for row in tx if row["time_s"] >= start_s]
    initial = next((row["q1_ul_min"] for row in reversed(tx) if row["time_s"] < start_s), series_data["initial_q1"])
    x = [row["time_s"] for row in visible]
    levels = [initial, *(row["q1_ul_min"] for row in visible)]
    ax.step([start_s, *x, series_data["end_s"]], [*levels, levels[-1]], where="post",
            color=color, ls=line, lw=1.15, zorder=2)
    ax.plot(x, levels[1:], marker="^", color=color, markerfacecolor=color if filled else "none", markeredgewidth=.75,
            ls="none", markersize=4.0 if filled else 5.6, zorder=4 if filled else 5)


def microscope_inset(ax, source: Path, record: dict, bounds, label: str) -> None:
    inset = ax.inset_axes(bounds)
    with Image.open(source / record["path"]) as image:
        gray = np.asarray(image.convert("L"))
    left, right, top, bottom = record["crop_xyxy"]
    inset.imshow(gray[top:bottom, left:right], cmap="gray", vmin=64, vmax=156,
                 interpolation="nearest", aspect="equal")
    x_end = right - left - 16
    inset.plot([x_end - 50. / record["scale_um_per_px"], x_end], [bottom - top - 12] * 2,
               lw=1.2, solid_capstyle="butt", color="white")
    inset.axis("off")
    inset.set_title(label, pad=2, fontsize=6.8)


def fig4(source: Path, retest: dict, main: dict, faults: dict, insets: list[dict]):
    fig, (a, b, c, d) = plt.subplots(4, 1, figsize=(7.16, 7.15),
                                    gridspec_kw={"height_ratios": [1.20, .75, 1.55, .62]})
    fig.subplots_adjust(left=.132, right=.977, top=.937, bottom=.084, hspace=.70)
    panel(a, "A", "Chip 1 · Two-step tracking retest")
    panel(b, "B", "Quantized input and verified restarts")
    panel(c, "C", "Chip 1 · Optical interruption and rejected request in the main run")
    panel(d, "D", "Input held through both events")
    plot_reference(a, retest["schedule"], retest["end_s"])
    plot_diameter(a, retest, color=PROPOSED)
    plot_flow(b, retest, color=PROPOSED)
    a.legend(handles=[Line2D([], [], color=PROPOSED, marker="o", ms=2, label="Qualified estimate"), REF, TOL],
             loc="lower center", bbox_to_anchor=(.71, 1.08), ncol=3, fontsize=6.7, borderaxespad=0)
    b.legend(handles=[RESTART], loc="lower right", bbox_to_anchor=(1, 1.08), fontsize=6.7, borderaxespad=0)
    correction = next(tx for tx in retest["transitions"] if tx["kind"] == "feedback_correction")
    first_overshoot = next(w for w in retest["windows"] if w["diameter_um"] is not None
                           and w["start_s"] < correction["time_s"] and w["diameter_um"] > 64.)
    first_t = (first_overshoot["start_s"] + first_overshoot["end_s"]) / 2
    a.annotate("First overshoot", xy=(first_t, first_overshoot["diameter_um"]), xytext=(46., 66.0),
               arrowprops=dict(arrowstyle="-", lw=.65, color=REFERENCE), fontsize=7, color=REFERENCE)
    a.text(66., 64.9, "Back in band after one correction", fontsize=7, color=PROPOSED)
    b.text(47., 42.0, "Step 1 correction", fontsize=7., color=PROPOSED)
    for ax in (a, b):
        ax.set_xlim(0., 249.)
        ax.set_xticks([0, 30, 60, 90, 120, 150, 180, 210, 240])
    a.tick_params(labelbottom=False)
    a.set(ylim=(55., 67.5), yticks=[56, 59, 63, 66], ylabel="Estimated diameter (µm)")
    b.set(ylim=(37., 55.), yticks=[40, 45, 50, 55], xlabel="Elapsed time in retest (s)", ylabel="Q1 (µL/min)")

    occ_start, occ_end = faults["gate_window_interval_s"]
    reject_start, reject_end = faults["rejection_interval_s"]
    for ax in (c, d):
        ax.axvspan(occ_start, occ_end, color=BLACKOUT, lw=0, zorder=.5)
        ax.axvspan(reject_start, reject_end, color=REJECTION, lw=0, zorder=.5)
        ax.set_xlim(255, 412.)
        ax.set_xticks([260, 280, 300, 320, 340, 360, 380, 400])
    c.step([255., main["schedule"][-1][0], main["end_s"]], [61.5, 90., 90.], where="post",
           color=REFERENCE, ls="--", lw=.9)
    plot_diameter(c, main, color=PROPOSED, start_s=255.)
    plot_flow(d, main, color=PROPOSED, start_s=255.)
    recovered = faults["first_recovered_window_interval_s"]
    c.plot(np.mean(recovered), faults["first_recovered_window_diameter_um"], "o", ms=4,
           color=PROPOSED, markerfacecolor="white", zorder=5)
    c.text(272.8, 74., "Nominal 20 s\nblackout", color=REFERENCE, fontsize=7)
    c.text(295.2, 69., "First full\nwindow\nrecovers", color=PROPOSED, fontsize=7)
    c.text(325., 92.6, "90 µm out_of_domain_rejected", fontsize=7.2, color=REFERENCE)
    microscope_inset(c, source, insets[0], [.43, .40, .25, .25], "Detached plugs before blackout")
    microscope_inset(c, source, insets[1], [.72, .40, .25, .25], "Blackout · raw 00138")
    c.text(361., 71.5, "Inset scale bars 50 µm", ha="center", fontsize=6.7)
    d.text((occ_start + occ_end) / 2., 49.25, "0 restarts", ha="center", fontsize=7)
    d.text((reject_start + reject_end) / 2., 49.25, "0 restarts", ha="center", fontsize=7)
    c.tick_params(labelbottom=False)
    c.set(ylim=(57, 96), yticks=[60, 70, 80, 90], ylabel="Estimated diameter (µm)")
    d.set(ylim=(46.8, 50.25), yticks=[47, 48, 49, 50], ylabel="Q1 (µL/min)", xlabel="Elapsed time in main run (s)")
    return fig, [a, b, c, d]


def fig5(traces: list[dict], runs: list[dict]):
    fig = plt.figure(figsize=(7.16, 6.72))
    grid = fig.add_gridspec(3, 2, height_ratios=[1.11, .96, 1.04], left=.126, right=.969,
                            top=.895, bottom=.102, hspace=.66, wspace=.40)
    a = fig.add_subplot(grid[0, :])
    b = fig.add_subplot(grid[1, :])
    c = fig.add_subplot(grid[2, 0])
    d = fig.add_subplot(grid[2, 1])
    panel(a, "A", "Chip 2 · Three-arm tracking on one chip")
    panel(b, "B", "Quantized inputs and verified restarts")
    panel(c, "C", "Steady-state tracking error")
    panel(d, "D", "Actuation and oil use")

    plot_reference(a, traces[0]["schedule"], max(trace["end_s"] for trace in traces))
    for trace, color, line in zip(traces, ARM_COLORS, ARM_LINES):
        plot_diameter(a, trace, color=color, line=line)
        plot_flow(b, trace, color=color, line=line, filled=line != "--")
    handles = [Line2D([], [], color=color, ls=line, lw=1.3, label=label)
               for color, line, label in zip(ARM_COLORS, ARM_LINES, ARM_NAMES)]
    fig.legend(handles=[*handles, REF, TOL, RESTART], ncol=6, loc="upper center", bbox_to_anchor=(.548, .995),
               fontsize=7.1, columnspacing=1.5, handlelength=1.8)
    for ax in (a, b):
        ax.set_xlim(0, 249)
        ax.set_xticks([0, 30, 60, 90, 120, 150, 180, 210, 240])
    a.tick_params(labelbottom=False)
    a.set(ylabel="Estimated diameter (µm)", yticks=[57, 59, 61, 63, 65])
    b.set(ylabel="Q1 (µL/min)", ylim=(37, 58.5), yticks=[40, 45, 50, 55], xlabel="Elapsed time (s)")

    for i, run in enumerate(runs):
        for j, stage in enumerate(run["stages"]):
            x = j + (i - 1) * .225
            value = stage["steady_mae_um"]
            if value is None:
                c.text(x, .045, "NC", ha="center", va="bottom", color=ARM_COLORS[i], fontsize=6.6)
            else:
                c.bar(x, value, width=.185, color=ARM_COLORS[i], zorder=2)
                c.text(x, value + .052, f"{stage['steady_in_band_windows']}/5", ha="center", va="bottom", fontsize=6.5)
    c.set(ylim=(0, 1.21), yticks=[0, .5, 1.], xlim=(-.5, 1.5), xticks=[0, 1], xticklabels=["63.1", "59.1"],
          xlabel="Reference (µm)", ylabel="Steady MAE (µm)")
    c.text(.48, 1.105, "Windows within ±1 µm  ·  NC = unconfirmed", ha="center", fontsize=6.8)

    d.axis("off")
    metrics = [
        ("Restarts", [r["confirmed_restarts"] for r in runs], [0, 3, 6], 6.3),
        ("Oil (µL)", [r["oil_used_ul"] for r in runs], [0, 120, 240], 254),
        ("Final Q1\n(µL/min)", [r["terminal_flow"]["q1_ul_min"] for r in runs], [0, 30, 60], 64),
    ]
    for left, (label, values, ticks, limit) in zip([.035, .409, .771], metrics):
        mini = d.inset_axes([left, .06, .235, .76])
        mini.bar([0, 1, 2], values, width=.69, color=ARM_COLORS)
        mini.set_title(label, fontsize=7, pad=6)
        mini.set(ylim=(0, limit), yticks=ticks, xticks=[])
        mini.tick_params(axis="y", labelsize=6.3, length=2, pad=2)
    return fig, [a, b, c, d]


def checked_json(command: list[str], report_path: Path) -> dict:
    process = subprocess.run(command, capture_output=True, encoding="utf-8", check=False)
    report_path.write_text(process.stdout, encoding="utf-8")
    process.check_returncode()
    return json.loads(process.stdout)


def export_figure(fig, axes, output: Path, name: str, audit: Path) -> dict:
    from audit_panel_alignment import require_matplotlib_panel_alignment

    base = output / name
    alignment = require_matplotlib_panel_alignment(fig, axes=axes, json_out=base.with_suffix(".alignment.json"),
                                                   require_panel_labels=True, strict=True)
    pdf = base.with_suffix(".pdf")
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    text = checked_json([sys.executable, str(audit / "audit_pdf_text.py"), str(pdf), "--json"],
                        base.with_suffix(".text.json"))
    collision = checked_json([sys.executable, str(audit / "audit_figure_collisions.py"), str(pdf), "--strict", "--json"],
                             base.with_suffix(".collisions.json"))
    if text["warnings"] or text["minimum_found_pt"] is None:
        raise ValueError(f"Incomplete font-size audit for {name}")
    fig.savefig(base.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(base.with_suffix(".png"), dpi=600)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    return dict(alignment=alignment["verdict"], alignment_counts=alignment["summary"], panel_tolerance_pt=1.5,
                collisions=collision["summary"], min_pdf_font_pt=text["minimum_found_pt"],
                pdf_font_warnings=len(text["warnings"]), glyphs_below_minimum=text["below_minimum_count"], dpi=600)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--closeout", type=Path, required=True)
    parser.add_argument("--audit-scripts", type=Path, required=True)
    args = parser.parse_args()
    source, closeout, audit = args.source.resolve(), args.closeout.resolve(), args.audit_scripts.resolve()
    if closeout.is_relative_to(source) or source.is_relative_to(closeout):
        parser.error("The closeout must be separate from original data")
    output = closeout / "figures"
    output.mkdir(exist_ok=True)
    font_manager.findfont("Arial", fallback_to_default=False)
    matplotlib.rcParams.update({"font.family": "Arial", "font.size": 7.7, "axes.spines.top": False,
                                "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
                                "svg.hashsalt": "tier1-live-20261210",
                                "figure.facecolor": "white", "axes.linewidth": .65, "legend.frameon": False,
                                "xtick.labelsize": 7.0, "ytick.labelsize": 7.0})
    sys.path.insert(0, str(audit))

    checked_json([sys.executable, str(audit / "validate_figure.py"), __file__, "--backend", "python", "--json", "--strict"],
                 output / "source_preflight.json")
    summary = read(closeout / "daily_summary.json")
    by_id = {r["id"]: r for r in summary["runs"]}
    series_by_id = {}
    inset_scale = None
    for name in (MAIN, RETEST, *OFFICIAL[3:]):
        path = source / by_id[name]["source"]
        if digest(path) != by_id[name]["sha256"]:
            raise ValueError(f"Run differs from sealed source snapshot: {name}")
        run_data = read(path)
        series_by_id[name] = series(run_data)
        if name == MAIN:
            inset_scale = run_data["metrology"]["scale_um_per_px"]
    insets = [dict(row, crop_xyxy=[139, 568, 220, 300], scale_um_per_px=inset_scale,
                   display_grayscale_range=[64, 156], scale_bar_um=50)
              for row in raw_rows(source, MAIN) if row["seq"] in (137, 138)]
    for row in insets:
        if digest(source / row["path"]) != row["sha256"]:
            raise ValueError(f"Inset differs from archived hash: {row['path']}")
    faults = summary["chip1_fault_evidence"]
    write(output / "plot_source_data.json", dict(traces=series_by_id, main_run_faults=faults, microscopy_insets=insets,
          stage_statistics={name: by_id[name]["stages"] for name in series_by_id},
          arm_metrics={name: {key: by_id[name][key] for key in ("confirmed_restarts", "oil_used_ul", "terminal_flow")}
                       for name in OFFICIAL[3:]},
          definitions="Diameter points are qualified window medians plotted at window midpoint; gaps are unavailable values. "
                      "Restart markers use run-verified times; indicated Q1 is the verified encoded-flow readback. "
                      "Each Chip 2 arm is one run on the same chip; NC means steady state was unconfirmed."))
    comparisons = OFFICIAL[3:]
    export = partial(export_figure, output=output, audit=audit)
    results = {FIG4: export(*fig4(source, series_by_id[RETEST], series_by_id[MAIN], faults, insets), name=FIG4),
               FIG5: export(*fig5([series_by_id[n] for n in comparisons], [by_id[n] for n in comparisons]), name=FIG5)}
    write(output / "figure_qa.json", results)


if __name__ == "__main__":
    main()
