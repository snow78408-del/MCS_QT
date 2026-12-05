"""Render Fig. 2 from the Chapter 2 offline ablation source data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


COHORT = "archived_1127_blind_raw"
BLUE = "#205b88"
GREEN = "#167e78"
RED = "#a64536"
GRAY = "#626973"


def render(results: Path, alignment_tools: Path) -> None:
    sys.path.insert(0, str(alignment_tools))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    variance = json.loads((results / "axial_scatter_diagnostic.json").read_text(encoding="utf-8"))
    frames = [json.loads(line) for line in (results / "frames.ndjson").read_text(encoding="utf-8").splitlines()]
    chips = sorted(
        (key.rsplit("/", 1)[1], value) for key, value in summary["by_chip"].items() if key.startswith(COHORT + "/")
    )
    chip_labels = [f"Chip {key[-2:]}" for key, _ in chips]
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 7, "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.65, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(2, 2, figsize=(180 / 25.4, 122 / 25.4))
    fig.subplots_adjust(left=.10, right=.975, bottom=.11, top=.91, wspace=.34, hspace=.73)
    a, b, c, d = axes.flat
    for panel, title, ax in zip("abcd", (
        "Candidate localization across chips", "Endpoint refinement on the same droplets",
        "DINO gray-zone sensitivity", "Optical scatter at fixed flow",
    ), axes.flat, strict=True):
        ax.set_title(title, loc="left", pad=9)
        ax.text(-.17, 1.15, panel, transform=ax.transAxes, size=9, fontweight="bold", va="center")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e6e9", linewidth=.45)

    for arm, label, color, marker in (
        ("wide_yolo_without_dino", "YOLO ≥0.10", GREEN, "s"),
        ("yolo_candidate_entry", "YOLO ≥0.75", BLUE, "o"),
        ("cnn_candidate_entry", "CNN-only proposals", GRAY, "^"),
    ):
        recall = [100 * chip["arms"][arm]["recall"] for _, chip in chips]
        a.plot(chip_labels, recall, color=color, label=label, marker=marker, markersize=3.4, linewidth=1)
    a.set(ylim=(0, 128), yticks=[0, 25, 50, 75, 100], ylabel="Matched reference droplets (%)")
    a.legend(loc="upper left", ncol=2, fontsize=6.2, handlelength=1.3, columnspacing=1.0, borderaxespad=.15)

    all_deltas = []
    for i, (name, _) in enumerate(chips):
        pairs = [p for f in frames if f["cohort"] == COHORT and f["group"] == name for p in f["endpoint"]]
        delta = np.array([
            100 * (abs(np.ptp(p["anchor"]) - np.ptp(p["reference"]))
                   - abs(np.ptp(p["installed_mlp"]) - np.ptp(p["reference"]))) / np.ptp(p["reference"])
            for p in pairs
        ])
        all_deltas.extend(delta)
        order = np.argsort(delta, kind="stable")
        offsets = np.zeros(len(delta))
        offsets[order] = np.tile([-.10, 0, .10], (len(delta) + 2) // 3)[:len(delta)]
        b.scatter(np.full(len(delta), i) + offsets, delta, s=10, color=BLUE, alpha=.55, linewidths=0)
        b.plot([i - .23, i + .23], [np.median(delta)] * 2, color="#142c40", linewidth=1.5)
    b.axhline(0, color=GRAY, linestyle="--", linewidth=.65)
    b.set(xticks=range(len(chips)), xticklabels=chip_labels,
          ylabel="Reduction in absolute length error (pp)",
          ylim=(min(all_deltas) - 1.5, max(all_deltas) + 1.5))

    pilot = summary["cohorts"][COHORT]
    grid = pilot["retrospective_dino_score_sensitivity"]
    for key, label, color, marker in (
        ("complete", "Complete", BLUE, "o"), ("roi_truncated", "ROI-cropped", RED, "s"),
    ):
        count = pilot["dino_candidates"][key]["gray"]
        c.plot([r["threshold"] for r in grid], [r["passed_by_label"][key] for r in grid],
               color=color, label=f"{label} (n={count})", marker=marker, markersize=3.4, linewidth=1)
    c.set(xlabel="Minimum of phase and extent scores", ylabel="Gray-zone candidates retained",
          xticks=[0, .2, .4, .6, .8, 1], xlim=(-.035, 1.02), ylim=(-1.5, 46))
    c.legend(loc="upper right", fontsize=6.5, borderaxespad=.2)

    times = [r["time_s"] for r in variance["samples"]]
    d.plot(times, [r["manual"] for r in variance["samples"]], color=GRAY, marker="o", markersize=2.6,
           linewidth=.8, label="Operator reference")
    d.plot(times, [r["automatic"] for r in variance["samples"]], color=BLUE, marker="s", markersize=2.2,
           linewidth=.8, label="Automatic")
    d.set(xlabel="Time within 40/20 µL/min stage (s)", ylabel="Mean axial length (px)")
    d.legend(loc="upper left", fontsize=6.3, ncol=2, handlelength=1.1, columnspacing=.8, borderaxespad=.25)
    d.set_ylim(top=d.get_ylim()[1] + .12 * np.ptp(d.get_ylim()))

    stem = results / "fig2_recognition"
    require_matplotlib_panel_alignment(fig, json_out=stem.with_suffix(".alignment.json"),
                                       panel_ids=list("abcd"), strict=True)
    for suffix in (".pdf", ".svg", ".png", ".tiff"):
        fig.savefig(stem.with_suffix(suffix), dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--alignment-tools", type=Path, required=True)
    arguments = parser.parse_args()
    render(arguments.results, arguments.alignment_tools)
