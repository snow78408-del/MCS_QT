"""Render the Chapter 3 offline preview from its immutable benchmark outputs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"pi": "PI", "fixed_mpc": "Fixed MPC", "adaptive_mpc": "Adaptive MPC",
          "online_mpc_no_gate": "Online MPC"}
COLORS = dict(zip(LABELS, ("#4A515A", "#9F654E", "#176C75", "#766AA0")))


def records(path: Path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            yield json.loads(line)


def events(arm, trace, target, epsilon):
    counts = {"noise": 0, "occluded": 0, "filament": 0}
    windows = arm.get("windows", [])
    for tx in arm.get("transactions", []):
        if not tx["ok"]:
            continue
        candidates = [w for w in windows if w["source_end_s"] <= tx["stop_started_s"]]
        if not candidates:
            continue
        entry = trace.get(candidates[-1]["window_index"], {})
        kind = entry.get("interference")
        if kind and (kind != "noise" or abs(entry["true_diameter_um"] - target) <= epsilon):
            counts[kind] += 1
    return counts


def render(directory: Path, qa_scripts: Path | None = None) -> None:
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    with (directory / "per_scenario.csv").open(encoding="utf-8") as handle:
        source_rows = list(csv.DictReader(handle))
    trajectories = list(records(directory / "trajectories.ndjson"))
    vision = [r for r in trajectories if r["family"] == "vision"]
    if not vision or not summary["offline_simulation"] or summary["hardware_operations"] != 0:
        raise ValueError("Expected a zero-hardware benchmark with vision scenarios")
    case = min(vision, key=lambda record: record["case"])
    trace = {row["window_index"]: row for row in case["plant_trace"]}
    target = case["protocol"]["target_diameter_um"]
    epsilon = case["protocol"]["tolerance_um"]
    results = case["result"]["arms"]

    mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 8, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .65, "legend.frameon": False})
    fig, (top, bottom) = plt.subplots(2, 2, figsize=(9, 6.7))
    ax, curve = top
    comparison, disturbance = bottom
    fig.subplots_adjust(left=.10, right=.96, bottom=.12, top=.88, wspace=.34, hspace=.45)
    fig.suptitle("Chapter 3  ·  Offline simulation", x=.10, ha="left", fontsize=15, y=.979)
    fig.text(.10, .926, f"{summary['scenarios']} scenarios · {len(summary['by_chip'])} archived optical curves · zero hardware operations")

    ax.axhspan(target - epsilon, target + epsilon, color="#D7EBE6", zorder=0)
    for start, finish in ((380, 400), (430, 460), (500, 520)):
        ax.axvspan(start, finish, color="#EBE9EC", zorder=0)
    q1 = np.asarray(case["curve_q1"])
    sizes = np.asarray(case["curve_diameter_um"])
    if not np.all(np.diff(q1) > 0):
        raise ValueError("Operating-point interpolation requires an increasing Q1 grid")
    curve.plot(q1, sizes, color="#7F8791", marker="o", markersize=3, linewidth=1)
    curve.axhspan(target - epsilon, target + epsilon, color="#D7EBE6", zorder=0)
    for name, label in LABELS.items():
        arm = results[name]
        rows = arm.get("windows", [])
        if not rows:
            continue
        t = [trace[row["window_index"]]["t_s"] for row in rows]
        y = [row["median_um"] if row["median_um"] is not None and row["coverage"] >= .90 else np.nan for row in rows]
        ax.plot(t, y, color=COLORS[name], linewidth=1.2, label=label)
        origin = rows[0]["source_start_s"]
        stops = [row["run_verified_s"] - origin for row in arm["transactions"] if row["ok"]]
        ax.scatter(stops, [0.025 + .034 * list(LABELS).index(name)] * len(stops), marker="|",
                   color=COLORS[name], s=27, transform=ax.get_xaxis_transform(), zorder=8)
        visits = [case["protocol"]["baseline_flow"]["q1_ul_min"]]
        visits.extend(tx["readback"]["q1_ul_min"] for tx in arm["transactions"] if tx["ok"])
        curve.plot(visits, np.interp(visits, q1, sizes), color=COLORS[name], linewidth=.8,
                   marker=".", markersize=5, alpha=.86)
    ax.set(xlabel="Time from control start (s)", ylabel="Conditional diameter (µm)")
    ax.set_title("a   Time course and confirmed restarts", loc="left", fontweight="bold")
    ax.legend(ncol=2, loc="best", fontsize=7)
    curve.set(xlabel="Oil flow Q1 (µL/min)", ylabel="Conditional diameter (µm)")
    curve.set_title("b   Operating points on the local curve", loc="left", fontweight="bold")

    comparison.set_title("c   All scenarios", loc="left", fontweight="bold")
    comparison.set_axis_off()
    table_rows = []
    for name, label in LABELS.items():
        row = summary["arms"][name]
        table_rows.append([label, f"{row['active_arrivals']}/{row['planned']}",
                           f"{row['restarts']:.2f}", f"{row['oil_ul']:.0f}", f"{row['hold_s']:.0f}"])
    table = comparison.table(cellText=table_rows,
                             colLabels=["Arm", "Held", "Restarts", "Oil (µL)", "Hold (s)"],
                             cellLoc="center", colWidths=[.29, .15, .2, .18, .18], bbox=(0, .20, 1, .67))
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#E4E7EA")
        cell.set_linewidth(.55)
        cell.set_facecolor("#F0F4F4" if row == 0 else "white")
        if row == 0:
            cell.set_text_props(fontweight="bold")
        elif col == 0:
            cell.set_text_props(color=COLORS[list(LABELS)[row - 1]], fontweight="bold")
    comparison.text(0, .065, "Means use recorded values; hold times use successful holds.",
                    fontsize=7, transform=comparison.transAxes)

    stats = {name: [0, 0, 0, 0, 0] for name in LABELS}
    for record in vision:
        mapping = {row["window_index"]: row for row in record["plant_trace"]}
        center = record["protocol"]["target_diameter_um"]
        band = record["protocol"]["tolerance_um"]
        for name, arm in record["result"]["arms"].items():
            counts = events(arm, mapping, center, band)
            for i, item in enumerate(("noise", "occluded", "filament")):
                stats[name][i] += counts[item]
            stats[name][3] += arm.get("watch_in_band_windows", 0)
            stats[name][4] += arm.get("watch_windows", 0)
    disturbance.set_title("d   Visual interference", loc="left", fontweight="bold")
    disturbance.set_axis_off()
    rows = [[LABELS[name], *values[:3], f"{values[3]}/{values[4]}"] for name, values in stats.items()]
    table = disturbance.table(cellText=rows, colLabels=["Arm", "Noise", "Occlusion", "Filament", "In band"],
                              cellLoc="center", colWidths=[.26, .15, .21, .18, .20], bbox=(0, .20, 1, .67))
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#E4E7EA")
        cell.set_linewidth(.55)
        cell.set_facecolor("#F0F4F4" if row == 0 else "white")
        if row == 0:
            cell.set_text_props(fontweight="bold")
        elif col == 0:
            cell.set_text_props(color=COLORS[list(LABELS)[row - 1]], fontweight="bold")
    disturbance.text(0, .065, "Confirmed restarts by disturbance; in-band post-hold windows.",
                     fontsize=7, transform=disturbance.transAxes)
    fig.text(.10, .043, f"Panels a–b show the first prespecified vision case. Panel c includes {len(source_rows)} planned arm runs.",
             fontsize=7)

    stem = directory / "fig3_offline_preview"
    if any(stem.with_suffix(f".{ext}").exists() for ext in ("png", "svg", "pdf")):
        raise FileExistsError("Refusing to overwrite existing Fig. 3 exports")
    if qa_scripts is not None:
        sys.path.insert(0, str(qa_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(fig, json_out=directory / "fig3_alignment.json", strict=True)
    fig.savefig(directory / "fig3_offline_preview.png", dpi=350)
    fig.savefig(directory / "fig3_offline_preview.svg")
    fig.savefig(directory / "fig3_offline_preview.pdf")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--qa-scripts", type=Path)
    args = parser.parse_args()
    render(args.directory, args.qa_scripts)


if __name__ == "__main__":
    main()
