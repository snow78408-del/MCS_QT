"""Render and audit the final IEEE Tier 1 architecture and AB/BA figures."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from tools.build_tier1_paper_final_bundle_20261212 import (
    CLOSEOUT, DAY11, GROUPS, METROLOGY, OUTPUT, SIM, STAGES, arm_name, digest, inventory,
    output_path, read, registry_digest, write,
)
from tools.control_tier1_sim_figures import COLORS
from tools.tier1_live_figures_20261210 import FIG4, checked_json, panel, plot_diameter, plot_flow, plot_reference

WIDTH = 7.25
FIG1_NEW = "fig1_system_architecture_and_control_loop"
FIG5_NEW = "fig5_cross_chip_abba_live_comparison"
AUDIT = Path.home() / ".codex/skills/nature-figure/scripts"
ARMS = ("discrete_pi", "proposed", "standard_mpc")
ARM_COLOR = dict(zip(ARMS, (COLORS[1], COLORS[2], COLORS[0]), strict=True))
ARM_STYLE = dict(zip(ARMS, ("-.", "-", "--"), strict=True))
GROUP_COLOR = (COLORS[0], COLORS[3], COLORS[2])
INK = "#233345"
RULE = "#c5cfd7"
IMAGE = DAY11 / "chip5_session_01_full_straight_wall_frame.png"
WALLS = DAY11 / "chip5_session_01_full_straight_walls.json"
CROP = (65, 275, 510, 356)
PUMP_LABELS = ("Dispatch", "Stop", "Write", "Prestart", "Restart")
PUMP_COLORS = ("#9faab8", "#536b83", "#497e8c", "#b0bac2", "#246582")


def plain(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    ax.set_frame_on(False)


def label(ax, x, y, text, **kwargs):
    ax.text(x, y, text, ha=kwargs.pop("ha", "center"), va=kwargs.pop("va", "center"),
            color=kwargs.pop("color", INK), fontsize=kwargs.pop("fontsize", 7.2), **kwargs)


def box(ax, x, y, w, h, text, *, featured=False):
    ax.add_patch(Rectangle((x, y), w, h, facecolor="#e7f0f4" if featured else "#f4f6f8",
                           edgecolor="#5d8795" if featured else RULE, lw=.65))
    label(ax, x + w / 2, y + h / 2, text)


def arrow(ax, a, b, **kwargs):
    style = dict(arrowstyle="-|>", mutation_scale=6.8, color="#597382", lw=.8)
    style.update(kwargs)
    ax.add_patch(FancyArrowPatch(a, b, shrinkA=0, shrinkB=0, **style))


def architecture(master):
    fig = plt.figure(figsize=(7.25, 4.05))
    grid = fig.add_gridspec(3, 1, left=.068, right=.97, top=.925, bottom=.07, hspace=.55,
                            height_ratios=(1.14, 1.06, .76))
    axes = [fig.add_subplot(grid[i]) for i in range(3)]
    for ax in axes:
        plain(ax)
    a, b, c = axes
    panel(a, "a", "Generation-zone imaging and fault-tolerant visual observer")
    panel(b, "b", "Prior-guided joint observer and restart-aware sparse MPC")
    panel(c, "c", "Quantized stop–start actuation and timing budget")

    wall = read(WALLS)
    if digest(IMAGE) != wall["representative_frame_sha256"]:
        raise ValueError("Microscopy source differs from its registered wall receipt")
    with Image.open(IMAGE) as original:
        channel = np.asarray(original.convert("L").crop(CROP))
    optical_scale = master["in_chip_calibration_review"]["scale_um_per_px"]
    image = a.inset_axes([.000, .31, .240, .52])
    image.imshow(channel, cmap="gray", vmin=float(np.percentile(channel, 1)),
                 vmax=float(np.percentile(channel, 99)), interpolation="nearest")
    image.axis("off")
    image.plot([385 - 50. / optical_scale, 385], [66, 66], color="white", lw=1.45, solid_capstyle="butt")
    label(a, .12, .94, "Hikrobot bright-field camera", fontsize=7.)
    label(a, .12, .16, "50 × 50 µm chip   •   bar 50 µm", fontsize=6.8)
    a_boxes = [
        (.270, .145, "Static alignment\nor wall centering"),
        (.440, .159, "YOLO + CNN\nPlug and inlet-neck\nisolation"),
        (.623, .169, "4-class supervision\nOcclusion, jetting,\nhalf-drop, artifact"),
        (.816, .184, "80 µs motion deblur\nVolume-equivalent\nsphere estimate"),
    ]
    for i, (x, w, title) in enumerate(a_boxes):
        box(a, x, .28, w, .57, title, featured=i > 0)
        arrow(a, ((a_boxes[i - 1][0] + a_boxes[i - 1][1]) if i else .242, .56), (x, .56))
    label(a, 1, .08, "Size and validity → observer (b)", ha="right", fontsize=6.8)

    prior = next(r["observer"]["prior_slope_um"] for r in master["formal_runs"] if r["observer"]["prior_slope_um"])
    b_boxes = [
        (.000, .186, f"Cross-chip prior\nInitial slope {prior:.2f} µm"),
        (.205, .182, "Online joint observer\nBias b and slope g"),
        (.423, .169, "Two-stage restart\nresidual R(t)"),
        (.626, .166, "TargetAuthority\ndomain guard"),
        (.823, .177, "TS grid E(q)\nQ1 > Q2"),
    ]
    for x, w, title in b_boxes:
        box(b, x, .61, w, .38, title)
    arrow(b, (.186, .80), (.205, .80))
    box(b, .205, .035, .795, .32, "Sparse MPC · tracking, transaction cost λ(tx), and oil cost λ(oil)", featured=True)
    for x, w, _ in b_boxes[1:]:
        arrow(b, (x + w / 2, .60), (x + w / 2, .36))
    label(b, 1, -.13, "Quantized command → TS pumps (c)", ha="right", fontsize=6.8)

    metrics = master["aggregate"]
    fixed = metrics["by_view_capture_to_recognition_ms"]["fixed view"]
    solve = metrics["control_timing"]["controller_solve_ms"]
    pump = metrics["pump_stop_to_verified_ms"]
    window = metrics["control_timing"]["sample_window_s"]
    budget = [
        ("Capture → recognition", f"P50 {fixed['p50'][0]:.0f}–{fixed['p50'][1]:.0f} ms\n"
                                 f"P95 {fixed['p95'][0]:.0f}–{fixed['p95'][1]:.0f} ms"),
        ("Controller solve", f"{solve['p50']:.2f}/{solve['p95']:.2f} ms"),
        ("TS stop to verified run", f"{pump['p50']/1000:.3f}/{pump['p95']/1000:.3f} s"),
        ("Observation window", f"{window['p50']:.3f}/{window['p95']:.3f} s"),
        ("Dead time", f"{metrics['dead_time_s']:.0f} s minimum"),
    ]
    for i, (name, value) in enumerate(budget):
        x = i * .206
        box(c, x, .31, .176, .64, f"{name}\n{value}", featured=i == 2)
    label(c, 0, .095, "Oil and water pumps → generation chip → camera (a)", ha="left", fontsize=6.8)
    label(c, 1, .095, "Verified flow readback → observer (b)", ha="right", fontsize=6.8)
    label(c, 1, 1.12, "Fixed-view vision • pairs are P50/P95", ha="right", fontsize=6.8)
    return fig, axes


def trace_series(run):
    return dict(windows=[dict(start_s=r["time_s"], end_s=r["end_s"], epoch=r["epoch"],
                              diameter_um=r["estimated_diameter_um"]) for r in run["trace"]],
                transitions=[dict(time_s=r["elapsed_s"] + r["observation_start_to_verified_run_ms"] / 1000.,
                                  q1_ul_min=r["readback"]["q1_ul_min"]) for r in run["transactions"]],
                schedule=run["schedule"], end_s=run["end_s"], initial_q1=run["initial_flow"]["q1_ul_min"])


def diameter_pair(ax, bx, cohort, letters, subtitle):
    limit = max(r["end_s"] for r in cohort)
    plot_reference(ax, cohort[0]["schedule"], limit)
    for run in cohort:
        arm = run["arm"]
        trace = trace_series(run)
        plot_diameter(ax, trace, color=ARM_COLOR[arm], line=ARM_STYLE[arm])
        plot_flow(bx, trace, color=ARM_COLOR[arm], line=ARM_STYLE[arm], filled=arm != "discrete_pi")
    panel(ax, letters[0], subtitle)
    panel(bx, letters[1], "Verified oil-flow commands")
    ax.set(ylim=(56., 69.4), yticks=[57, 61, 65, 69])
    bx.set(ylim=(28, 63), yticks=[30, 40, 50, 60], xlabel="Elapsed control time (s)")
    for sub in (ax, bx):
        sub.set(xlim=(-3, 252), xticks=[0, 60, 120, 180, 240])
        sub.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelbottom=False)


def counts_panel(ax, master):
    panel(ax, "e", "Verified restarts")
    x = np.arange(3)
    names = ("proposed", "standard_mpc", "discrete_pi")
    for i, arm in enumerate(names):
        values = master["arm_restarts_by_cohort"][arm]
        bars = ax.bar(x + (i - 1) * .24, values, .20, color=ARM_COLOR[arm], linewidth=0)
        ax.bar_label(bars, padding=1.5, fontsize=6.8, color=INK)
    ax.set(xticks=x, xticklabels=["P2", "P3-S1", "P3-S2"], ylim=(0, 6.35), yticks=(0, 2, 4, 6))
    first = next(r["stages"][0] for r in master["formal_runs"]
                 if r["chip_session"] == GROUPS[0] and r["arm"] == "discrete_pi")
    totals = master["arm_restarts_by_cohort"]
    ax.text(0, 1.18, "Total  " + " · ".join(f"{name} {sum(totals[arm])}"
            for arm, name in zip(names, ("Proposed", "Std", "PI"), strict=True)),
            transform=ax.transAxes, fontsize=6.6, va="bottom", ha="left", color=INK)
    ax.text(.56, .90, f"P2 PI step 1\n{first['in_band_windows']}/{first['recorded_windows']} in band",
            transform=ax.transAxes, fontsize=6.7,
            va="top", ha="left", color=INK)


def observer_panel(ax, master):
    panel(ax, "f", "Joint observer slope")
    for group, color in zip(GROUPS, GROUP_COLOR, strict=True):
        for run in master["formal_runs"]:
            o = run["observer"]
            if run["chip_session"] != group or not o["updates"]:
                continue
            ax.plot([0, *(u["elapsed_s"] for u in o["updates"])],
                    [o["prior_slope_um"], *(u["slope_um"] for u in o["updates"])], color=color,
                    lw=1.0, ls=ARM_STYLE[run["arm"]], alpha=.97)
    ax.set(xlim=(-6, 245), xticks=[0, 60, 120, 180, 240], ylim=(-20.3, -8), yticks=[-20, -16, -12, -8],
           xlabel="Elapsed control time (s)", ylabel="Slope (µm)")
    ax.legend([Line2D([], [], color=color, lw=1.1) for color in GROUP_COLOR], ["P2", "P3-S1", "P3-S2"],
              loc="lower center", bbox_to_anchor=(.5, 1.17), ncol=3, columnspacing=.75,
              fontsize=6.6, handlelength=1.1, borderaxespad=0, handletextpad=.3)


def latency_panel(ax, aggregate):
    panel(ax, "g", "Vision and pump timing")
    plain(ax)
    timing = aggregate["by_view_capture_to_recognition_ms"]
    label(ax, .0, .92, "Capture → recognition P95", ha="left", fontsize=7.)
    for view, y, color, name in [("dynamic wall check", .77, COLORS[0], "Dynamic"),
                                 ("fixed view", .63, COLORS[2], "Fixed")]:
        low, high = timing[view]["p95"]
        label(ax, 0., y, f"{name}   {low:.0f}–{high:.0f} ms", ha="left", fontsize=6.9)
        ax.plot([.53 + .45 * low / 510, .53 + .45 * high / 510], [y, y], color=color,
                marker="|", ms=5, lw=1.35, solid_capstyle="butt")
    pump = aggregate["pump_stages_ms"]
    phase_ms = [pump[key]["p50"] for key in STAGES]
    stop_p50 = aggregate["pump_stop_to_verified_ms"]["p50"]/1000.
    total = aggregate["pump_dispatch_to_verified_ms"]["p50"]/1000.
    label(ax, 0., .44, f"Pump P50    {stop_p50:.2f} s from stop", ha="left", fontsize=6.9)
    x = .0
    for duration, color in zip(phase_ms, PUMP_COLORS, strict=True):
        dx = .98 * duration / sum(phase_ms)
        ax.add_patch(Rectangle((x, .297), dx, .069, color=color, linewidth=0))
        x += dx
    label(ax, .0, .195, f"{total:.2f} s with dispatch", ha="left", fontsize=6.8)
    label(ax, .0, .065, "Dispatch · Stop · Write · Prestart · Restart", ha="left", fontsize=6.6)


def comparisons(master):
    fig = plt.figure(figsize=(7.25, 6.42))
    top = fig.add_gridspec(2, 2, left=.11, right=.975, top=.842, bottom=.425, wspace=.25, hspace=.37,
                           height_ratios=(1.14, 1.))
    bottom = fig.add_gridspec(1, 3, left=.11, right=.975, top=.304, bottom=.081, wspace=.46)
    a, b, c, d = [fig.add_subplot(top[i, j]) for i, j in ((0, 0), (1, 0), (0, 1), (1, 1))]
    e, f, g = [fig.add_subplot(bottom[0, j]) for j in range(3)]
    for group, axes, letters in [(GROUPS[0], (a, b), "ab"), (GROUPS[2], (c, d), "cd")]:
        cohort = [r for r in master["formal_runs"] if r["chip_session"] == group]
        title = "Physical Chip 2  ·  12-10" if group == GROUPS[0] else "Physical Chip 3, Session 2  ·  12-11"
        diameter_pair(*axes, cohort, letters, title)
        targets = " → ".join(f"{value:.1f}" for _, value in cohort[0]["schedule"])
        summary = " → ".join(arm_name(r["arm"]) for r in cohort) + f"    |    {targets} µm"
        axes[0].text(0, 1.18, summary, transform=axes[0].transAxes, va="bottom", fontsize=7.2, color=INK)
    a.set_ylabel("Estimated equivalent\ndiameter (µm)")
    b.set_ylabel("Oil flow Q1 (µL/min)")
    handles = [Line2D([], [], color=ARM_COLOR[arm], ls=ARM_STYLE[arm], lw=1.2, label=arm_name(arm))
               for arm in ("discrete_pi", "proposed", "standard_mpc")]
    handles.extend([Patch(facecolor="#EDF0F2", edgecolor="none", label="Reference ±1 µm"),
                    Line2D([], [], marker="^", ls="none", color=INK, markersize=4, label="Verified restart")])
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.53, .99),
               ncol=5, fontsize=7.2, handlelength=1.5, columnspacing=1.6)
    fig.text(.545, .017, "Physical Chip 3 Session 2 used one oil syringe without refilling.",
             ha="center", va="center", fontsize=6.8, color=INK)
    counts_panel(e, master)
    observer_panel(f, master)
    latency_panel(g, master["aggregate"])
    return fig, [a, b, c, d, e, f, g]


def export_figure(fig, axes, output, name, audit):
    from audit_panel_alignment import require_matplotlib_panel_alignment

    base = output / name
    alignment = require_matplotlib_panel_alignment(fig, axes=axes, json_out=base.with_suffix(".alignment.json"),
                                                  require_panel_labels=True, strict=True)
    pdf = base.with_suffix(".pdf")
    svg = base.with_suffix(".svg")
    png = base.with_suffix(".png")
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(svg, metadata={"Date": None})
    svg_text = svg.read_text(encoding="utf-8")
    # Keep the SVG self-contained and express text in viewBox user units. The
    # Matplotlib viewBox is in points, with one user unit per physical point.
    svg_text = re.sub(r"<!DOCTYPE svg PUBLIC[^>]+>\n", "", svg_text, count=1)
    svg_text = re.sub(r' transform="rotate\(-?0 [^"]+\)"', "", svg_text)
    svg_text = re.sub(r'(<(?:text|tspan)\b[^>]*?)style="([^"]*?)font-size:\s*([\d.]+)px;\s*([^"]*)"',
                      r'\1font-size="\3" style="\2\4"', svg_text)
    svg.write_text(svg_text, encoding="utf-8", newline="\n")
    fig.savefig(png, dpi=600)
    fig.savefig(base.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    text_audit = checked_json([sys.executable, str(audit / "audit_pdf_text.py"), str(pdf), "--min-pt", "6", "--json"],
                              base.with_suffix(".text.json"))
    collision = checked_json([sys.executable, str(audit / "audit_figure_collisions.py"), str(pdf), "--strict", "--json"],
                             base.with_suffix(".collisions.json"))
    if name == FIG1_NEW:
        checked_json([sys.executable, str(audit / "audit_svg_schematic.py"), str(svg), "--min-pt", "6",
                      "--max-pt", "9", "--max-width-mm", str(WIDTH * 25.4 + .1), "--json"],
                     base.with_suffix(".schematic.json"))
    with Image.open(png) as image:
        raster_ok = (image.width == round(WIDTH * 600) and
                     all(abs(value - 600) < .01 for value in image.info["dpi"]))
        pixels = image.size
    if not raster_ok or text_audit["minimum_found_pt"] is None or text_audit["warnings"]:
        raise ValueError(f"Export DPI or typography audit failed for {name}")
    plt.close(fig)
    return dict(failures=alignment["summary"]["fail"] + collision["summary"]["fail"]
                        + text_audit["below_minimum_count"],
                warnings=alignment["summary"]["warn"] + collision["summary"]["warn"] + len(text_audit["warnings"]),
                alignment=alignment["summary"], collisions=collision["summary"],
                min_pdf_font_pt=text_audit["minimum_found_pt"], width_in=WIDTH, png_dpi=600, png_pixels=pixels)


def make_figures(output, master, audit):
    output.mkdir(exist_ok=True)
    fig_dir = output / "figures"
    fig_dir.mkdir(exist_ok=True)
    sys.path.insert(0, str(audit))
    font_manager.findfont("Arial", fallback_to_default=False)
    matplotlib.rcParams.update({"font.family": "Arial", "font.size": 7.3, "axes.spines.top": False,
                                "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none",
                                "svg.hashsalt": "tier1-paper-final-20261212", "figure.facecolor": "white",
                                "axes.linewidth": .65, "xtick.labelsize": 6.7, "ytick.labelsize": 6.7,
                                "legend.frameon": False, "axes.unicode_minus": True})
    checked_json([sys.executable, str(audit / "validate_figure.py"), __file__, "--backend", "python", "--json", "--strict"],
                 fig_dir / "source_preflight.json")
    results = {name: export_figure(*renderer(master), fig_dir, name, audit)
               for name, renderer in ((FIG1_NEW, architecture), (FIG5_NEW, comparisons))}
    indices = [
        {"fig": 1, "stem": FIG1_NEW, "source": "generated", "paths": [FIG1_NEW + ext for ext in (".png", ".svg", ".pdf")]},
        {"fig": 2, "source": "read-only pointer",
         "paths": [str(METROLOGY / f"chip2_pancake_metrology_figure.{ext}") for ext in ("png", "svg", "pdf")],
         "t3_blind_signed_error_um": master["blind_m2_signed_error_um"]},
        {"fig": 3, "source": "read-only pointers, v3_fixed simulation panels A/B/D",
         "paths": [str(SIM / f"scenario_{panel}.{ext}") for panel in "ABD" for ext in ("png", "svg")]},
        {"fig": 4, "source": "read-only pointer",
         "paths": [str(CLOSEOUT / "figures" / f"{FIG4}.{ext}") for ext in ("png", "svg", "pdf")]},
        {"fig": 5, "stem": FIG5_NEW, "source": "generated", "paths": [FIG5_NEW + ext for ext in (".png", ".svg", ".pdf")]},
    ]
    paths = [Path(p) for row in indices for p in row["paths"] if Path(p).is_absolute()]
    paths.extend([IMAGE, WALLS, *[audit / name for name in ("audit_panel_alignment.py", "audit_pdf_text.py",
                                                            "audit_figure_collisions.py", "audit_svg_schematic.py",
                                                            "validate_figure.py")]])
    write(fig_dir / "figure_manifest.json", dict(figures=indices, read_only_sources={str(p): digest(p) for p in paths},
          microscope_inset=dict(crop_xyxy=CROP, scale_um_per_px=master["in_chip_calibration_review"]["scale_um_per_px"],
                                scale_bar_um=50, display="native grayscale with linear contrast"),
          figure5_scope="P2 and P3-S2 are distinct physical chips and reverse order. Targets and baseline admission "
                        "differ. P3-S1 and P3-S2 share one physical chip. Missing measurements are gaps. "
                        "Panel g uses full-control P95 ranges and marginal phase P50s. "
                        "Physical diameter validation remains false."))
    write(fig_dir / "figure_qa.json", dict(figures=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--audit-scripts", type=Path, default=AUDIT)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    output = output_path(args.output)
    registry_digest()
    if (output / "manifest.json").exists():
        parser.error("The dedicated submission bundle is sealed")
    master = read(output / "live_three_chip_master_summary.json")
    if args.self_check:
        with TemporaryDirectory(dir=output, prefix=".figure-rebuild-") as temp:
            build = Path(temp)
            make_figures(build, master, args.audit_scripts.resolve())
            a = inventory(build / "figures")
            b = inventory(output / "figures")
            mismatches = [file for file in a if a[file] != b.get(file) and not file.endswith(".json")]
            if mismatches:
                raise ValueError(f"Non-reproducible figure exports: {mismatches}")
            write(output / "figure_reproducibility.json", dict(byte_identical=True,
                  exports=[file for file in a if not file.endswith(".json")],
                  checked_qa=read(build / "figures/figure_qa.json")))
    else:
        if (output / "figures/figure_manifest.json").exists():
            parser.error("Use a new analysis subdirectory to rebuild the figures")
        make_figures(output, master, args.audit_scripts.resolve())
    registry_digest()


if __name__ == "__main__":
    main()
