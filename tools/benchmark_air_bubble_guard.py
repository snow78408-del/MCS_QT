"""Evaluate fixed raw-intensity features with entire droplet-chip groups held out."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.stats import rankdata

from backend.vision.rectified_roi import rectify_channel_frame
from tools.benchmark_chapter2_route1_dino import create_cohorts
from tools.offline_sprint_io import (
    ANALYSIS, CHIP_A, CHIP_B, DEFAULT_REGISTRY, ROOT, digest, grayscale, hashes, read, seal, write,
)
from tools.offline_sprint_vision import archived_stages

OUTPUT = ANALYSIS / "tier1_cleanup_and_live_bridge_20261208" / "air_bubble_auto_endcaps"
LEGACY_OUTPUT = ANALYSIS / "air_bubble_guard_eval_20261205"
STRESS = ANALYSIS / "regime_catalog_and_stress_20261205/stress_frames.json"
HISTORIC = ANALYSIS / "droplet_all_history_joint_20261127"
ANCHORS = ANALYSIS / "chapter2_raw_review_20261202/frozen_labels.json"
BOOTSTRAP = ANALYSIS / "chapter2_dino_neck_20261202/bootstrap_frozen_labels.json"
FEATURES = ("dark_rim_contrast_dn", "dark_rim_ratio", "center_transmission_ratio", "rim_gradient_ratio")
COMBINED = ("rim_plus_core", "rim_times_gradient")
# Approximate complete-object endcaps read on unboxed archived view strips.
# Keys are (oil stage label, index in the frozen 30-frame selection).
NEW_REFERENCES = {
    CHIP_A: {
        (30, 3): [(91, 166), (211, 288)], (30, 14): [(67, 140), (183, 260)],
        (40, 3): [(64, 138), (177, 247)], (40, 14): [(28, 100), (139, 209)],
        (50, 3): [(105, 178), (212, 279)], (50, 14): [(106, 177), (215, 283)],
        (60, 3): [(86, 153), (193, 261)], (60, 14): [(75, 139), (176, 243)],
        (70, 3): [(119, 181), (221, 284)], (70, 14): [(18, 79), (127, 191)],
    },
    CHIP_B: {
        (30, 3): [(33, 108), (175, 252), (300, 374)], (30, 14): [(59, 136), (184, 259)],
        (40, 3): [(59, 132), (178, 249), (300, 373)], (40, 14): [(107, 174), (228, 299)],
        (50, 3): [(80, 147), (202, 270)], (50, 14): [(139, 205), (252, 320)],
        (60, 3): [(123, 188), (223, 290)], (60, 14): [(107, 171), (219, 284)],
        (70, 3): [(73, 134), (187, 249)], (70, 14): [(133, 194), (239, 304)],
    },
}


def raw_optics(view: np.ndarray, interval: tuple[float, float] | list[float],
               excluded: list[tuple[float, float]]) -> dict | None:
    h, w = view.shape
    a, b = interval
    if not (0 < a < b < w - 1 and h >= 8 and b - a >= 12):
        return None
    data = view.astype(np.float32)
    y, x = np.ogrid[:h, :w]
    center_y = (h - 1.) / 2.
    radius = min(.33 * h, .35 * (b - a))
    axis = np.clip(x, a + radius, b - radius)
    dx, dy = x - axis, y - center_y
    distance = np.hypot(dx, dy)
    central_rows = np.abs(dy) <= .29 * h
    rim = (np.abs(distance - radius) <= max(1.35, .075 * h)) & central_rows
    core = (x > a + .27 * (b - a)) & (x < b - .27 * (b - a)) & (np.abs(dy) <= .16 * h)
    margin = max(14., .70 * h)
    left = (a - margin <= x) & (x <= a - 3.)
    right = (b + 3. <= x) & (x <= b + margin)
    oil = (left | right) & central_rows
    for u, v in excluded:
        oil &= ~((x >= u - 2.) & (x <= v + 2.))
    if min(int(rim.sum()), int(core.sum()), int(oil.sum())) < 24:
        return None
    gy, gx = np.gradient(data)
    radial = np.abs((gx * dx + gy * dy) / np.maximum(distance, 1.))
    background = float(np.median(data[oil]))
    if background <= 1.:
        return None
    background_gradients = np.hypot(gx, gy)[oil]
    oil_gradient = max(1., float(np.percentile(background_gradients, 75)))
    dark = background - float(np.percentile(data[rim], 15))
    transmission = float(np.percentile(data[core], 65)) / background
    return dict(dark_rim_contrast_dn=dark, dark_rim_ratio=dark / background,
                center_transmission_ratio=transmission,
                rim_gradient_ratio=float(np.percentile(radial[rim], 75)) / oil_gradient,
                oil_background_dn=background, oil_background_gradient_dn_per_px=oil_gradient,
                oil_pixels=int(oil.sum()), oil_left_pixels=int((oil & left).sum()), oil_right_pixels=int((oil & right).sum()))


def paired_air_candidates(left: list, right: list) -> list[dict]:
    """Keep every submission while mapping overlapping arms to one optical object."""
    def overlap(p, q):
        return max(0., min(p[1], q[1]) - max(p[0], q[0])) / (max(p[1], q[1]) - min(p[0], q[0]))

    possible = sorted(((overlap(a, b), i, j) for i, a in enumerate(left) for j, b in enumerate(right)),
                      reverse=True)
    used_left, used_right = set(), set()
    cases = []
    for score, i, j in possible:
        if score < .65 or i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        cases.append(dict(interval=((np.asarray(left[i]) + np.asarray(right[j])) / 2.).tolist(),
                          old=left[i], route1=right[j]))
    cases.extend(dict(interval=interval, old=interval, route1=None) for i, interval in enumerate(left) if i not in used_left)
    cases.extend(dict(interval=interval, old=None, route1=interval) for j, interval in enumerate(right) if j not in used_right)
    return sorted(cases, key=lambda item: item["interval"][0])


def sample_pool(*, legacy_hand_references=False, diagnostic=None) -> tuple[list[dict], dict[str, str]]:
    rows = []
    sources = hashes([STRESS, STRESS.with_name("manifest.json"), ANCHORS, BOOTSTRAP, HISTORIC / "known.json",
                      HISTORIC / "genuine_new_source/frozen_labels.json", DEFAULT_REGISTRY])

    def append(group: str, path: Path, view: np.ndarray, candidates: list[dict], label: str, excluded: list,
               basis: str, flow: int | None = None) -> None:
        sha = digest(path)
        sources[str(path)] = sha
        blocks = [item["interval"] for item in candidates] + list(excluded)
        for item in candidates:
            values = raw_optics(view, item["interval"], blocks)
            rows.append(dict(chip=group, label=label, source=str(path), source_sha256=sha,
                             q1_label=flow, localization_basis=basis, **item,
                             features=values, disposition="scored" if values else "insufficient_interior_or_local_oil"))

    air_rows = [row for row in read(STRESS) if row["case"]["stress_class"] == "air_1204"]
    if len(air_rows) != 30:
        raise ValueError("The frozen air set must preserve all 30 frames")
    for row in air_rows:
        case = row["case"]
        path = Path(case["source"])
        if digest(path) != case["source_sha256"]:
            raise ValueError("Air source changed")
        view = rectify_channel_frame(grayscale(path), case["measurement_walls"])
        detections = paired_air_candidates(row["old"]["intervals"], row["route1"]["intervals"])
        append("A", path, view, detections, "air", [], "operator-confirmed air stage; submitted candidate union", 30)
    if not legacy_hand_references:
        from backend.vision.default_recognition import load_yolo_bundle
        from tools.chip2_pancake_generation import native_caps
        from tools.offline_sprint_io import evenly_spaced
        from tools.tier1_blind_1204_unbiased import independent_walls

        model, components = load_yolo_bundle(Path(read(DEFAULT_REGISTRY)["bundle"]))
        sources.update(components)
    for chip in (CHIP_A, CHIP_B):
        for stage in archived_stages(chip, include_air=False):
            q1 = stage.q1_label
            if q1 not in (30,40,50,60,70):
                continue
            if not legacy_hand_references:
                fit_paths = [stage.frame_path(row) for row in evenly_spaced(list(stage.selected), 24)]
                fit_paths = [p for p in fit_paths if p not in {stage.frame_path(stage.selected[i]) for i in (3,14)}]
                try:
                    detected = independent_walls([grayscale(path) for path in fit_paths])
                except ValueError as exc:
                    if diagnostic is not None:
                        diagnostic.append(dict(chip=str(chip), flow=q1, reason=str(exc)))
                    continue
                sources.update(hashes(fit_paths))
            for index in (3,14):
                path = stage.frame_path(stage.selected[index])
                raw = grayscale(path)
                if legacy_hand_references:
                    native = stage.rectify(raw)
                    intervals = NEW_REFERENCES[chip][q1,index]
                    basis = "legacy hand-read approximate endcaps"
                else:
                    native = rectify_channel_frame(raw, detected["effective_walls"])
                    caps = [cap for interval in model.predict(native)["intervals"]
                            if (cap := native_caps(native, interval)) is not None]
                    intervals = [[edge["cuts"]["0.5"] for edge in cap["caps"]] for cap in caps]
                    basis = "automatic centered walls and native 50% gradient endcaps"
                    if not intervals and diagnostic is not None:
                        diagnostic.append(dict(chip=str(chip), flow=q1, frame=str(path), reason="no resolved endcap pair"))
                append("A" if chip == CHIP_A else "B", path, native, [dict(interval=iv) for iv in intervals],
                       "droplet", [], basis, q1)
                sources[str(stage.geometry_path)] = digest(stage.geometry_path)

    groups = create_cohorts(HISTORIC, ANCHORS, BOOTSTRAP)
    aliases = {f"private_chip_20261127_chapter4_new_0{i}": f"11-27-{i}" for i in (1, 2, 3)}
    aliases.update(private_chip_20261119_01="11-19", candidate_day_20261105="11-05")
    for group, (_, _, records) in groups.items():
        if group not in aliases:
            continue
        seen = set()
        for row in records:
            path = Path(row["source"])
            if row["source_sha256"] in seen or not len(row["references"]):
                continue
            seen.add(row["source_sha256"])
            if digest(path) != row["source_sha256"]:
                raise ValueError(f"Reference original changed: {path}")
            view = rectify_channel_frame(grayscale(path), row["walls"])
            if sha256(view.tobytes()).hexdigest() != row["view_sha256"]:
                raise ValueError("Raw linear rectification and frozen coordinate view disagree")
            masks = [*row["ignored_ranges"], *row["scoring_excluded_ranges"]]
            append(aliases[group], path, view, [dict(interval=iv) for iv in row["references"]],
                   "droplet", masks, row["reference_kind"], round(row["q1"]) if row.get("q1") else None)
    return rows, sources


def score_vector(features: dict) -> dict[str, float]:
    values = {name: features[name] for name in FEATURES}
    attenuation = values["dark_rim_ratio"]
    gradient = values["rim_gradient_ratio"]
    return dict(values, rim_plus_core=attenuation + (values["center_transmission_ratio"] - 1.),
                rim_times_gradient=max(0., attenuation) * gradient)


def auc(air: np.ndarray, drop: np.ndarray) -> float:
    ranks = rankdata(np.concatenate((air, drop)), method="average")
    return float((ranks[:len(air)].sum() - len(air) * (len(air) + 1) / 2.) / (len(air) * len(drop)))


def calibrate_threshold(negatives: np.ndarray, rate: float) -> float:
    """Bound false rejections on development negatives, keeping ties."""
    if not len(negatives) or not 0 <= rate < 1 or not np.isfinite(negatives).all():
        raise ValueError("Finite calibration negatives and a valid false-rejection limit are required")
    index = len(negatives) - int(np.floor(rate * len(negatives))) - 1
    return float(np.partition(negatives, index)[index])


def evaluate(rows: list[dict]) -> dict:
    scored = [row for row in rows if row["features"] is not None]
    air = [row for row in scored if row["label"] == "air"]
    controls = defaultdict(list)
    for row in scored:
        if row["label"] == "droplet":
            controls[row["chip"]].append(row)
    if len(controls) < 2 or not len(air) or len({r["chip"] for r in air}) != 1:
        raise ValueError("Distinct droplet chip groups and exactly one archived air chip are required")
    if {r["source_sha256"] for r in air} & {r["source_sha256"] for group in controls.values() for r in group}:
        raise ValueError("Air and droplet source sets overlap")
    results = {}
    for name in (*FEATURES, *COMBINED):
        positive_scores = np.array([score_vector(row["features"])[name] for row in air])
        by_chip = {chip: np.array([score_vector(row["features"])[name] for row in bank])
                   for chip, bank in controls.items()}
        negative_scores = np.concatenate(list(by_chip.values()))
        limits = {}
        for rate in (0., .01):
            folds = {}
            for chip, values in by_chip.items():
                calibration = np.concatenate([v for name, v in by_chip.items() if name != chip])
                threshold = calibrate_threshold(calibration, rate)
                errors = int(np.count_nonzero(values > threshold))
                folds[chip] = dict(threshold=threshold, calibration_count=len(calibration),
                                   false_reject=errors, n=len(values), rate=errors / len(values))
            # Calibrate the aired acquisition without any samples from that chip.
            air_calibration = np.concatenate([v for name, v in by_chip.items() if name != air[0]["chip"]])
            air_threshold = calibrate_threshold(air_calibration, rate)
            blocked = positive_scores > air_threshold
            control_errors = sum(fold["false_reject"] for fold in folds.values())
            crossfit = control_errors / len(negative_scores)
            oracle = calibrate_threshold(negative_scores, rate)
            limits[str(rate)] = dict(
                air_threshold_no_chip_overlap=air_threshold, air_blocked=int(blocked.sum()), air_scored=len(air),
                air_blocked_by_arm={arm: sum(bool(stop) for row, stop in zip(air, blocked, strict=True)
                                              if row.get(arm) is not None) for arm in ("old", "route1")},
                air_detection_rate=float(blocked.mean()),
                droplet_crossfit_false_reject=control_errors, droplet_scored=len(negative_scores),
                droplet_crossfit_false_rate=crossfit, per_chip_bound_met=all(fold["rate"] <= rate for fold in folds.values()),
                pooled_bound_met=crossfit <= rate, per_chip=folds,
                worst_chip=max(folds, key=lambda chip: folds[chip]["rate"]),
                descriptive_same_set_envelope=dict(threshold=oracle, air_blocked=int(np.count_nonzero(positive_scores > oracle)),
                                                   false_reject=int(np.count_nonzero(negative_scores > oracle)),
                                                   diagnostic_only=True),
            )
        roc = {chip: auc(positive_scores, v) for chip, v in by_chip.items()}
        results[name] = dict(auc=auc(positive_scores, negative_scores), mean_equal_chip_auc=float(np.mean(list(roc.values()))),
                             per_chip_auc=roc, worst_auc_chip=min(roc, key=roc.get), limits=limits)
    return dict(scores=results, acquisition_scope="one air chip and seven droplet chip groups; no claim of cross-chip "
                                                  "air generalization or deployment approval",
                raw_image_scope="native grayscale rectified by the frozen geometric transform, without intensity remapping",
                source_counts=dict(Counter((row["label"] + "/" + row["chip"]) for row in rows)),
                scored_counts=dict(Counter((row["label"] + "/" + row["chip"]) for row in scored)),
                excluded_counts=dict(Counter((row["label"] + "/" + row["chip"]) for row in rows
                                             if row["features"] is None)))


def plot(rows: list[dict], output: Path, audit_scripts: Path | None) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "font.size": 8, "pdf.fonttype": 42, "svg.fonttype": "none",
                         "axes.spines.right": False, "axes.spines.top": False})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.2))
    fig.subplots_adjust(left=.11, right=.98, bottom=.10, top=.80, wspace=.30, hspace=.44)
    groups = ("Air", "A", "B", "11-27-1", "11-27-2", "11-27-3", "11-19", "11-05")
    titles = ("Dark rim contrast (DN)", "Dark rim attenuation / oil", "Core transmission / oil",
              "Rim gradient / oil background")
    for axis, name, title, letter in zip(axes.ravel(), FEATURES, titles, "abcd", strict=True):
        values = [[r["features"][name] for r in rows if r["features"]
                   and ("Air" if r["label"] == "air" else r["chip"]) == group] for group in groups]
        axis.boxplot(values, widths=.48, showfliers=False, medianprops={"color": "#20232c"},
                     boxprops={"color": "#90949e"}, whiskerprops={"color": "#90949e"}, capprops={"color": "#90949e"})
        for index, group in enumerate(values, 1):
            color = "#c24b36" if index == 1 else "#3775a8"
            jitter = ((np.arange(len(group)) * .618034) % 1. - .5) * .26
            axis.scatter(index + jitter, group, s=7, color=color, alpha=.45,
                         edgecolors="none")
        axis.text(-.15, 1.06, letter, transform=axis.transAxes, fontsize=9, fontweight="bold")
        axis.set_title(title, loc="left", pad=6)
        axis.set_xticks(range(1, len(groups) + 1), ("Air", "A", "B", "27-1", "27-2", "27-3", "19", "05"))
        axis.yaxis.grid(alpha=.18, linewidth=.5)
    fig.text(.10, .955, "Air and intact droplets overlap in raw optical features", fontsize=13, weight="bold")
    fig.text(.10, .903, "One air acquisition and seven droplet chip groups", color="#505666")
    fig.text(.10, .868, "A and B were captured on Dec 4. Numeric labels show November day and chip.",
             color="#505666")
    fig.canvas.draw()
    if audit_scripts:
        sys.path.insert(0, str(audit_scripts))
        from audit_panel_alignment import require_matplotlib_panel_alignment

        require_matplotlib_panel_alignment(fig, json_out=output / "panel_alignment.json", strict=True)
    fig.savefig(output / "air_vs_droplet_features.png", dpi=600)
    fig.savefig(output / "air_vs_droplet_features.pdf")
    fig.savefig(output / "air_vs_droplet_features.svg")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel-audit-scripts", type=Path)
    parser.add_argument("--figure-revision", action="store_true")
    parser.add_argument("--legacy-hand-references", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.figure_revision:
        if not (LEGACY_OUTPUT / "manifest.json").is_file():
            raise FileNotFoundError("The sealed evaluation is required")
        destination = args.output
        destination.mkdir()
        data = LEGACY_OUTPUT / "candidate_features.json"
        plot(read(data), destination, args.panel_audit_scripts)
        seal(destination, code=[Path(__file__)], inputs=hashes([data, LEGACY_OUTPUT / "summary.json", LEGACY_OUTPUT / "manifest.json"]))
        return
    destination = args.output
    destination.mkdir()
    cv2.setNumThreads(1)
    from tools.offline_sprint_io import offline_models

    offline_models(destination)
    diagnostics = []
    rows, sources = sample_pool(legacy_hand_references=args.legacy_hand_references, diagnostic=diagnostics)
    summary = evaluate(rows)
    write(destination / "candidate_features.json", rows)
    write(destination / "summary.json", dict(summary, legacy_hand_references=args.legacy_hand_references,
                                               unresolved_automatic_cases=diagnostics))
    if args.panel_audit_scripts:
        plot(rows, destination, args.panel_audit_scripts)
    lines = ["# 空气泡未拉伸光学特征诊断", "",
             "使用原始 DN 和同帧油相归一化。阈值开发和真滴评分按整片分离；空气阈值训练排除 Chip A。",
             "空气正例来自单一芯片。描述性同集上界和留出误杀分开报告。", "",
             "| 指标 | 候选级 AUC | 0% 校准挡空气 | 0% 档盲测误杀 | 1% 校准挡空气 | 1% 档盲测误杀 |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, result in summary["scores"].items():
        values = [result["limits"][str(rate)] for rate in (0., .01)]
        cells = [f"{r['air_blocked']}/{r['air_scored']} | {r['droplet_crossfit_false_reject']}/{r['droplet_scored']}"
                 for r in values]
        lines.append(f"| {name} | {result['auc']:.3f} | {' | '.join(cells)} |")
    (destination / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    seal(destination, code=[Path(__file__), ROOT / "tools/offline_sprint_io.py", ROOT / "tools/offline_sprint_vision.py",
                       ROOT / "backend/vision/rectified_roi.py"], inputs=sources)


if __name__ == "__main__":
    main()
