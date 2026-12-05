"""Run the two-mode wall gate on fixed archived fault, survey and historical views."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from backend.vision.rectified_measurement import precheck_wall_centering
from tools.analyze_generation_observation_pair import generation_walls
from tools.measure_observation_free_spheres import steady_samples
from tools.offline_sprint_io import (
    ANALYSIS, CHIP_A, CHIP_B, EXPERIMENTS, GENERATION, ROOT, digest, evenly_spaced, grayscale,
    hashes, manifest_rows, png, read, seal, write,
)
from tools.offline_sprint_vision import archived_stages

OUTPUT = ANALYSIS / "wall_centering_hotfix_v2_20261205"
PREVIOUS = ANALYSIS / "wall_centering_replay_20261205/summary.json"
HISTORY = (
    *(("private_chip_20261127_chapter4_new_" + str(index).zfill(2), "capture_60_70", "q60") for index in (1, 2, 3)),
    ("private_chip_20261119_01", "capture_60_70", "Q1_60"),
    ("flow_scan_20261105_preparation", "G2_60_70_relocalized01", "S60"),
)


def overlay(frame: np.ndarray, diagnostic: dict) -> np.ndarray:
    image = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    height, width = frame.shape
    walls = diagnostic["original_walls"]

    def plot(lines: list[dict], color: tuple[int, int, int]) -> None:
        for wall in lines:
            a, b = [(round(wall[f"x{i}"] * width), round(wall[f"y{i}"] * height)) for i in (1, 2)]
            cv2.line(image, a, b, color, 1, cv2.LINE_AA)

    plot(walls, (0, 220, 255))
    suggestion = diagnostic.get("fitted_walls")
    if suggestion:
        plot(suggestion, (50, 230, 30))
    else:
        coarse = diagnostic.get("coarse_wall_shifts_px")
        if coarse:
            for line, dy in zip(sorted(walls, key=lambda item: (item["y1"] + item["y2"]) / 2), coarse, strict=True):
                plot([dict(line, y1=line["y1"] + dy / height, y2=line["y2"] + dy / height)], (70, 110, 250))
        start = max(min(wall["x1"], wall["x2"]) for wall in walls) * width
        end = min(max(wall["x1"], wall["x2"]) for wall in walls) * width
        x = np.linspace(start + .06 * (end - start), end - .06 * (end - start), 175).reshape(7, 25).mean(axis=1)
        peaks = diagnostic.get("wall_peak_diagnostics", {}).get("signed_edge_polarity_pair", [])
        for wall, side in zip(sorted(walls, key=lambda item: (item["y1"] + item["y2"]) / 2), peaks):
            yy = np.interp(x / width, [wall["x1"], wall["x2"]], [wall["y1"], wall["y2"]]) * height
            for point in side["peaks"]:
                i = point["segment"]
                color = (240, 200, 80) if point["segment_eligible"] else (160, 95, 215)
                cv2.circle(image, (round(x[i]), round(yy[i] + point["dy_px"])), 3, color, 1, cv2.LINE_AA)
    mode = diagnostic["wall_evidence_mode"] or "no rigid pair"
    label = f"{diagnostic['status']}   dy={diagnostic['dy_px']} px   {mode}"
    cv2.putText(image, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def check(paths: list[Path], walls: list[dict]) -> tuple[dict, np.ndarray]:
    images = [grayscale(path) for path in paths]
    return precheck_wall_centering(images, walls), np.median(images, axis=0).astype(np.uint8)


def main() -> None:
    output = OUTPUT
    output.mkdir()
    overlays = output / "overlays"
    overlays.mkdir()
    cv2.setNumThreads(1)
    results = []
    inputs = hashes([PREVIOUS, GENERATION / "frame_manifest.ndjson"])
    ordinary = []
    for chip, label in ((CHIP_A, "A"), (CHIP_B, "B")):
        for stage in archived_stages(chip, include_air=False):
            ordinary.append((f"{label}_{stage.q1_label}_{stage.phase}", stage.walls,
                             [stage.frame_path(r) for r in evenly_spaced(stage.tail, 9)]))
            inputs.update(hashes([stage.geometry_path, stage.capture / "frame_manifest.ndjson"]))
    ordinary.append(("fixed_50p51", generation_walls((540, 720)),
                     [GENERATION / row["image"] for row in evenly_spaced(steady_samples(GENERATION), 9)]))
    for chip, acquisition, phase in HISTORY:
        capture = EXPERIMENTS / chip / acquisition
        wall_file = capture / "registered_geometry.json"
        selection = [row for row in manifest_rows(capture) if row["phase"] == phase and 60 <= row["elapsed_s"]]
        ordinary.append((f"{chip}_{phase}", read(wall_file)["walls"],
                         [capture / row["image"] for row in evenly_spaced(selection, 9)]))
        inputs.update(hashes([wall_file, capture / "frame_manifest.ndjson"]))
    for name, walls, paths in ordinary:
        diagnostic, image = check(paths, walls)
        path = overlays / f"overlay_wall_{name}.png"
        png(path, overlay(image, diagnostic))
        inputs.update(hashes(paths))
        results.append(dict(stage=name, images=list(map(str, paths)), overlay=path.name, **diagnostic))

    faults = []
    for number, run in enumerate(read(PREVIOUS)["runs"]):
        acquisition = Path(run["source"])
        inputs.update(hashes([acquisition / "frame_manifest.ndjson", acquisition / "registered_geometry.json"]))
        run_rows = manifest_rows(acquisition)
        for phase, previous in run["checks"].items():
            walls = previous["diagnostic"]["original_walls"]
            paths = [acquisition / row["image"] for row in run_rows if row["phase"] == phase]
            stage = f"{'2103' if number == 0 else '2114'}_{phase}"
            representative, image = check(evenly_spaced(paths, 9), walls)
            png(overlays / f"overlay_wall_fault_{stage}.png", overlay(image, representative))
            windows = []
            # Bind every saved observation frame to one ordered replay block.
            for first in range(0, len(paths), 40):
                block = paths[first:first + 40]
                result, _ = check(block, walls)
                windows.append(dict(first_index=first, last_index=first + len(block) - 1,
                                    **{k: result[k] for k in ('status', 'feedback_allowed', 'dy_px', 'confidence',
                                                              'wall_evidence_mode', 'per_wall_shifts_px',
                                                              'delta_span_px', 'delta_span_fraction',
                                                              'wall_slope_deltas_px_per_px', 'inlier_segments',
                                                              'max_line_residuals_px') if k in result}))
            inputs.update({str(path): digest(path) for path in paths})
            faults.append(dict(stage=stage, frame_count=len(paths), windows=windows, diagnostic=representative,
                               blocks=len(windows), blocked=sum(not w["feedback_allowed"] for w in windows),
                               rigid_blocked=sum(w["status"] == "geometry_offset_unresolved"
                                                 and w["wall_evidence_mode"] in ("dark_trough_pair", "signed_edge_polarity_pair")
                                                 for w in windows),
                               frames_in_blocked_windows=sum(w["last_index"] - w["first_index"] + 1 for w in windows
                                                            if not w["feedback_allowed"])))
            print(stage, "blocked", faults[-1]["blocked"], "rigid", faults[-1]["rigid_blocked"], "total", len(windows),
                  flush=True)
    write(output / "summary.json", dict(normal_and_history=results, faults=faults,
                                        hardware_operations=0, physical_diameter_validated=False))
    lines = ["# 壁线稳健线性内点门禁验证", "",
             "黄色为登记壁线，绿色为内点拟合壁线，橙红为只用于阻断的粗估计，圆点为未形成刚性配对的局部峰。", "",
             "| 档位 | 状态 | dy px | 模式 | 置信度 | 放行 |", "|---|---|---:|---|---:|---|"]
    for row in results:
        lines.append(f"| {row['stage']} | {row['status']} | {row['dy_px']} | {row['wall_evidence_mode']} | "
                     f"{row['confidence']:.3f} | {row['feedback_allowed']} |")
    lines += ["", "故障覆盖为完整归档按 40 帧顺序分窗，末窗保留剩余帧。"]
    lines.extend(f"- {f['stage']}　阻断 {f['blocked']}/{f['blocks']} 窗，刚性阻断 {f['rigid_blocked']} 窗，"
                 f"覆盖 {f['frames_in_blocked_windows']}/{f['frame_count']} 帧，"
                 f"代表窗 {f['diagnostic']['wall_evidence_mode']}，dy {f['diagnostic']['dy_px']} px，"
                 f"置信度 {f['diagnostic']['confidence']:.3f}。"
                 for f in faults)
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    seal(output, code=[Path(__file__), ROOT / "tools/offline_sprint_io.py", ROOT / "tools/offline_sprint_vision.py",
                       ROOT / "backend/vision/rectified_measurement.py"], inputs=inputs)


if __name__ == "__main__":
    main()
