"""Measure suspended bright-field spheres with reviewed wall and fit overlays."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from tools.offline_sprint_io import (
    ANALYSIS, OBSERVATION, SCALE_FILE, evenly_spaced, grayscale, hashes, manifest_rows, png, read, scale, seal, write,
)


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    radius: float
    residual_px: float
    supported_angles: int
    status: str


def steady_samples(capture: Path, start: float = 60., stop: float = 180., interval: float = 2.) -> list[dict]:
    rows = [row for row in manifest_rows(capture) if start <= row["elapsed_s"] < stop]
    times = np.array([row["elapsed_s"] for row in rows])
    if not len(times) or interval <= 0:
        raise ValueError("A nonempty steady interval and positive sampling interval are required")
    indices = np.searchsorted(times, np.arange(start, stop, interval))
    return [rows[index] for index in sorted(set(indices)) if index < len(rows)]


def parallel_inner_walls(
    median: np.ndarray, *, span_hint: float, x_bounds: tuple[int, int], span_fraction: float = .20,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Find a supported linear edge pair over a straight part of the median image."""
    h, _ = median.shape
    left, right = x_bounds
    if right - left < 60 or not 0 < span_hint < h:
        raise ValueError("Straight wall search needs a valid width hint and longitudinal extent")
    x = np.linspace(left + 5, right - 6, 48).astype(int)
    smooth = cv2.GaussianBlur(median.astype(np.float32), (7, 7), 1.15)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    y = np.arange(h)
    best = None
    for slope in np.linspace(-.12, .12, 121):
        yy = np.rint(y[:, None] + slope * (x - x.mean())).astype(int)
        edge = dy[np.clip(yy, 0, h - 1), x]
        support = np.maximum(np.median(edge, axis=1), -np.median(edge, axis=1))
        support[:18] = support[-18:] = 0
        for span in range(round(span_hint * (1 - span_fraction)), round(span_hint * (1 + span_fraction)) + 1):
            scores = np.minimum(support[:-span], support[span:]) - .035 * abs(span - span_hint)
            upper = int(np.argmax(scores))
            score = float(scores[upper])
            if best is None or score > best[0]:
                best = score, slope, upper, span
    if best is None or best[0] < 1.:
        raise ValueError("No supported parallel wall pair found; provide reviewed ROI")
    _, slope, upper, span = best
    x0 = x.mean()
    lines = np.array([[left, upper + slope * (left - x0)], [right, upper + slope * (right - x0)]])
    return lines, lines + [0, span], float(span / math.hypot(1., slope))


def observation_roi(frames: list[np.ndarray], width_hint_px: float, override: dict | None = None) -> tuple[np.ndarray, dict]:
    h, w = frames[0].shape
    if override is not None:
        roi = np.asarray(override["polygon_px"], np.float32)
        if (roi.ndim != 2 or roi.shape[1] != 2 or len(roi) < 3 or not np.isfinite(roi).all()
                or (roi < 0).any() or (roi >= [w, h]).any() or cv2.contourArea(roi) <= 0):
            raise ValueError("ROI override requires an in-frame polygon with positive area")
        return roi, dict(method="explicit_polygon_override")
    left, right = 2, round(.89 * w)
    median = np.median(frames, axis=0).astype(np.uint8)
    upper, lower, span = parallel_inner_walls(median, span_hint=width_hint_px, x_bounds=(left, right))
    roi = np.asarray([upper[0], upper[1], lower[1], lower[0]], np.float32)
    return roi, dict(method="median_parallel_edge_support", upper_wall_px=upper.tolist(),
                     lower_wall_px=lower.tolist(), straight_wall_span_px=span)


def radial_fit(gradient: np.ndarray, proposal: tuple[float, float, float], polygon: np.ndarray,
               *, signed_gradient: tuple[np.ndarray, np.ndarray] | None = None) -> Circle:
    """Find subpixel gradient peaks and fit their radial distances robustly."""
    x, y, radius = proposal
    angle = np.arange(64) * (2 * np.pi / 64)
    direction = np.column_stack((np.cos(angle), np.sin(angle)))
    radii = radius + np.arange(-4, 4.01, .5)
    xy = np.array([x, y]) + direction[:, None] * radii[None, :, None]
    xmap, ymap = (xy[:, :, axis].astype(np.float32) for axis in (0, 1))

    def sample(field: np.ndarray) -> np.ndarray:
        return cv2.remap(field, xmap, ymap, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    if signed_gradient is None:
        profile = sample(gradient)
    else:
        gx, gy = signed_gradient
        radial = sample(gx) * direction[:, :1] + sample(gy) * direction[:, 1:]
        profile = -radial * np.sign(direction[:, 1:])
    peak = np.argmax(profile[:, 1:-1], axis=1) + 1
    indices = np.arange(len(angle))
    before, middle, after = (profile[indices, peak + step] for step in (-1, 0, 1))
    curvature = before - 2 * middle + after
    good = (curvature < -.01) & (middle >= max(6., .22 * float(np.median(middle)))) & (peak > 1) & (peak < len(radii) - 2)
    if signed_gradient is not None:
        good &= (np.abs(direction[:, 1]) >= .45) & (middle >= 9.)
    halves = [int(np.count_nonzero(good & (direction[:, 1] * sign > 0))) for sign in (-1, 1)]
    if np.count_nonzero(good) < 20 or (signed_gradient is not None and min(halves) < 10):
        return Circle(x, y, radius, -1., int(np.count_nonzero(good)), "insufficient_radial_support")
    offset = np.clip(.25 * (before[good] - after[good]) / curvature[good], -.5, .5)
    points = [x, y] + direction[good] * (radii[peak[good]] + offset)[:, None]
    fit = least_squares(lambda p: np.linalg.norm(points - p[:2], axis=1) - p[2],
                        [x, y, radius], loss="soft_l1", f_scale=.7,
                        bounds=([x - 4, y - 4, max(2., radius - 4)], [x + 4, y + 4, radius + 4]))
    cx, cy, r = map(float, fit.x)
    residual = float(np.sqrt(np.mean(fit.fun ** 2)))
    sectors = np.array_split(good, 8)
    if cv2.pointPolygonTest(polygon, (cx, cy), True) <= r + 1.:
        status = "roi_boundary_truncated"
    elif residual > 1.35 or (signed_gradient is None and min(sum(sector) for sector in sectors) < 1):
        status = "noncircular_or_overlapping_profile"
    else:
        status = "accepted"
    return Circle(cx, cy, r, residual, int(good.sum()), status)


def relief_proposals(gray: np.ndarray, low: int, high: int) -> list[tuple[float, float, float]]:
    """Locate the signed top/bottom relief response over an explicit radius range."""
    image = gray.astype(np.float32)
    best = np.full(image.shape, -1., np.float32)
    radius = np.zeros(image.shape, np.float32)
    for r in range(low, high + 1):
        pad = round(r * 1.25)
        y, x = np.ogrid[-pad:pad + 1, -pad:pad + 1]
        distance = np.hypot(x, y) / r
        template = ((y / r) * np.exp(-.5 * ((distance - .65) / .25) ** 2)
                    * (.5 + .5 * (distance < .94))).astype(np.float32)
        template[distance > 1.15] = 0
        padded = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        response = cv2.matchTemplate(padded, template, cv2.TM_CCOEFF_NORMED)
        improved = response > best
        best[improved] = response[improved]
        radius[improved] = r
    size = max(3, 2 * round(low / 2) + 1)
    peaks = np.where((best >= cv2.dilate(best, np.ones((size, size), np.uint8))) & (best >= .52))
    return [(float(x), float(y), float(radius[y, x]))
            for y, x in sorted(zip(*peaks, strict=True), key=lambda position: -best[position])]


def find_spheres(gray: np.ndarray, polygon: np.ndarray, radius_range: tuple[int, int]) -> list[Circle]:
    low, high = radius_range
    if not 3 <= low < high:
        raise ValueError("Expected sphere radius range must be increasing and at least 3 px")
    filtered = cv2.GaussianBlur(gray, (5, 5), .8)
    initial = relief_proposals(gray, low, high)
    dx = cv2.Sobel(filtered, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(filtered, cv2.CV_32F, 0, 1)
    gradient = cv2.magnitude(dx, dy)
    circles = []
    for x, y, r in initial:
        # Off-channel objects are outside the observation sampling frame.
        if cv2.pointPolygonTest(polygon, (x, y), True) < -.5 * r:
            continue
        if any(other.status == "accepted" and math.hypot(x - other.x, y - other.y)
               < .60 * (r + other.radius) for other in circles):
            circles.append(Circle(x, y, r, -1., 0, "duplicate_relief_peak"))
            continue
        candidate = radial_fit(gradient, (x, y, r), polygon, signed_gradient=(dx, dy))
        if candidate.status == "accepted":
            theta = np.linspace(-.55, .55, 9)
            xx = np.rint(candidate.x + candidate.radius * np.sin(theta)).astype(int)
            levels = [np.median(filtered[np.rint(candidate.y + k * candidate.radius * np.cos(theta)).astype(int), xx])
                      for k in (-.75, 0, .75)]
            if levels[1] - levels[0] < 4 or levels[2] - levels[1] < 4:
                candidate = Circle(candidate.x, candidate.y, candidate.radius, candidate.residual_px,
                                   candidate.supported_angles, "relief_polarity_unresolved")
        if candidate.status == "accepted" and any(
            other.status == "accepted" and math.hypot(candidate.x - other.x, candidate.y - other.y)
            < .80 * (candidate.radius + other.radius) for other in circles
        ):
            candidate = Circle(candidate.x, candidate.y, candidate.radius, candidate.residual_px,
                               candidate.supported_angles, "overlapping_fit")
        circles.append(candidate)
    return circles


def measure(capture: Path, output: Path, *, roi_override: Path | None = None,
            radius_range: tuple[int, int] = (11, 35)) -> tuple[dict, dict[str, str]]:
    scale_value, _ = scale()
    samples = steady_samples(capture)
    if len(samples) < 40:
        raise ValueError("At least 40 steady frames are required")
    sources = [capture / row["image"] for row in samples]
    frames = [grayscale(path) for path in sources]
    roi, geometry = observation_roi(frames, 430. / scale_value, read(roi_override) if roi_override else None)
    overlay = output / "overlays"
    overlay.mkdir(exist_ok=True)
    all_fits = [find_spheres(gray, roi, radius_range) for gray in frames]
    valid = [2 * fit.radius * scale_value for fits in all_fits for fit in fits if fit.status == "accepted"]
    if not valid:
        raise ValueError("No qualified sphere fits")
    median = float(np.median(valid))
    mad = float(np.median(np.abs(np.asarray(valid) - median)))
    anomaly_limit = median + max(.15 * median, 4.5 * 1.4826 * mad)
    volume = np.pi / 6 * np.asarray(valid) ** 3 / 1000.
    paths = hashes([*sources, capture / "frame_manifest.ndjson", SCALE_FILE, *([roi_override] if roi_override else [])])
    rows = []
    marked = []
    magnified = []
    for index, (gray, fits, row, path) in enumerate(zip(frames, all_fits, samples, sources, strict=True)):
        view = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.polylines(view, [np.rint(roi).astype(np.int32)], True, (0, 215, 255), 1, cv2.LINE_AA)
        if not fits:
            rows.append(dict(frame=index, elapsed_s=row["elapsed_s"], source=str(path),
                             source_sha256=paths[str(path)], status="no_candidates"))
        for j, fit in enumerate(fits):
            diameter = 2. * fit.radius * scale_value
            anomaly = diameter > anomaly_limit
            color = (25, 225, 30) if fit.status == "accepted" else (30, 35, 245)
            center = round(fit.x), round(fit.y)
            cv2.circle(view, center, round(fit.radius), color, 1, cv2.LINE_AA)
            cv2.putText(view, f"{diameter:.1f}", center, cv2.FONT_HERSHEY_SIMPLEX, .30, color, 1, cv2.LINE_AA)
            record = dict(frame=index, elapsed_s=row["elapsed_s"], source=str(path), source_sha256=paths[str(path)],
                          **asdict(fit), diameter_um=diameter, large_candidate=anomaly)
            rows.append(record)
            if anomaly or (fit.status == "accepted" and len(magnified) < 6):
                x, y = center
                pad = round(fit.radius * 1.5 + 5)
                crop = view[max(0, y - pad):y + pad, max(0, x - pad):x + pad].copy()
                if anomaly:
                    filename = f"overlay_obs_large_{index:02d}_{j:02d}.png"
                    png(overlay / filename, cv2.resize(crop, None, fx=3, fy=3))
                    record["audit_image"] = filename
                elif len(magnified) < 6:
                    magnified.append(cv2.resize(crop, (180, 180)))
        marked.append(view)
    for index in evenly_spaced(list(range(len(marked))), 8):
        png(overlay / f"overlay_obs_{index:02d}.png", marked[index])
    if magnified:
        png(overlay / "overlay_obs_fit_montage.png", np.hstack(magnified))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "observation_droplets.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)
    counts = [sum(fit.status == "accepted" for fit in fits) for fits in all_fits]
    frame_medians = [float(np.median([2 * fit.radius * scale_value for fit in fits if fit.status == "accepted"]))
                     for fits, count in zip(all_fits, counts, strict=True) if count]
    return dict(frames=len(frames), zero_accepted_frames=counts.count(0), accepted=len(valid),
                candidates=sum(map(len, all_fits)), per_frame_median_count=float(np.median(counts)),
                diameter_mean_um=float(np.mean(valid)), diameter_median_um=median,
                diameter_sd_um=float(np.std(valid, ddof=1)) if len(valid) > 1 else 0.,
                diameter_cv_percent=100 * float(np.std(valid, ddof=1)) / np.mean(valid) if len(valid) > 1 else 0.,
                frame_medians_um=frame_medians, volume_mean_pl=float(np.mean(volume)),
                volume_median_pl=float(np.median(volume)), anomaly_threshold_um=anomaly_limit,
                anomaly_basis="median + max(15% of median, 4.5 robust SD); optical screening only",
                large_accepted=sum(d > anomaly_limit for d in valid),
                large_all_candidates=sum(row.get("large_candidate", False) for row in rows),
                radius_search_px=radius_range, detector="signed multiscale relief correlation and signed radial fit",
                geometry=geometry, polygon_px=roi.tolist(),
                inference_reference="automated circle fits pending independent optical review"), paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, default=OBSERVATION)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roi-override", type=Path)
    parser.add_argument("--radius-px", nargs=2, type=int, default=(11, 35))
    args = parser.parse_args()
    if args.output.resolve().parent != ANALYSIS.resolve():
        raise ValueError("Use a new analysis directory")
    args.output.mkdir()
    cv2.setNumThreads(1)
    summary, sources = measure(args.capture, args.output, roi_override=args.roi_override,
                               radius_range=tuple(args.radius_px))
    write(args.output / "summary.json", summary)
    seal(args.output, code=(Path(__file__), Path(__file__).with_name("offline_sprint_io.py")), inputs=sources)


if __name__ == "__main__":
    main()
