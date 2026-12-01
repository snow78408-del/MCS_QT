"""Lightweight spatiotemporal Kymograph guard for stationary occlusions & continuous jetting.

Inspired by microfluidic Kymograph analysis (x-t space-time projection):
- Real discrete droplets produce parallel diagonal stripes translating along
  ``flow_direction`` (non-zero axial velocity v > 0, strong temporal intensity
  modulation as oil-water interfaces sweep past).
- Stationary occlusions / dirt / fixed dust artifacts produce vertical stripes
  (v == 0, identical center coordinates across consecutive frames and collapsed
  local temporal contrast).
- Unbroken continuous jetting / filaments produce persistent horizontal bands
  at the upstream entry that fail to clear into oil gaps over time.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class KymographGuardConfig:
    """Frozen thresholds for rolling multi-frame spatiotemporal filtering."""

    buffer_frames: int = 8
    flow_direction: str = "right_to_left"
    static_center_tol_px: float = 1.5
    static_length_tol_px: float = 2.0
    min_static_consecutive_frames: int = 4
    # Relative temporal std threshold (fraction of channel-wide median temporal std)
    min_relative_temporal_std: float = 0.20
    # Upstream entry continuous-jetting persistence fraction
    upstream_entry_fraction: float = 0.15
    jetting_min_occupancy: float = 0.85

    def __post_init__(self) -> None:
        if self.buffer_frames < 3:
            raise ValueError("buffer_frames must be >= 3")
        if self.flow_direction not in {"right_to_left", "left_to_right"}:
            raise ValueError(f"Unsupported flow_direction: {self.flow_direction!r}")


class KymographTemporalGuard:
    """Rolling space-time filter over rectified channel strips and candidate boxes."""

    def __init__(self, config: KymographGuardConfig | None = None) -> None:
        self.config = config or KymographGuardConfig()
        self._kymo_rows: deque[np.ndarray] = deque(maxlen=self.config.buffer_frames)
        self._history_intervals: deque[list[tuple[float, float]]] = deque(maxlen=self.config.buffer_frames)
        self._upstream_occupied: deque[bool] = deque(maxlen=self.config.buffer_frames)

    def reset(self) -> None:
        self._kymo_rows.clear()
        self._history_intervals.clear()
        self._upstream_occupied.clear()

    @staticmethod
    def _axial_profile(gray: np.ndarray) -> np.ndarray:
        h = gray.shape[0]
        r0, r1 = max(1, int(h * 0.25)), min(h - 1, int(h * 0.75))
        return np.mean(gray[r0:max(r0 + 1, r1), :].astype(np.float32), axis=0)

    def update(
        self,
        gray: np.ndarray,
        intervals: Sequence[Sequence[float]],
        *,
        cnn_prob_native: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Push one chronological frame and classify static artifacts vs coherent droplets."""
        if gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all():
            raise ValueError("Finite 2D grayscale channel strip required")
        width = gray.shape[1]
        profile = self._axial_profile(gray)
        # Reset buffer cleanly if channel width changes (e.g. new ROI/chip)
        if self._kymo_rows and len(self._kymo_rows[-1]) != width:
            self.reset()
        self._kymo_rows.append(profile)
        cur_pairs = [(float(iv[0]), float(iv[1])) for iv in intervals]
        self._history_intervals.append(cur_pairs)

        # Track upstream entry continuous occupancy if CNN phase map is supplied
        if cnn_prob_native is not None and len(cnn_prob_native) == width:
            seg_len = max(4, int(round(width * self.config.upstream_entry_fraction)))
            entry = cnn_prob_native[-seg_len:] if self.config.flow_direction == "right_to_left" else cnn_prob_native[:seg_len]
            self._upstream_occupied.append(bool(float(np.mean(entry)) >= 0.65))
        else:
            self._upstream_occupied.append(False)

        kymo = np.stack(list(self._kymo_rows), axis=0)  # shape (T, W)
        t_len = kymo.shape[0]
        col_std = np.std(kymo, axis=0) if t_len >= 2 else np.zeros(width, dtype=np.float32)
        global_med_std = float(np.median(col_std)) if t_len >= 2 else 0.0

        # Check persistent continuous upstream jetting across buffer
        upstream_jetting = (
            len(self._upstream_occupied) >= self.config.min_static_consecutive_frames
            and (sum(self._upstream_occupied) / len(self._upstream_occupied)) >= self.config.jetting_min_occupancy
        )

        accepted: list[list[float]] = []
        rejected_static: list[list[float]] = []
        details: list[dict[str, Any]] = []

        for left, right in cur_pairs:
            center = 0.5 * (left + right)
            length = right - left
            # Count how many recent consecutive frames contain a candidate at the EXACT same position & length
            static_streak = 0
            for prev_pairs in reversed(self._history_intervals):
                matched_static = any(
                    abs(0.5 * (pa + pb) - center) <= self.config.static_center_tol_px
                    and abs((pb - pa) - length) <= self.config.static_length_tol_px
                    for pa, pb in prev_pairs
                )
                if matched_static:
                    static_streak += 1
                else:
                    break

            x0, x1 = max(0, int(math.floor(left))), min(width, int(math.ceil(right)) + 1)
            local_std = float(np.mean(col_std[x0:x1])) if (t_len >= 2 and x1 > x0) else 0.0
            rel_std = (local_std / global_med_std) if global_med_std > 1e-3 else 1.0

            is_static_artifact = (
                static_streak >= self.config.min_static_consecutive_frames
            ) or (
                t_len >= self.config.min_static_consecutive_frames
                and global_med_std >= 1.5
                and rel_std < self.config.min_relative_temporal_std
            )

            # Check downstream motion coherence with immediately preceding frame
            coherent_motion = False
            if len(self._history_intervals) >= 2:
                prev = self._history_intervals[-2]
                for pa, pb in prev:
                    pc = 0.5 * (pa + pb)
                    shift = (pc - center) if self.config.flow_direction == "right_to_left" else (center - pc)
                    if 2.0 <= shift <= 0.45 * width and abs((pb - pa) - length) <= max(10.0, 0.25 * length):
                        coherent_motion = True
                        break

            if is_static_artifact:
                rejected_static.append([left, right])
                status = "rejected_stationary_artifact"
            else:
                accepted.append([left, right])
                status = "accepted_moving_coherent" if coherent_motion else "accepted_non_stationary"

            details.append(
                {
                    "interval": [left, right],
                    "status": status,
                    "static_streak": static_streak,
                    "local_temporal_std": local_std,
                    "relative_temporal_std": rel_std,
                    "coherent_downstream_motion": coherent_motion,
                }
            )

        return {
            "buffer_depth": t_len,
            "kymograph_shape": list(kymo.shape),
            "global_median_temporal_std": global_med_std,
            "upstream_continuous_jetting_detected": upstream_jetting,
            "accepted_intervals": accepted,
            "rejected_stationary_intervals": rejected_static,
            "details": details,
        }
