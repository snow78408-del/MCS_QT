"""Verify a registered droplet view against stationary image features."""

from __future__ import annotations

import cv2
import numpy as np


def match_static_patch(image, template, anchor):
    x, y = anchor
    h, w = template.shape
    left, top = max(0, x - 4), max(0, y - 4)
    region = image[top:y + h + 4, left:x + w + 4]
    _, correlation, _, (mx, my) = cv2.minMaxLoc(cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED))
    return float(correlation), mx + left - x, my + top - y


class FixedDropletView:
    """Check two static features outside the registered measurement band."""

    def __init__(self, reference: np.ndarray, walls: list[dict], patches: list[list[int]]) -> None:
        height, width = reference.shape
        wall_top = min(line[key] for line in walls for key in ("y1", "y2")) * height
        wall_bottom = max(line[key] for line in walls for key in ("y1", "y2")) * height
        if len(patches) != 2:
            raise ValueError("Fixed droplet view requires two static reference patches")
        self.shape = reference.shape
        self.patches = []
        for x, y, w, h in patches:
            if not (min(w, h) >= 20 and 4 <= x < x + w <= width - 4 and 4 <= y < y + h <= height - 4
                    and (y + h + 4 < wall_top or y - 4 > wall_bottom)):
                raise ValueError("Static reference patches must lie outside the measurement band")
            template = reference[y:y + h, x:x + w].copy()
            if float(np.std(template)) < 1.0:
                raise ValueError("Static reference patch lacks texture")
            self.patches.append(((x, y), template))
        (x, y, w, h), (a, b, u, v) = patches
        if x < a + u and a < x + w and y < b + v and b < y + h:
            raise ValueError("Static reference patches must be independent")

    def check(self, frame) -> dict:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        matches = [
            match_static_patch(gray, template, anchor) for anchor, template in self.patches
        ] if gray.shape == self.shape and gray.dtype == np.uint8 else []
        centered = bool(matches) and all(score >= .85 and abs(dx) <= 2 and abs(dy) <= 2 for score, dx, dy in matches)
        return dict(
            status="centered" if centered else "fixed_view_unverified",
            frame_basis="fixed_view_static_patches",
            patches=[dict(correlation=score, dx_px=dx, dy_px=dy) for score, dx, dy in matches],
        )
