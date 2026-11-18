"""Re-fit an archived straight-channel wall pair from its own sensor image."""
from __future__ import annotations

import cv2
import numpy as np


def locate_archived_pair(gray: np.ndarray, reference_fits: list[dict]) -> tuple[list[dict] | None, dict]:
    if gray.ndim != 2 or not np.isfinite(gray).all() or len(reference_fits) != 2:
        raise ValueError('Finite grayscale image and two source-bound wall priors required')
    top, bottom = reference_fits
    if not np.isfinite([[r['slope'], r['intercept']] for r in reference_fits]).all():
        raise ValueError('Finite archived wall priors required')
    width, height = gray.shape[1], gray.shape[0]
    left, right = round(width*110/720), round(width*630/720)
    xs = np.arange(left, right+1, dtype=np.float32)
    center = float((left+right)/2)
    image = gray.astype(np.float32)
    contrast = cv2.GaussianBlur(image, (0,0), 5.)-image
    candidates = []
    for change in (-.015, 0., .015):
        ys = np.stack([r['slope']*xs+r['intercept']+change*(xs-center) for r in reference_fits])
        for shift in range(-30,31):
            sampled = cv2.remap(contrast, np.tile(xs,(2,1)), (ys+shift).astype(np.float32), cv2.INTER_LINEAR)
            candidates.append((float(np.median(sampled,axis=1).min()), shift, change))
    score, shift, change = max(candidates)
    fits, walls = [], []
    for prior, inward in ((top,2.), (bottom,-2.)):
        expected = prior['slope']*xs+prior['intercept']+shift+change*(xs-center)
        offsets = np.arange(-3,4,dtype=np.float32)
        values = cv2.remap(contrast, np.tile(xs,(7,1)),
                           (expected[None,:]+offsets[:,None]).astype(np.float32), cv2.INTER_LINEAR)
        ys = expected+offsets[np.argmax(values,axis=0)]
        weights = values.max(axis=0)
        valid = weights >= 3.
        for _ in range(3):
            if valid.sum() < max(20,len(xs)//3):
                return None, dict(valid=False, reason='insufficient_wall_columns', contrast=score)
            slope, intercept = np.polyfit(xs[valid],ys[valid],1)
            valid = (abs(ys-(slope*xs+intercept))<=2.) & (weights>=3.)
        slope, intercept = np.polyfit(xs[valid],ys[valid],1)
        fits.append(dict(slope=float(slope),intercept=float(intercept),columns=int(valid.sum()),
                         residual_p90_px=float(np.percentile(abs(ys[valid]-(slope*xs[valid]+intercept)),90))))
        walls.append(dict(x1=left/width,x2=right/width,
                          y1=(slope*left+intercept+inward)/height,
                          y2=(slope*right+intercept+inward)/height))
    separation = (fits[1]['slope']-fits[0]['slope'])*center+fits[1]['intercept']-fits[0]['intercept']
    valid = bool(score>=3. and 22<=separation<=34 and min(r['columns'] for r in fits)>=len(xs)*.38)
    return walls if valid else None, dict(valid=valid, dark_wall_separation_px=float(separation),
        coarse_shift_px=shift, contrast=score, fits=fits, inner_offsets_px=[2.,-2.],
        physical_inner_walls_independently_validated=False)
