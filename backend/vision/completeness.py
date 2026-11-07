"""Explicit offline candidate-completeness classifier; no physical detachment proof."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


def completeness_features(gray: np.ndarray, interval) -> np.ndarray:
    """Transverse appearance of the body and both flanks, without absolute x or flow."""
    a, b = map(float, interval)
    if (gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all()
            or not np.isfinite([a, b]).all() or not 0 <= a < b < gray.shape[1]):
        raise ValueError("Invalid completeness image or interval")
    image = gray.astype(np.float32)
    x = np.linspace(a - .35 * (b-a), b + .35 * (b-a), 25)
    y = np.linspace(2, gray.shape[0]-3, 8)
    xx, yy = np.meshgrid(x, y)
    patch = cv2.remap(image, xx.astype(np.float32), yy.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    patch = (patch - np.median(image)) / max(float(image.std()), 5.)
    gradient = np.diff(patch, axis=1)
    return np.r_[patch.ravel(), gradient[:, 4:8].mean(axis=1), gradient[:, 16:20].mean(axis=1),
                 (b-a)/(gray.shape[0]-1)].astype(float)


class CompletenessVerifier:
    """Binary human-complete vs nonmatched candidate; rejects remain unclassified.

    A negative training proposal is not automatically a liquid thread. Thread,
    truncated and unknown require their own evidence. This model is never
    automatically registered with the production detector.
    """

    def __init__(self, mean, scale, coefficients, threshold: float = .5):
        self.mean, self.scale, self.coefficients = map(lambda v: np.asarray(v, float), (mean, scale, coefficients))
        self.threshold = float(threshold)
        if (self.mean.shape != (217,) or self.scale.shape != (217,) or self.coefficients.shape != (218,)
                or not all(np.isfinite(v).all() for v in (self.mean, self.scale, self.coefficients))
                or np.any(self.scale <= 0) or not np.isfinite(threshold) or not .5 <= threshold < 1):
            raise ValueError("Invalid completeness model")

    @classmethod
    def fit(cls, x, y, weights, *, regularization: float = .1):
        x, y, weights = map(lambda v: np.asarray(v, float), (x, y, weights))
        if (x.ndim != 2 or x.shape[1] != 217 or y.shape != (len(x),) or weights.shape != y.shape
                or not all(np.isfinite(v).all() for v in (x, y, weights)) or np.any(weights <= 0)
                or set(np.unique(y)) != {0., 1.} or not np.isfinite(regularization) or regularization <= 0):
            raise ValueError("Positive and negative weighted completeness examples required")
        weights /= weights.sum()
        mean = np.average(x, axis=0, weights=weights)
        scale = np.maximum(np.sqrt(np.average((x-mean)**2, axis=0, weights=weights)), .1)
        design = np.c_[(x-mean)/scale, np.ones(len(x))]

        def objective(c):
            logits = design @ c
            return (float(weights @ (np.logaddexp(0, logits)-y*logits) + regularization/2*np.sum(c[:-1]**2)),
                    design.T @ (weights*(expit(logits)-y)) + regularization*np.r_[c[:-1], 0.])

        fitted = minimize(objective, np.zeros(218), jac=True, method="L-BFGS-B", options=dict(maxiter=300))
        if not fitted.success:
            raise ValueError("Completeness optimisation did not converge")
        return cls(mean, scale, fitted.x)

    def probabilities(self, x) -> np.ndarray:
        x = np.asarray(x, float)
        if x.ndim != 2 or x.shape[1] != 217 or not np.isfinite(x).all():
            raise ValueError("Invalid completeness feature matrix")
        return expit(np.c_[(x-self.mean)/self.scale, np.ones(len(x))] @ self.coefficients)

    def assess(self, gray: np.ndarray, intervals) -> list[dict]:
        if not intervals:
            return []
        probability = self.probabilities(np.array([completeness_features(gray, p) for p in intervals]))
        result = []
        margin = max(3., .2*(gray.shape[0]-1))
        for pair, p in zip(intervals, probability):
            a, b = map(float, pair)
            status = ("truncated" if a < margin or b >= gray.shape[1]-margin else
                      "complete_candidate" if p >= self.threshold else "unresolved")
            result.append(dict(interval=[a, b], probability_complete=float(p), status=status,
                physical_detachment_proven=False, control_authorized=False))
        return result

    def save(self, path: Path):
        np.savez(path, mean=self.mean, scale=self.scale, coefficients=self.coefficients,
                 threshold=self.threshold, schema="completeness-offline-v1", control_authorized=False)

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as model:
            if str(model["schema"]) != "completeness-offline-v1" or bool(model["control_authorized"]):
                raise ValueError("Unsupported completeness model authority")
            return cls(model["mean"], model["scale"], model["coefficients"], float(model["threshold"]))
