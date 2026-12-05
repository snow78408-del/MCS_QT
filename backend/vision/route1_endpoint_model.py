"""Side-aligned native image and phase features for optical endpoint measurement."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


SCHEMA = "route1-joint-endpoints-v1"
OPTICAL_SCHEMA = "route1-joint-endpoints-v2"
PHYSICAL_SCHEMA = "route1-joint-endpoints-v3"
SOFT_PHYSICAL_SCHEMA = "route1-joint-endpoints-v4"
MIN_PHASE_SUPPORT = .15
MIN_NATIVE_ENDCAP_SNR = 2.
MAX_RELATIVE_SPREAD = .12
MIN_SOFT_PHASE_SUPPORT = .10
MIN_SOFT_ENDCAP_SNR = 1.2
MAX_SOFT_RELATIVE_SPREAD = .18
MIN_WEAK_PHASE_RISE = .05
PHASE_DAMPING_START = .30
PHASE_DAMPING_FULL = .90
PATCH_ROWS = 7
PATCH_COLUMNS = 17
FEATURE_COUNT = PATCH_ROWS * (2 * PATCH_COLUMNS - 1) + 2 * PATCH_COLUMNS + 3
MAX_SHIFT_FRACTION = .30
QUALITY_MODES = ("learned", "length_consensus", "position_consensus", "phase", "combined")
PHASE_COLUMNS = PATCH_ROWS * (2 * PATCH_COLUMNS - 1)
PERTURBATION_FRACTION = .07


def endpoint_measurement_features(gray, phase, anchors, priors):
    """Sample both menisci in carrier-to-body coordinates, independently of flow."""
    height, width = gray.shape
    span = height - 1
    anchors = np.asarray(anchors, dtype=np.float32).reshape(-1, 2)
    priors = np.asarray(priors, dtype=np.float32).reshape(-1, 2)
    if len(anchors) != len(priors) or span <= 0 or (phase is not None and np.shape(phase) != (width,)):
        raise ValueError("Aligned native endpoint measurement inputs required")
    if not len(anchors):
        return np.empty((0, 2, FEATURE_COUNT), np.float32)
    rows = np.linspace(.15 * span, .85 * span, PATCH_ROWS, dtype=np.float32)
    offsets = np.linspace(-.52 * span, .52 * span, PATCH_COLUMNS, dtype=np.float32)
    direction = np.asarray((1., -1.), np.float32)
    x = anchors[:, :, None] + direction[None, :, None] * offsets
    mx = np.repeat(x.reshape(-1, 1, PATCH_COLUMNS), PATCH_ROWS, axis=1)
    my = np.broadcast_to(rows[None, :, None], mx.shape)
    patch = cv2.remap(gray.astype(np.float32), mx.reshape(-1, PATCH_COLUMNS), my.reshape(-1, PATCH_COLUMNS),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 2, PATCH_ROWS, PATCH_COLUMNS)
    patch -= np.mean(patch, axis=(2, 3), keepdims=True)
    contrast = patch.std(axis=(2, 3), keepdims=True)
    patch /= np.maximum(contrast, 2.)
    water = np.interp(x, np.arange(width), phase).astype(np.float32) if phase is not None else np.zeros_like(x)
    geometry = np.stack(
        ((priors - anchors) * direction / span,
         np.broadcast_to(np.ptp(anchors, axis=1)[:, None] / span, anchors.shape),
         np.log1p(contrast[..., 0, 0]) / 4), axis=-1,
    )
    has_phase = np.full((*anchors.shape, 1), float(phase is not None), dtype=np.float32)
    return np.concatenate((
        patch.reshape(len(anchors), 2, -1), np.diff(patch, axis=-1).reshape(len(anchors), 2, -1),
        water, np.diff(water, axis=-1), has_phase, geometry,
    ), axis=-1).astype(np.float32)


def endpoint_uncertainty(features, measured, priors, learned):
    """Compute normalized confidence inputs without reading true endpoints."""
    measured, priors = map(np.asarray, (measured, priors))
    length = np.maximum(np.ptp(measured, axis=1), 1.)
    disagreement = abs(np.ptp(measured, axis=1) - np.ptp(priors, axis=1)) / length
    shift = np.abs(measured - priors).max(axis=1) / length
    phase = 1 - phase_endcap_support(features).min(axis=1)
    return dict(
        learned=learned,
        length_consensus=np.minimum(1, 3 * disagreement),
        position_consensus=np.minimum(1, 3 * shift),
        phase=phase,
        combined=(learned + np.minimum(1, 3 * shift) + phase) / 3,
    )


def optical_quality_features(features, measured, shifted, learned):
    """Summarize independent optical evidence and sensitivity to a recentered crop."""
    gaps = np.maximum(np.ptp(measured, axis=1), 1.)
    alternatives = np.asarray(shifted)
    spread = np.std(np.concatenate((measured[None], alternatives)), axis=0).max(axis=1)
    stability = (spread / (.08 * gaps)).clip(0, 1)
    gradients = features[..., PATCH_ROWS * PATCH_COLUMNS:PHASE_COLUMNS]
    gradients = gradients.reshape(*features.shape[:2], PATCH_ROWS, PATCH_COLUMNS - 1)
    profile = np.median(abs(gradients), axis=2)
    noise = np.median(abs(profile - np.median(profile, axis=-1, keepdims=True)), axis=-1)
    raw_contrast = np.expm1(4 * features[..., -1])
    image_snr = profile.max(axis=-1) / np.maximum(.1, noise + .7 / np.maximum(raw_contrast, .7))
    image_risk = 1 / (1 + image_snr.min(axis=1))
    phase_slope = features[..., PHASE_COLUMNS + PATCH_COLUMNS:PHASE_COLUMNS + 2 * PATCH_COLUMNS - 1]
    phase_risk = 1 - (phase_slope.max(axis=-1).min(axis=1) / .30).clip(0, 1)
    return np.column_stack((
        learned, stability, image_risk, phase_risk,
        abs(profile.argmax(axis=-1) - (PATCH_COLUMNS - 2) / 2).max(axis=1) / ((PATCH_COLUMNS - 2) / 2),
        abs(phase_slope.argmax(axis=-1) - (PATCH_COLUMNS - 2) / 2).max(axis=1) / ((PATCH_COLUMNS - 2) / 2),
        1 - phase_endcap_support(features).min(axis=1), raw_contrast.min(axis=1) / 20,
        features[..., -2].mean(axis=1),
    ))


def optical_endpoint_uncertainty(components):
    learned, stability, image_risk, phase_risk = components[:, :4].T
    return dict(
        optical=(learned + stability + image_risk + phase_risk) / 4,
        optical_balanced=(2 * learned + 2 * stability + image_risk + phase_risk) / 6,
        optical_image=(learned + stability + image_risk) / 3,
    )


def phase_endcap_support(features):
    """CNN evidence for a carrier-to-body transition at each meniscus."""
    water = features[..., PHASE_COLUMNS:PHASE_COLUMNS + PATCH_COLUMNS]
    return (water[..., -4:].mean(axis=-1) - water[..., :4].mean(axis=-1)).clip(0, 1)


def native_endcap_offsets(gray, anchors):
    """Displacement from each anchor to the nearest supported axial gradient peak."""
    span = gray.shape[0] - 1
    inset = span // 5
    interior = gray[inset:gray.shape[0] - inset].astype(np.float32)
    gradient = np.median(abs(gaussian_filter1d(interior, 1., order=1, axis=1)), axis=0)
    radius = MAX_SHIFT_FRACTION * span
    offsets = np.zeros_like(anchors, dtype=float)
    for i, pair in enumerate(anchors):
        for j, anchor in enumerate(pair):
            x = np.arange(max(1, int(np.ceil(anchor - radius))),
                          min(len(gradient) - 1, int(np.floor(anchor + radius)) + 1))
            if not len(x):
                continue
            signal = gradient[x]
            peak = np.argmax(signal / (1 + ((x - anchor) / radius)**2))
            if signal[peak] > 0 and signal[peak] >= 1.2 * np.median(signal):
                offsets[i, j] = x[peak] - anchor
    return offsets


def bound_length_change(raw, proposed, edge_offsets):
    """Keep the predicted translation and bound the length change with image evidence."""
    shift = np.subtract(proposed, raw)
    change = shift[:, 1] - shift[:, 0]
    native_change = edge_offsets[:, 1] - edge_offsets[:, 0]
    limited = np.where(change * native_change > 0,
                       np.copysign(np.minimum(abs(change), abs(native_change)), change), 0.)
    center = shift.mean(axis=1)
    return raw + np.column_stack((center - limited / 2, center + limited / 2))


def damp_outward_length_change(raw, proposed, edge_offsets, *, retention):
    """Preserve translation and attenuate the part of expansion beyond the native peaks."""
    shift = np.subtract(proposed, raw)
    change = shift[:, 1] - shift[:, 0]
    native_change = np.maximum(edge_offsets[:, 1] - edge_offsets[:, 0], 0.)
    overrun = np.maximum(change - native_change, 0.)
    width_change = change - (1 - retention) * overrun
    center = shift.mean(axis=1)
    return raw + np.column_stack((center - width_change / 2, center + width_change / 2))


def soft_endpoint_geometry(raw, proposed, edge_offsets, features, *, retention):
    """Weight the gradient bound by the available evidence on both caps."""
    water = features[..., PHASE_COLUMNS:PHASE_COLUMNS + PATCH_COLUMNS]
    rising_edge = np.diff(water, axis=-1).argmax(axis=-1)
    supported_expansion = ((rising_edge <= (PATCH_COLUMNS - 3) / 2).all(axis=1)
                           & (water[..., -4:].mean(axis=-1).min(axis=1) > .45))
    adjusted = damp_outward_length_change(
        raw, proposed, edge_offsets, retention=np.where(supported_expansion, .9, retention),
    )
    # Two inward native peaks provide independent evidence that the raw box
    # spans past both menisci. Use a small fraction of that supported change.
    inward = edge_offsets * np.array([1., -1.])
    raw_width = np.ptp(raw, axis=1)
    native_width = raw_width - np.clip(.20 * inward.sum(axis=1), 0., .07 * raw_width)
    width = np.ptp(adjusted, axis=1)
    width = np.where((inward > .25).all(axis=1), np.minimum(width, native_width), width)
    # The weaker cap limits expansion when phase evidence is available.
    # Image-only runs retain their native-gradient correction.
    weakest_rise = local_phase_rise(water).min(axis=1)
    phase_evidence = np.clip(
        (weakest_rise - PHASE_DAMPING_START) / (PHASE_DAMPING_FULL - PHASE_DAMPING_START), 0., 1.,
    )
    has_phase = features[..., -4].max(axis=1) > .5
    width -= (1. - np.where(has_phase, phase_evidence, 1.)) * np.maximum(width - raw_width, 0.)
    center = adjusted.mean(axis=1)
    return np.column_stack((center - width / 2, center + width / 2))


def local_phase_rise(phase):
    """Measure the carrier-to-body rise even when the cap is offset in its crop."""
    return (phase[..., 3:] - np.minimum.accumulate(phase[..., :-3], axis=-1)).max(axis=-1)


def physical_endpoint_risk(features, pairs, recentered_pairs, *, relaxed=False):
    """A score above one indicates missing phase support or unstable endpoint positions."""
    phase = features[..., PHASE_COLUMNS:PHASE_COLUMNS + PATCH_COLUMNS]
    # Some menisci are offset within the crop. Measure the local carrier-to-body
    # rise so a nearby second edge does not erase the first transition.
    rise = local_phase_rise(phase)
    gradients = features[..., PATCH_ROWS * PATCH_COLUMNS:PHASE_COLUMNS]
    gradient = np.median(abs(gradients.reshape(*features.shape[:2], PATCH_ROWS, PATCH_COLUMNS - 1)), axis=2)
    noise = np.median(gradient, axis=-1)
    edge_snr = gradient[..., 3:-3].max(axis=-1) / np.maximum(noise, np.finfo(np.float32).eps)
    # A resolved native edge supplies independent evidence when CNN phase is flat.
    min_phase = MIN_SOFT_PHASE_SUPPORT if relaxed else MIN_PHASE_SUPPORT
    min_snr = MIN_SOFT_ENDCAP_SNR if relaxed else MIN_NATIVE_ENDCAP_SNR
    max_spread = MAX_SOFT_RELATIVE_SPREAD if relaxed else MAX_RELATIVE_SPREAD
    phase_risk = min_phase / np.maximum(rise, np.finfo(np.float32).tiny)
    image_risk = min_snr / np.maximum(edge_snr, np.finfo(np.float32).tiny)
    endcap_risk = np.minimum(phase_risk, image_risk)
    if relaxed:
        # A weak local rise can come from a diagonal scratch. Use the relaxed
        # criterion only with a well-resolved meniscus on the opposite end.
        independent_cap = (rise >= .65) | (edge_snr >= 2.5)
        standard_risk = np.minimum(
            MIN_PHASE_SUPPORT / np.maximum(rise, np.finfo(np.float32).tiny),
            MIN_NATIVE_ENDCAP_SNR / np.maximum(edge_snr, np.finfo(np.float32).tiny),
        )
        endcap_risk = np.where(
            independent_cap[:, ::-1] & (rise >= MIN_WEAK_PHASE_RISE), endcap_risk, standard_risk,
        )
    ensemble = np.concatenate((pairs[None], recentered_pairs), axis=0)
    spread = ensemble.std(axis=0).max(axis=1) / np.maximum(np.ptp(pairs, axis=1), 1.)
    return np.maximum(endcap_risk.max(axis=1), spread / max_spread)


class JointEndpointRefiner:
    """Frozen bounded endpoint residual and uncertainty predictions."""

    def __init__(self, path: Path, *, yolo_sha256: str, cnn_sha256: str):
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(str(f["metadata"].item()))
            self.hidden = f["hidden"].copy()
            self.hidden_bias = f["hidden_bias"].copy()
            self.output = f["output"].copy()
            self.output_bias = f["output_bias"].copy()
        if (meta["schema"] not in {SCHEMA, OPTICAL_SCHEMA, PHYSICAL_SCHEMA, SOFT_PHYSICAL_SCHEMA}
                or meta["yolo_sha256"] != yolo_sha256
                or meta["cnn_sha256"] != cnn_sha256 or self.hidden.ndim != 2
                or self.hidden.shape[1] != FEATURE_COUNT
                or self.hidden_bias.shape != (self.hidden.shape[0],)
                or self.output.shape != (2, self.hidden.shape[0])
                or self.output_bias.shape != (2,)
                or not all(np.isfinite(v).all() for v in
                           (self.hidden, self.hidden_bias, self.output, self.output_bias))):
            raise ValueError("Endpoint model must match the frozen YOLO and CNN weights")
        limit = meta["maximum_measurable_risk"]
        if limit is not None and not 0 <= limit <= 1:
            raise ValueError("Invalid endpoint qualification threshold")
        self.maximum_measurable_risk = limit
        self.soft_physical = meta["schema"] == SOFT_PHYSICAL_SCHEMA
        self.physical_quality = meta["schema"] in {PHYSICAL_SCHEMA, SOFT_PHYSICAL_SCHEMA}
        self.optical_quality = self.physical_quality or meta["schema"] == OPTICAL_SCHEMA
        self.outward_retention = float(meta.get("outward_retention", 0.))
        if self.soft_physical and not 0. < self.outward_retention < 1.:
            raise ValueError("Soft endpoint correction requires a bounded expansion retention")
        self.quality_mode = meta.get("quality_mode", "learned")
        if self.physical_quality:
            modes = ("physical",)
            if limit != 1.:
                raise ValueError("Physical endpoint qualification has a fixed risk boundary")
        else:
            modes = ("optical", "optical_balanced", "optical_image", "optical_calibrated") if self.optical_quality else QUALITY_MODES
        if self.quality_mode not in modes:
            raise ValueError("Invalid endpoint qualification score")
        self.residual_base = meta.get("residual_base", "anchor")
        self.residual_amplitude = float(meta.get("residual_amplitude", MAX_SHIFT_FRACTION))
        if (self.residual_base not in {"anchor", "prior", "blend", "phase_weighted", "anchor_phase"}
                or not 0 <= self.residual_amplitude <= MAX_SHIFT_FRACTION):
            raise ValueError("Invalid endpoint residual geometry")
        if self.optical_quality and self.residual_base not in {"anchor", "anchor_phase"}:
            raise ValueError("Independent optical qualification requires raw anchors")
        self.risk_calibration = None
        if self.quality_mode == "optical_calibrated":
            coef = np.asarray(meta["risk_coefficients"], dtype=float)
            offset = float(meta["risk_offset"])
            if coef.shape != (9,) or not np.isfinite(coef).all() or not np.isfinite(offset):
                raise ValueError("Invalid independent optical risk calibration")
            self.risk_calibration = coef, offset

    def _predict_positions(self, features, span, raw, previous):
        value = np.tanh(features @ self.hidden.T + self.hidden_bias) @ self.output.T + self.output_bias
        side = np.asarray((1., -1.))
        center = {"anchor": raw, "anchor_phase": raw, "prior": previous, "blend": (raw + previous) / 2,
                  "phase_weighted": (raw + previous) / 2}[self.residual_base]
        shift = self.residual_amplitude * span * side * np.tanh(value[..., 0])
        radius = MAX_SHIFT_FRACTION * span
        delta = center + shift - raw
        if self.residual_base in {"phase_weighted", "anchor_phase"}:
            delta *= phase_endcap_support(features)
        pairs = raw + np.clip(delta, -radius, radius)
        learned = (1 / (1 + np.exp(-np.clip(value[..., 1], -40, 40)))).max(axis=1)
        return pairs, learned

    def _apply_image_geometry(self, gray, raw, pairs, features):
        offsets = native_endcap_offsets(gray, raw)
        if self.soft_physical:
            return soft_endpoint_geometry(raw, pairs, offsets, features, retention=self.outward_retention)
        return bound_length_change(raw, pairs, offsets)

    def predict(self, gray, phase, anchors, priors):
        raw, previous = np.asarray(anchors).reshape(-1, 2), np.asarray(priors).reshape(-1, 2)
        if self.optical_quality:
            previous = raw
        features = endpoint_measurement_features(gray, phase, raw, previous)
        span = gray.shape[0] - 1
        pairs, learned = self._predict_positions(features, span, raw, previous)
        if self.physical_quality:
            pairs = self._apply_image_geometry(gray, raw, pairs, features)
        if self.optical_quality:
            shifted_predictions = []
            for direction in (-1, 1):
                offset = direction * PERTURBATION_FRACTION * span
                shifted = raw + offset
                x = endpoint_measurement_features(gray, phase, shifted, shifted)
                predicted, _ = self._predict_positions(x, span, shifted, shifted)
                if self.physical_quality:
                    predicted = self._apply_image_geometry(gray, shifted, predicted, x)
                # Compare the learned corrections after removing the known translation.
                shifted_predictions.append(predicted - offset)
            if self.physical_quality:
                return pairs, physical_endpoint_risk(features, pairs, shifted_predictions, relaxed=self.soft_physical)
            components = optical_quality_features(features, pairs, shifted_predictions, learned)
            risks = optical_endpoint_uncertainty(components)
            if self.risk_calibration is not None:
                coef, offset = self.risk_calibration
                risks["optical_calibrated"] = 1 / (1 + np.exp(-np.clip(components @ coef + offset, -40, 40)))
        else:
            risks = endpoint_uncertainty(features, pairs, previous, learned)
        risk = risks[self.quality_mode]
        return pairs, risk
