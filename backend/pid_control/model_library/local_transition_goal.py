"""Offline first-action inversion with local, separately scored historical experts."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Sequence

import numpy as np
from scipy.special import ndtr, softmax

from ...vision.plug_geometry import (
    DEFAULT_END_CORRECTION_WIDTHS, equivalent_sphere_diameter_px, plug_length_px_from_equivalent_diameter,
)
from .models import valid_flows
from .steady_goal_transfer import HistoricalShape, _coordinates, admissible_first_goals
from .steady_specialization import SteadyNode


Flow = tuple[float, float]
_MIN_SCALE_LOG = .005
_UNTESTED_SCALE_LOG = .02
_GAIN_PRIOR_PRECISION = 4.0


@dataclass(frozen=True)
class PeerResiduals:
    endpoints: np.ndarray
    errors: np.ndarray


class TransitionReference:
    """Predictive errors from transferring each donor to other development chips."""

    def __init__(self, shapes: Sequence[HistoricalShape]) -> None:
        self.shapes = tuple(shapes)
        self.residuals: dict[str, list[PeerResiduals]] = {}
        for donor in self.shapes:
            samples = []
            for peer in self.shapes:
                if (donor.chip == peer.chip
                        or (donor.domain, donor.quality_scope) != (peer.domain, peer.quality_scope)):
                    continue
                flows = np.asarray([node.flow for node in peer.nodes])
                predicted = donor(flows)
                observed = np.log([node.mean_ratio for node in peer.nodes])
                supported = np.flatnonzero(np.isfinite(predicted))
                if len(supported) < 2:
                    continue
                pairs = np.asarray(list(combinations(supported, 2)))
                error = observed - predicted
                samples.append(PeerResiduals(_coordinates(flows)[pairs],
                                             error[pairs[:, 1]] - error[pairs[:, 0]]))
            self.residuals[donor.chip] = samples

    def scale(self, donor: str, start: np.ndarray, end: np.ndarray) -> float:
        """Sum one weighted error per nearby peer, regardless of its archive size."""
        endpoints = np.stack((start, end))
        step = np.linalg.norm(end - start)
        bandwidth = max(step, .05)
        per_peer = []
        for samples in self.residuals[donor]:
            forward = np.sum((samples.endpoints - endpoints)**2, axis=(1, 2))
            backward = np.sum((samples.endpoints - endpoints[::-1])**2, axis=(1, 2))
            distance = np.minimum(forward, backward)
            proximity = np.exp(-distance / (2 * bandwidth**2))
            if proximity.sum() > 0:
                per_peer.append((float(proximity @ samples.errors**2 / proximity.sum()), float(proximity.max())))
        if not per_peer:
            return _UNTESTED_SCALE_LOG
        # The default remains relevant when even the nearest development transition is far away.
        local = sum(variance * weight for variance, weight in per_peer) / sum(weight for _, weight in per_peer)
        support = max(weight for _, weight in per_peer)
        return math.sqrt(max(_MIN_SCALE_LOG**2, support * local + (1 - support) * _UNTESTED_SCALE_LOG**2))


@dataclass(frozen=True)
class TransitionForecast:
    chip: str
    center_log: float
    scale_log: float
    weight: float
    gain: float


class LocalTransitionGoalModel:
    """Anchor at the measured start and adapt only each candidate's local response."""

    def __init__(self, calibration: Sequence[SteadyNode], reference: TransitionReference) -> None:
        if (len({(node.chip, node.domain, node.quality_scope) for node in calibration}) != 1
                or len({node.flow for node in calibration}) != len(calibration)):
            raise ValueError("Distinct settings from one chip and measurement definition required")
        chip, domain, quality = calibration[0].chip, calibration[0].domain, calibration[0].quality_scope
        if any(shape.chip == chip or (shape.domain, shape.quality_scope) != (domain, quality)
               for shape in reference.shapes):
            raise ValueError("Historical experts must exclude this chip and match its measurement definition")
        if len({shape.chip for shape in reference.shapes}) != len(reference.shapes):
            raise ValueError("One expert per historical chip required")
        self.nodes = {node.flow: node for node in calibration}
        self.reference = reference

    def scenarios(self, start: Flow, flows: Sequence[Flow]) -> dict[Flow, tuple[TransitionForecast, ...]]:
        if start not in self.nodes or any(not valid_flows(flow) for flow in flows):
            raise ValueError("A measured start and valid query flows are required")
        baseline = self.nodes[start]
        size = math.log(baseline.mean_ratio)
        base_error = baseline.standard_error / baseline.mean_ratio
        anchors = [node for flow, node in self.nodes.items() if flow != start]
        settings = np.asarray([start, *(node.flow for node in anchors), *flows])
        positions = _coordinates(settings)
        evidence_delta = positions[1:len(anchors) + 1] - positions[0]
        anchor_sizes = np.linalg.norm(evidence_delta, axis=1)
        changes = np.log([node.mean_ratio / baseline.mean_ratio for node in anchors])
        noise = np.hypot(base_error, [node.standard_error / node.mean_ratio for node in anchors])
        anchor_end = len(anchors) + 1
        candidates = [(donor.chip, donor(settings)) for donor in self.reference.shapes]
        result = {}
        for index, flow in enumerate(flows, start=anchor_end):
            if flow in self.nodes:
                node = self.nodes[flow]
                result[flow] = (TransitionForecast(node.chip, math.log(node.mean_ratio),
                                                 node.standard_error / node.mean_ratio, 1., 1.),)
                continue
            action = positions[index] - positions[0]
            action_size = np.linalg.norm(action)
            alignment = evidence_delta @ action / (anchor_sizes * action_size)
            # Adjacent secants can inform the same axis. An anchor across the start
            # has less influence because the two interval centers are farther apart.
            midpoint_gap = np.linalg.norm(evidence_delta - action, axis=1) / 2
            proximity = alignment**2 * np.exp(-2 * (midpoint_gap / np.maximum(anchor_sizes, action_size))**2)
            projection = (evidence_delta @ action) / anchor_sizes**2
            orthogonal = np.linalg.norm(action - projection[:, None] * evidence_delta, axis=1)
            beyond_anchor = np.maximum(0., np.abs(projection) - 1.)
            locality = np.exp(-.5 * ((orthogonal / anchor_sizes)**2 + beyond_anchor**2))
            forecasts, scores = [], []
            for chip, values in candidates:
                if not (math.isfinite(values[0]) and math.isfinite(values[index])):
                    continue
                scale = self.reference.scale(chip, positions[0], positions[index])
                known = np.isfinite(values[1:anchor_end])
                donor_changes = values[1:anchor_end][known] - values[0]
                real_changes = changes[known]
                variances = np.square(noise[known]) + scale**2
                relevance = proximity[known] / variances
                # Score the unadapted change on local evidence before fitting its gain.
                # A nonnegative gain cannot retrofit an expert with the wrong sign.
                loss = np.sum(relevance * (real_changes - donor_changes)**2)
                gain = max(0., (_GAIN_PRIOR_PRECISION + np.sum(relevance * donor_changes * real_changes))
                           / (_GAIN_PRIOR_PRECISION + np.sum(relevance * donor_changes**2)))
                # Keep the measured local secant. Its residual corrects only the
                # observed direction and tapers beyond the calibration span.
                trust = locality[known] * scale**2 / variances
                residual = real_changes - gain * donor_changes
                correction = np.sum(trust * projection[known] * residual) / max(1., trust.sum())
                scores.append(-math.log(scale) - .5 * loss / max(1., proximity[known].sum()))
                center = size + gain * (values[index] - values[0]) + correction
                forecasts.append((chip, center, math.hypot(base_error, scale), gain))
            weights = softmax(scores) if scores else ()
            result[flow] = tuple(TransitionForecast(chip, center, scale, float(weight), gain)
                                 for (chip, center, scale, gain), weight in zip(forecasts, weights))
        return result


def choose_local_transition_goal(model: LocalTransitionGoalModel, candidate_readbacks: Sequence[Flow], *,
                                 start: Flow, target_um: float, width_um: float,
                                 max_step_ul_min: float, tolerance_um: float) -> dict:
    """Rank one-move settings by the mixture's target-band score."""
    admissible = admissible_first_goals(
        model.nodes, candidate_readbacks, start=start, target_um=target_um,
        width_um=width_um, max_step_ul_min=max_step_ul_min, tolerance_um=tolerance_um)
    forecasts = model.scenarios(start, admissible)
    cutoff = DEFAULT_END_CORRECTION_WIDTHS

    def diameter(log_length: float) -> float:
        return equivalent_sphere_diameter_px(width_um * math.exp(log_length), width_um, width_um)

    band_log = [math.log(plug_length_px_from_equivalent_diameter(value, width_um, width_um) / width_um)
                if value > 0 else math.log(cutoff)
                for value in (target_um - tolerance_um, target_um + tolerance_um)]
    options = []
    for flow in admissible:
        valid = [item for item in forecasts[flow] if item.weight > 0 and item.center_log > math.log(cutoff)]
        if not valid:
            continue
        likely = max(valid, key=lambda item: item.weight)
        in_band_weight = 0.
        score = 0.
        for item in valid:
            sigma = max(item.scale_log, 1e-9)
            score += item.weight * (ndtr((band_log[1] - item.center_log) / sigma)
                                    - ndtr((band_log[0] - item.center_log) / sigma))
            if band_log[0] <= item.center_log <= band_log[1]:
                in_band_weight += item.weight
        lo = min(max(math.log(cutoff + 1e-10), item.center_log - item.scale_log) for item in valid)
        hi = max(item.center_log + item.scale_log for item in valid)
        nominal = diameter(likely.center_log)
        total_weight = sum(item.weight for item in valid)
        center = sum(item.weight * item.center_log for item in valid) / total_weight
        separation = sum(item.weight * (item.center_log - center)**2 for item in valid)
        noise = sum(item.weight * max(item.scale_log, _MIN_SCALE_LOG)**2 for item in valid)
        options.append(dict(flow=list(flow), oil_water_ratio=flow[0]/flow[1], total_ul_min=sum(flow),
                            predicted_um=nominal, sensitivity_span_um=[diameter(lo), diameter(hi)],
                            active_candidates=len(valid), moves=int(flow != start), band_score=float(score),
                            nominal_error_um=abs(nominal - target_um), nominal_in_band_weight=in_band_weight,
                            probe_discrimination=separation / noise,
                            experts=[dict(chip=item.chip, predicted_um=diameter(item.center_log),
                                          weight=item.weight, gain=item.gain) for item in valid]))
    if not options:
        return dict(status="unsupported", one_move_supported=False, flow=None, execute=False)
    within = [option for option in options if option["nominal_in_band_weight"] > .5]
    best = min(within or options, key=lambda option: (
        option["moves"] if within else 0, -option["band_score"], option["nominal_error_um"],
        option["oil_water_ratio"]))
    probe = None
    probe_reason = None
    if not within:
        unmeasured = [option for option in options if tuple(option["flow"]) not in model.nodes]
        disputed = [option for option in unmeasured if 0 < option["nominal_in_band_weight"] <= .5]
        if disputed:
            probe = max(disputed, key=lambda option: (option["probe_discrimination"], option["band_score"]))["flow"]
            probe_reason = "target_relevant_disagreement"
        else:
            # A supported verification measurement can be valuable when every
            # expert undershoots or overshoots the target band.
            hold = next((option for option in options if not option["moves"]), None)
            closer = [option for option in unmeasured if hold is not None
                      and option["nominal_error_um"] < hold["nominal_error_um"]
                      and option["band_score"] > hold["band_score"]]
            if closer:
                probe = max(closer, key=lambda option: (option["band_score"], -option["nominal_error_um"]))["flow"]
                probe_reason = "closer_supported_response"
    return dict(**best, status="predicted_in_band" if within else "closest_outside_band",
                one_move_supported=bool(within and best["moves"]), available_options=len(options),
                calibration_probe_flow=probe, calibration_probe_reason=probe_reason,
                execute=False, sensitivity_is_calibrated=False)
