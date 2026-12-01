"""Apply private endpoint calibration in synchronous and staged recognition."""

from __future__ import annotations

import copy

from .endpoint_calibration import EndpointCalibration
from .endpoint_shadow import bound_endpoint_proposals


class CalibratedRecognition:
    """Compose a detector/reviewer and an explicit private optical correction.

    The base model's reviews remain attached to its original proposals. The
    correction has separate trace records and never claims a second DINO call.
    Source-frame checks and worker epochs remain owned by the base model.
    """

    def __init__(self, base, calibration: EndpointCalibration, *, context_id: str) -> None:
        if context_id != calibration.metadata["context_id"]:
            raise ValueError("Calibration context differs from the installed recognition context")
        self.base, self.calibration, self.context_id = base, calibration, context_id
        self.metadata = dict(base.metadata, endpoint_calibration_context=context_id)
        self.measurement_coordinates = getattr(base, "measurement_coordinates", "rectified_index")

    def new_session(self):
        base = self.base.new_session() if callable(getattr(self.base, "new_session", None)) else self.base
        return CalibratedRecognition(base, self.calibration, context_id=self.context_id)

    def predict(self, gray, *, ignored_ranges=()) -> dict:
        return self._apply(gray, self.base.predict(gray, ignored_ranges=ignored_ranges), ignored_ranges)

    def prepare(self, gray, *, ignored_ranges=()):
        prepared = self.base.prepare(gray, ignored_ranges=ignored_ranges)
        return dict(prepared, private_calibration_ignored_ranges=[list(p) for p in ignored_ranges])

    def review(self, gray, prepared):
        return self._apply(gray, self.base.review(gray, prepared), prepared["private_calibration_ignored_ranges"])

    def review_many(self, frames, prepared_frames, *, encoder_batch_size: int = 16):
        results = self.base.review_many(frames, prepared_frames, encoder_batch_size=encoder_batch_size)
        return [self._apply(gray, result, prepared['private_calibration_ignored_ranges'])
                for gray, result, prepared in zip(frames, results, prepared_frames)]

    def feedback_context_current(self, prepared):
        method = getattr(self.base, "feedback_context_current", None)
        return method(prepared) if callable(method) else prepared is not None

    def reset_feedback(self, *, keep_parameters=False):
        method = getattr(self.base, "reset_feedback", None)
        if callable(method):
            return method(keep_parameters=keep_parameters)

    def commit_feedback(self, prepared, result):
        method = getattr(self.base, "commit_feedback", None)
        if not callable(method):
            return dict(committed=False, reason="no_base_feedback")
        original = dict(result, intervals=result.get("precalibration_intervals", result["intervals"]))
        return method(prepared, original)

    def _apply(self, gray, result, ignored_ranges):
        result = copy.deepcopy(result)
        pairs = result["intervals"]
        eligible = [
            p
            for p in pairs
            if 0 < p[0] < p[1] < gray.shape[1] - 1 and not any(min(p[1], b) > max(p[0], a) for a, b in ignored_ranges)
        ]
        corrected = self.calibration.predict(gray, eligible, context_id=self.context_id)
        accepted = []
        for old, new, review in zip(eligible, corrected["intervals"], corrected["reviews"]):
            masked = any(min(new[1], b) > max(new[0], a) for a, b in ignored_ranges)
            if masked:
                review.update(
                    interval=list(old),
                    applied_shift_px=[0.0, 0.0],
                    bounded_fallback=True,
                    fallback_reason="calibration_intersects_ignored_range",
                )
            accepted.append(list(old) if masked else new)
        bounded = bound_endpoint_proposals(eligible, accepted, gray.shape[1], max_shift_px=0.3 * (gray.shape[0] - 1))
        if 'detected_intervals' in result:
            detected = result['detected_intervals']
            proposals = {tuple(old): list(new) for old, new in zip(eligible, bounded)}
            all_bounded = bound_endpoint_proposals(detected,
                [proposals.get(tuple(pair), list(pair)) for pair in detected], gray.shape[1],
                max_shift_px=0.3 * (gray.shape[0] - 1))
            by_original = {tuple(old): list(new) for old, new in zip(detected, all_bounded)}
            bounded = [by_original[tuple(pair)] for pair in eligible]
            result['precalibration_detected_intervals'] = detected
            result['detected_intervals'] = [by_original[tuple(pair)] for pair in detected]
        for new, final, old, review in zip(accepted, bounded, eligible, corrected["reviews"]):
            if list(final) != list(new):
                review.update(
                    interval=list(final),
                    applied_shift_px=[final[0] - old[0], final[1] - old[1]],
                    bounded_fallback=True,
                    fallback_reason="neighbor_fallback",
                )
        # Boundary candidates are not turned into complete feedback objects.
        result["intervals"] = [list(p) for p in bounded]
        result["endpoint_calibration_excluded"] = [p for p in pairs if p not in eligible]
        result["precalibration_intervals"] = pairs
        result["endpoint_calibration_reviews"] = corrected["reviews"]
        result["endpoint_calibration_context"] = self.context_id
        result["endpoint_calibration_validation"] = self.calibration.metadata
        error = self.calibration.metadata.get('validation_log_length_error_rms')
        if error is not None and len(self.calibration.metadata['training_source_sha256']) >= 3:
            import math
            result['optical_error_model'] = dict(relative_length_allowance=math.expm1(error),
                statistic='private_leave_one_original_out_log_length_rms', context_id=self.context_id,
                training_source_sha256=self.calibration.metadata['training_source_sha256'],
                physical_accuracy_validated=False)
        calls = result.setdefault("model_calls", {})
        calls["private_endpoint_calibration"] = int(bool(eligible))
        if eligible:
            result.setdefault("models_executed", []).append("private_endpoint_calibration")
        result["interval_source"] = "private_calibrated_" + result.get("interval_source", "reviewed_recognition")
        result["physical_measurement_accepted"] = False
        result["control_authorized"] = False
        return result
