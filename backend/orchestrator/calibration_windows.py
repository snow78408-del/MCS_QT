"""Pure calibration window decisions; no clocks, threads or device access."""
from __future__ import annotations

import math
from statistics import median

from ..pid_control import PlantCalibrationObservation


def calibration_median_drift_um(
    observations: list[PlantCalibrationObservation] | tuple[PlantCalibrationObservation, ...],
) -> float | None:
    if len(observations) < 3:
        return None
    edge_count = max(1, min(len(observations) // 2, max(2, len(observations) // 3)))
    early = median(item.diameter_um for item in observations[:edge_count])
    late = median(item.diameter_um for item in observations[-edge_count:])
    return abs(float(late) - float(early))

def calibration_effective_stability_tolerance_um(
    observations: list[PlantCalibrationObservation] | tuple[PlantCalibrationObservation, ...],
    configured_tolerance_um: float,
    pixel_to_micron: float = 0.0,
) -> float:
    values = [float(item.diameter_um) for item in observations]
    noise_sigma_um = 0.0
    if len(values) >= 3:
        differences = [current - previous for previous,current in zip(values,values[1:])]
        difference_center = float(median(differences))
        difference_mad = float(median(abs(value-difference_center) for value in differences))
        # First differences contain sqrt(2) times the independent sample
        # noise while largely removing slow drift.
        noise_sigma_um = 1.4826 * difference_mad / math.sqrt(2.0)
    return max(
        float(configured_tolerance_um),
        2.0 * max(0.0,float(pixel_to_micron)),
        2.0 * noise_sigma_um,
    )

def calibration_response_threshold_um(
    observations: list[PlantCalibrationObservation] | tuple[PlantCalibrationObservation, ...],
    minimum_response_um: float,
    pixel_to_micron: float,
) -> float:
    baseline_diameter = float(median(item.diameter_um for item in observations))
    deviations = [abs(item.diameter_um - baseline_diameter) for item in observations]
    robust_noise_threshold = (
        3.0 * 1.4826 * float(median(deviations)) if deviations else 0.0
    )
    return max(
        float(minimum_response_um),
        2.0 * max(0.0, float(pixel_to_micron)),
        robust_noise_threshold,
    )

def calibration_droplet_window_is_stable(
    observations: list[PlantCalibrationObservation],
    tolerance_um: float,
    pixel_to_micron: float = 0.0,
    noise_reference: list[PlantCalibrationObservation] | tuple[PlantCalibrationObservation, ...] | None = None,
) -> bool:
    """Detect drift using early/late droplet medians, not frame extremes."""
    drift_um = calibration_median_drift_um(observations)
    if drift_um is None:
        return False
    effective_tolerance_um = calibration_effective_stability_tolerance_um(
        noise_reference if noise_reference is not None else observations,
        tolerance_um,
        pixel_to_micron,
    )
    return float(drift_um) <= float(effective_tolerance_um)

def calibration_time_tail(
    observations: list[PlantCalibrationObservation], count: int, duration_s: float,
) -> list[PlantCalibrationObservation]:
    """Retain enough recent droplets to cover BOTH count and elapsed time."""
    if not observations:
        return []
    observations = sorted(observations, key=lambda item: item.capture_monotonic)
    start = max(0, len(observations) - count)
    cutoff = observations[-1].capture_monotonic - duration_s
    while start > 0 and observations[start].capture_monotonic > cutoff:
        start -= 1
    return observations[start:]

def calibration_response_decision(
    observations: list[PlantCalibrationObservation],
    *,
    baseline_diameter_um: float,
    response_threshold_um: float,
    stable_sample_count: int,
    minimum_observation_count: int,
    stability_tolerance_um: float,
    pixel_to_micron: float,
    noise_reference: tuple[PlantCalibrationObservation, ...],
    eligible_after: float | None = None,
    low_response_after: float | None = None,
    stability_duration_s: float = 0.0,
    confirmed_response_after: float | None = None,
) -> tuple[str | None, list[PlantCalibrationObservation]]:
    """Classify only a stable tail after the minimum droplet count.

    A stable sub-threshold tail is low response within the chosen horizon. An
    unstable tail is not a failure at the minimum count; callers keep
    collecting and reconsider after every new valid crossing droplet.
    """
    if len(observations) < int(minimum_observation_count):
        return None, []
    count = int(stable_sample_count)
    # A confirmed onset permits early completion, but the entire stable
    # window must be after that onset (and transaction completion).
    cutoff = eligible_after
    if confirmed_response_after is not None:
        cutoff = confirmed_response_after
    eligible = [item for item in observations if cutoff is None or (
        item.capture_monotonic >= cutoff and
        (item.sample_start_monotonic if item.sample_start_monotonic is not None else item.capture_monotonic) >= cutoff
    )]
    tail = calibration_time_tail(eligible, count, stability_duration_s)
    if not tail or tail[-1].capture_monotonic - tail[0].capture_monotonic < stability_duration_s:
        return None, []
    if len(tail) < count or not calibration_droplet_window_is_stable(
        tail,
        float(stability_tolerance_um),
        float(pixel_to_micron),
        noise_reference=noise_reference,
    ):
        return None, []
    steady_diameter = float(median(item.diameter_um for item in tail))
    if abs(steady_diameter - float(baseline_diameter_um)) >= float(response_threshold_um):
        return "detected_stable", tail
    if low_response_after is not None and tail[-1].capture_monotonic < low_response_after:
        return None, []
    return "below_detection_threshold", tail
