"""Offline workpoint-margin, crossing-statistics and timestamp-spectrum evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.optimization.interior_workpoint import rank_interior_workpoints
from backend.vision.crossing_statistics import CrossingStatistics
from backend.vision.fluctuation_spectrum import cadence_blocks, spectrum_diagnostic
from tools.endpoint_precision_review import read, write, sha
from tools.range_noisy_search_lab import config, truth


def workpoint_trials() -> list[dict]:
    """Oracle labels isolate the selection policy, separate from map uncertainty."""
    cfg = config()
    grid = np.array([[x, y] for x in np.arange(40., 100.1, 2.5) for y in np.arange(10., 25.1, 1.25)])
    rows = []
    for scenario in ("stable", "islands", "sharp_quality_boundary"):
        def evaluate(points):
            values = truth(points, scenario)
            if scenario == "sharp_quality_boundary":
                # Fixed stress case: exact-size point lies close to a quality
                # transition, while other in-tolerance points remain available.
                from scipy.special import expit
                values[...,1] = 2. + 9.*expit((np.asarray(points)[...,0]-65.3)/.15)
            return values
        outcome = evaluate(grid)
        labels = np.where((abs(outcome[:, 0] - 70.) <= cfg.diameter_tolerance_um)
                          & (outcome[:, 1] <= cfg.maximum_diameter_cv_percent), "model_supported", "model_rejected")
        for p1, p2 in ((.5, .2), (1., .25), (2., .5)):
            selection = rank_interior_workpoints(cfg, grid, labels, outcome[:, 0],
                perturbation_ul_min=(p1, p2), grid_step_ul_min=(2.5, 1.25))
            valid = np.flatnonzero(labels == "model_supported")
            # Predeclared comparison starts in the large-Q1 side, then chooses
            # closest diameter; ties favour the current working region.
            reference = np.array([90., 20.])
            baseline = min(valid, key=lambda i: (round(abs(outcome[i, 0] - 70.), 8),
                                                 np.linalg.norm(grid[i] - reference)))
            for method, point in (("size_only", grid[baseline]),
                                  ("interior_margin", None if selection["selected"] is None else
                                   np.array([selection["selected"]["q1"], selection["selected"]["q2"]]))):
                if point is None:
                    rows.append(dict(scenario=scenario, method=method, perturbation=[p1,p2],
                                     point=None, reason="No grid support covers declared disturbance"))
                    continue
                errors = []
                for seed in (7, 17, 27):
                    rng = np.random.default_rng(seed)
                    perturbed = point + rng.uniform(-1, 1, (1000, 2)) * [p1, p2]
                    y = evaluate(perturbed)
                    qualified = ((abs(y[:, 0]-70.) <= cfg.diameter_tolerance_um)
                                 & (y[:, 1] <= cfg.maximum_diameter_cv_percent)
                                 & (perturbed[:, 0] >= cfg.q1_min) & (perturbed[:, 0] <= cfg.q1_max)
                                 & (perturbed[:, 1] >= cfg.q2_min) & (perturbed[:, 1] <= cfg.q2_max)
                                 & (perturbed[:, 0]-perturbed[:, 1] >= cfg.min_q1_q2_gap)
                                 & (perturbed[:, 0] >= 2 * perturbed[:, 1])
                                 & (perturbed.sum(axis=1) <= cfg.total_flow_max))
                    errors.append(float(qualified.mean()))
                rows.append(dict(scenario=scenario, method=method, perturbation=[p1,p2], point=point.tolist(),
                    mean_qualified_fraction=float(np.mean(errors)), fractions=errors,
                    selected_margin=selection["selected"]["perturbation_margin"] if method == "interior_margin" else None,
                    synthetic_only=True, real_regime_verified=False))
    return rows


def crossing_trials() -> list[dict]:
    rows = []
    for interval_s in (.01, .05, .5):
        stats = CrossingStatistics(gate_x=270., maximum_speed_px_s=210., bound_source="synthetic210px/s upper bound")
        measured = []
        for index, t in enumerate(np.arange(0., 4. + interval_s / 2, interval_s)):
            centers = np.arange(-800., 1200., 80.) + 200.*t
            pairs = [(float(c-20),float(c+20)) for c in centers if 20 < c < 520]
            result = stats.update(float(t), pairs, view_id="synthetic", phase_accepted=True)
            measured.extend(result["events"])
        rows.append(dict(interval_s=interval_s, frame_rate_hz=1/interval_s,
            frame_candidate_count=result["diagnostic_frame_candidates"], qualified_image_crossings=result["total_qualified_image_crossings"],
            expected_true_gate_crossings=10, ambiguous_steps=result["ambiguous_steps"],
            physical_generated_count=None, synthetic_only=True))
    return rows


def run(a: argparse.Namespace) -> None:
    if a.output.exists():
        raise ValueError("Refusing overwrite")
    a.output.mkdir(parents=True)
    write(a.output/"workpoint_trials.json", dict(runs=workpoint_trials(), synthetic_only=True,
        note="Known synthetic labels isolate margin selection; does not validate real stable-region inference."))
    write(a.output/"crossing_trials.json", dict(runs=crossing_trials(), hardware_requested=False))
    previous = a.experiments / "offline_completion_20261107_v2/vision_v2"
    provenance = read(previous/"workpoint_evidence.json")
    cached_hash = {int(r["q1"]):r for r in provenance["source_provenance"]}
    correction = a.experiments / "flow_scan_20261105_preparation/offline_correction_20261105"
    registry = read(correction.parent/"seven_flow_capture_completion.json")
    admitted = {(str(Path(r["directory"])),s["label"]) for r in registry["selected_completed_runs"]
                for s in r["stages"] if r["stop_verified"]}
    source_hashes = {str(previous/"workpoint_evidence.json"):sha(previous/"workpoint_evidence.json"),
                     str(correction.parent/"seven_flow_capture_completion.json"):sha(correction.parent/"seven_flow_capture_completion.json")}
    spectra, summaries, proxy_rows = [], [], []
    for q1 in (40,50,60,70,80,90,100):
        path = correction/f"range_repeated_20261106_v1/Q{q1}"
        meta = read(path/"cache_complete.json")
        if (str(Path(meta["source_run"])),f"S{q1}") not in admitted:
            raise ValueError("Raw cache not from selected completed post-pump stage")
        if sha(path/"strips.npy") != cached_hash[q1]["cache_sha256"]:
            raise ValueError("Previously audited strip cache changed")
        if sha(Path(meta["source_run"])/"frame_manifest.ndjson") != meta["manifest_sha256"]:
            raise ValueError("Original capture manifest changed")
        frames = read(path/"frames.json")
        strips = np.load(path/"strips.npy",mmap_mode="r",allow_pickle=False)
        if list(strips.shape) != meta["shape"] or len(frames) != len(strips):
            raise ValueError("Raw cache coverage changed")
        times = np.array([r["elapsed_s"] for r in frames])
        host = np.array([r["host_monotonic_s"] for r in frames])
        if not np.allclose(host-host[0],times-times[0],rtol=0,atol=1e-6):
            raise ValueError("Elapsed time is inconsistent with stored host monotonic clock")
        modes = [bool(r["burst"]) for r in frames]
        h,w = strips.shape[1:]
        local, brightness = [], []
        for start in range(0,len(strips),128):
            batch = np.asarray(strips[start:start+128],np.float32)
            upper = batch[:,max(1,int(.1*h)):max(2,int(.25*h))].mean(axis=1)
            lower = batch[:,int(.75*h):max(int(.75*h)+1,int(.9*h))].mean(axis=1)
            center = batch[:,int(.35*h):max(int(.35*h)+1,int(.65*h))].mean(axis=1)
            signal = center-.5*(upper+lower)
            local.extend(signal[:,int(.7*w):int(.7*w)+20].mean(axis=1))
            brightness.extend(batch.mean(axis=(1,2)))
        local,brightness = np.asarray(local),np.asarray(brightness)
        blocks = cadence_blocks(times,modes)
        for number,(start,stop) in enumerate(blocks):
            for name,values in (("local_phase_contrast",local),("whole_strip_brightness",brightness)):
                result = spectrum_diagnostic(times[start:stop],values[start:stop])
                result.update(q1=q1,q2=20,block=number,start_s=float(times[start]),stop_s=float(times[stop-1]),
                              acquisition_mode="100Hz_burst" if modes[start] else "20Hz_base",signal=name)
                spectra.append(result)
        summaries.append(dict(q1=q1,q2=20,raw_frames=len(frames),blocks=len(blocks),
            optical_contrast_brightness_correlation=float(np.corrcoef(local,brightness)[0,1]),
            source_cache_sha256=cached_hash[q1]["cache_sha256"],manifest_sha256=meta["manifest_sha256"],
            clock="stored host_monotonic_s-derived elapsed_s; hardware clock accuracy not independently certified"))
        # The proxy series is retained at actual timestamps for transparent re-analysis.
        np.savez_compressed(a.output/f"Q{q1}_optical_proxies.npz",time_s=times,local_phase_contrast=local,
                            whole_strip_brightness=brightness,burst=np.asarray(modes))
        print(f"Q{q1}: {len(frames)} frames, {len(blocks)} cadence blocks, spectra retained",flush=True)
    # Existing one-second measurements remain a separate time scale. An absent
    # candidate leaves a missing size; it is never zero-filled as a diameter.
    import json
    samples = [json.loads(line) for line in (previous/"sampled_frames.ndjson").read_text(encoding="utf-8").splitlines()]
    size_spectra, identity = [], []
    for q1 in (40,50,60,70,80,90,100):
        rows = [r for r in samples if r["q1"]==q1]
        values = [float(np.median(r["conditional_diameters_um"])) if r["conditional_diameters_um"] else np.nan for r in rows]
        s = spectrum_diagnostic([r["time_s"] for r in rows],values)
        size_spectra.append(dict(q1=q1,domain="conditional equivalent diameter, 1Hz sampled frame median",**s))
        tracks = CrossingStatistics(gate_x=270.)
        for row in rows:
            observed = tracks.update(row["time_s"],row["conservative_intervals"],view_id=f"Q{q1}",phase_accepted=False)
        identity.append(dict(q1=q1,diagnostic_frame_candidates=observed["diagnostic_frame_candidates"],
            qualified_image_crossings=observed["total_qualified_image_crossings"],
            physical_generated_count=None,reason="No independently qualified motion bound or live phase authority"))
    write(a.output/"spectral_results.json",dict(raw_frames=sum(r["raw_frames"] for r in summaries),stages=summaries,
        optical_spectra=spectra,size_spectra=size_spectra,source_sha256=source_hashes,
        hardware_requested=False,pump_cause_identified=False,
        note="Fixed-input optical proxy diagnostics. Cadence regimes split; no interpolation, uniform FFT, or droplet-frequency/pump-frequency equivalence assumed. 10s command interval is illustrative, not identified control bandwidth."))
    write(a.output/"actual_crossing_status.json",identity)
    write(a.output/"implementation.json",dict(source_sha256={p:sha(Path(__file__).resolve().parents[1]/p) for p in (
        "backend/optimization/interior_workpoint.py","backend/vision/crossing_statistics.py",
        "backend/vision/fluctuation_spectrum.py","tools/remaining_literature_lab.py")},
        production_defaults_changed=False,formal_calibration_exported=False))
    print("Workpoint, crossing and spectral diagnostics saved",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experiments',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args())
