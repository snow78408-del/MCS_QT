"""Compare optical decisions before and after the Tier 1 cleanup."""
from __future__ import annotations

import subprocess
import sys
from time import perf_counter
from types import ModuleType

import numpy as np

from backend.vision.default_recognition import load_yolo_bundle
from tools.analyze_chip2_pancake_metrology import OUTPUT as CHIP2, capture
from tools.batch1_metrology_generation import _complete, rectifier
from tools.chip2_pancake_calibration import CHIP2 as CASES
from tools.chip2_pancake_generation import gain, qualify_walls, summarize
from tools.offline_sprint_io import DEFAULT_REGISTRY, ROOT, digest, evenly_spaced, grayscale, manifest_rows, offline_models, read, scale, write


def _legacy_prepare():
    name = "backend.vision._archived_yolo"
    module = ModuleType(name)
    module.__package__ = "backend.vision"
    sys.modules[name] = module
    try:
        result = subprocess.check_output(["git", "show", "8717d36:backend/vision/yolo_recognition.py"], cwd=ROOT)
        exec(compile(result, "8717d36:backend/vision/yolo_recognition.py", "exec"), module.__dict__)
        return module.YoloReviewedRecognition.prepare
    finally:
        sys.modules.pop(name, None)


def run(output):
    from pathlib import Path

    offline_models(output)
    model, hashes = load_yolo_bundle(Path(read(DEFAULT_REGISTRY)["bundle"]), flow_direction="right_to_left")
    audit = read(CHIP2 / "generation_audit.json")["chip2"]
    factor = scale()[0]
    walls = {}
    for key in CASES:
        source = capture(key, "generation")
        rows = [r for r in manifest_rows(source) if (r["elapsed_s"] < 40. if key=="40_80"
                                                    else 126. <= r["elapsed_s"] < 178.)]
        batch = [grayscale(source/r["image"]) for r in evenly_spaced(rows,72 if key=="40_80" else 42)]
        check = qualify_walls([gain(img) for img in batch],factor,narrow_support=key=="40_80")
        _,_,_,warp,axial = rectifier(batch[0].shape,check["effective_walls"])
        previous = audit[key]
        lengths = []
        for row in previous["frames"]:
            raw=grayscale(source/row["image"])
            strip=warp(raw)
            intervals=_complete(model.predict(strip)["intervals"],strip.shape[1])
            if key=="50_20":
                intervals=[pair for pair in intervals if pair[1]<.73*strip.shape[1]]
            lengths.append([(b-a)*axial*factor for a,b in intervals])
        stats=summarize(lengths)
        walls[key]=dict(wall=check,previous_span_px=previous["walls"]["span_px"],
                        apparent=stats,previous_apparent_um=previous["arms"]["default"]["median"])
        print(key,check["status"],check["span_px"],stats["median"],flush=True)
    write(output/"chip2_wall_recheck.json",walls)

    source=capture("50_80","generation")
    sample=evenly_spaced(audit["50_80"]["frames"],40)
    first=grayscale(source/sample[0]["image"])
    _,_,_,warp,_=rectifier(first.shape,audit["50_80"]["walls"]["effective_walls"])
    before=_legacy_prepare()
    timings=[]
    if model.parameters["variant"]!="raw":
        raise ValueError("The commissioned baseline is not in raw mode")
    for i,row in enumerate(sample):
        path=source/row["image"]
        strip=warp(grayscale(path))
        result={}
        arms=(("before",lambda img: before(model,img)),("after",model.prepare))
        for name, prepare in (arms if i%2==0 else arms[::-1]):
            started=perf_counter()
            prepared=prepare(strip)
            value=model.review(strip,prepared)
            duration=(perf_counter()-started)*1000.
            accepted={tuple(pair) for pair in value["intervals"]}
            scores=[r["yolo_confidence"] for r in value["candidate_reviews"] if tuple(r["interval"]) in accepted]
            result[name]=dict(ms=duration,intervals=value["intervals"],confidence=scores,calls=value["model_calls"])
        a,b=result["before"],result["after"]
        if a["intervals"]!=b["intervals"] or a["confidence"]!=b["confidence"]:
            raise ValueError(f"Raw mode changed accepted endpoints or confidence on {path}")
        timings.append(dict(path=str(path),sha256=digest(path),**result))
    summary={arm:{q:float(np.quantile([row[arm]["ms"] for row in timings],p))
                  for q,p in (("P50_ms",.50),("P95_ms",.95))} for arm in ("before","after")}
    write(output/"raw_mode_latency.json",dict(summary=summary,frames=timings,model_hashes=hashes,bit_exact=True))
