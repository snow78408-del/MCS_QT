"""Frozen candidate-completeness development, flow-group selection and reused evaluation."""
from __future__ import annotations

import argparse
import base64
import html
from pathlib import Path
import sys
import numpy as np
import cv2

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.vision.completeness import completeness_features,CompletenessVerifier
from tools.precision_vision_lab import ContextPhaseModel,phase_features,intervals_from_probability,aggregate,paired_length_errors
from tools.endpoint_precision_review import read,write,sha,endpoint_errors
from tools.replay_bo_measurement import match_intervals
from backend.vision.rectified_roi import rectify_channel_frame
from tools.strip_endpoint_review import validate


def iou(pair,other):
    a,b=pair;c,d=other
    return max(0.,min(b,d)-max(a,c))/max(1.,max(b,d)-min(a,c))


def load_image(source):
    if sha(Path(source["image"]))!=source["image_sha256"]:
        raise ValueError("Human source image changed")
    return rectify_channel_frame(cv2.imread(source["image"],0),source["walls"])


def label_candidates(proposals,answer):
    truth=[o["interval"] for o in answer["objects"] if o["kind"]=="complete"]
    uncertain=[o["interval"] for o in answer["objects"] if o["kind"]!="complete"]
    labels=[]
    for pair in proposals:
        if any(iou(pair,p)>0 for p in uncertain):labels.append(None);continue
        best=max((iou(pair,p) for p in truth),default=0.)
        labels.append(1 if best>=.5 else 0 if best<.2 else None)
    return labels


def run(a):
    if a.output.exists():raise ValueError("Refusing overwrite")
    cv2.setNumThreads(1)
    phase=ContextPhaseModel.load(a.phase/"phase_context.pt")
    threshold=read(a.phase/"frozen_model.json")["threshold"]
    if sha(a.phase/"phase_context.pt")!=read(a.phase/"frozen_model.json")["model_sha256"]:
        raise ValueError("Frozen phase weights changed")
    sources=read(a.training/"merged_sources.json");answers=read(a.training/"merged_answers.json")
    pairs=list(zip(sources,answers))
    # The first 28-image answers are development data now. The latest (6) is not fit.
    prior=read(a.previous_answers)
    if validate(prior,read(a.previous/"blank_answers.json"))["status"]!="ready_to_score":
        raise ValueError("Incomplete development annotations")
    pairs.extend((dict(e["source"],id=e["id"]),r) for e,r in zip(read(a.previous/"key_keep_closed.json"),prior["images"]))
    cases=[]
    for source,answer in pairs:
        if source["id"]!=answer["id"]:raise ValueError("Annotation mapping mismatch")
        if answer["frame_status"]=="uncertain":continue
        gray=load_image(source)
        proposals=intervals_from_probability(phase.predict(phase_features(gray)),gray.shape[0],threshold)
        labels=label_candidates(proposals,answer)
        examples=[(completeness_features(gray,p),label) for p,label in zip(proposals,labels) if label is not None]
        cases.append(dict(id=source["id"],q1=source["q1"],gray=gray,proposals=proposals,examples=examples,
            truth=[o["interval"] for o in answer["objects"] if o["kind"]=="complete"],
            status=answer["frame_status"],image_sha256=source["image_sha256"]))

    def fit(cases):
        x,y,w=[],[],[]
        for c in cases:
            for feat,label in c["examples"]:
                x.append(feat);y.append(label);w.append(1/len(c["examples"]))
        return CompletenessVerifier.fit(x,y,w,regularization=.1)

    choices=(.5,.6,.7,.8,.9)
    held=[]
    for flow in sorted({c["q1"] for c in cases}):
        model=fit([c for c in cases if c["q1"]!=flow])
        for c in [c for c in cases if c["q1"]==flow]:
            assessments=model.assess(c["gray"],c["proposals"])
            for t in choices:
                selected=[r["interval"] for r in assessments if r["status"]!="truncated" and r["probability_complete"]>=t]
                held.append(dict(id=c["id"],q1=flow,threshold=t,status=c["status"],
                    **match_intervals(selected,c["truth"]),endpoint_errors_px=endpoint_errors(selected,c["truth"])))
        print(f"Q{flow:g}: completeness verifier group held out",flush=True)
    selection=[dict(threshold=t,**aggregate([r for r in held if r["threshold"]==t])) for t in choices]
    # Fixed explicit application cost: false accepts cost 3, misses 1.
    best=min(selection,key=lambda s:3*s["fp"]+s["fn"])
    model=fit(cases);model.threshold=best["threshold"]
    a.output.mkdir(parents=True)
    model.save(a.output/"completeness.npz")
    write(a.output/"freeze.json",dict(training_images=len(cases),training_objects=sum(len(c["examples"]) for c in cases),
        training_positives=sum(label==1 for c in cases for _,label in c["examples"]),
        training_negatives=sum(label==0 for c in cases for _,label in c["examples"]),
        training_image_sha256=[c["image_sha256"] for c in cases],threshold=model.threshold,selection=selection,
        feature_generator_training_overlap=True,
        cv_note="Verifier flow-group holdout conditional on fixed phase generator trained on some development images; not end-to-end blind CV",
        latest_answers_used_to_fit=False,model_sha256=sha(a.output/"completeness.npz"),
        implementation_sha256=sha(Path(__file__)),
        completeness_sha256=sha(Path(__file__).resolve().parents[1]/"backend/vision/completeness.py"),control_authorized=False))
    # Only now read the reused latest benchmark labels.
    evaluation=read(a.answers)
    if validate(evaluation,read(a.package/"blank_answers.json"))["status"]!="ready_to_score":raise ValueError("Incomplete evaluation")
    rows=[];gallery=[];training_hashes={c["image_sha256"] for c in cases}
    for entry,answer in zip(read(a.package/"key_keep_closed.json"),evaluation["images"]):
        source=entry["source"]
        if source["image_sha256"] in training_hashes:raise ValueError("Evaluation image trained")
        gray=load_image(source);truth=[o["interval"] for o in answer["objects"] if o["kind"]=="complete"]
        proposals=source["predictions"]["context"]
        assessments=model.assess(gray,proposals)
        selected=[r["interval"] for r in assessments if r["status"]=="complete_candidate"]
        for method,pred in (("context",proposals),("verified_context",selected),("conservative",source["predictions"]["conservative"])):
            rows.append(dict(id=entry["id"],q1=source["q1"],method=method,status=answer["frame_status"],
                truth=truth,intervals=pred,**match_intervals(pred,truth),endpoint_errors_px=endpoint_errors(pred,truth)))
        image=cv2.resize(cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
        for intervals,colour in ((truth,(255,210,0)),(selected,(0,255,0))):
            for left,right in intervals:cv2.rectangle(image,(round(left*2),0),(round(right*2),image.shape[0]-1),colour,1)
        ok,png=cv2.imencode('.png',image);assert ok
        gallery.append(f'<p>{entry["id"]} Q{source["q1"]}: '+html.escape(str([(round(r["probability_complete"],3),r["status"]) for r in assessments]))
            +'</p><img style="max-width:100%" src="data:image/png;base64,'+base64.b64encode(png).decode('ascii')+'">')
    summary=[dict(method=m,**aggregate([r for r in rows if r["method"]==m])) for m in ('context','verified_context','conservative')]
    result=dict(summary=summary,images=rows,paired=paired_length_errors(rows),control_authorized=False,
        evaluation_answers_sha256=sha(a.answers),latest_answers_used_to_fit=False,
        note="Latest benchmark errors motivated this study; reused evaluation, not a fresh blind test. Reject labels mean unmatched human-complete candidates, not confirmed liquid threads.")
    write(a.output/"results.json",result);write(a.output/"training_oof.json",held)
    (a.output/"report.html").write_text('<meta charset="utf-8"><h1>完整性判别离线比较</h1><p>'+result["note"]+'</p><pre>'
        +html.escape(str(summary))+'</pre>'+''.join(gallery),encoding='utf-8')
    print(str(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('phase','training','previous','previous-answers','package','answers','output'):
        p.add_argument('--'+name,type=Path,required=True)
    run(p.parse_args())
