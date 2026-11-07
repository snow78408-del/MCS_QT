"""Add fixed, group-diverse training-image SAM probes; never use heldout labels."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import shutil

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.research_common import read_json,write_json,sha256,new_output,load_image
from tools.prepare_research_inputs import box_prompt
from tools.research_sam import propose


def run(dataset:Path,previous:Path,model:Path,output:Path,count:int=6):
    if not 1 <= count <= 54:
        raise ValueError('Expansion count must be 1..54')
    new_output(output)
    used=set();groups=set()
    for folder in sorted(previous.glob('sam_V*_box')):
        data=read_json(folder/'proposals.json')
        used.update(r['source']['sha256'] for r in data['entries'])
        groups.update(r['source']['group'] for r in data['entries'])
        shutil.copytree(folder,output/folder.name)
    selected=[]
    for r in read_json(dataset)['records']:
        group=r['date']+'/'+r['block']
        intervals=[(a,b) for a,b in r['intervals'] if 15<a<b<705]
        if r['split']!='train' or r['image_sha256'] in used or group in groups or not intervals:continue
        selected.append((r,group,intervals[0]));groups.add(group);used.add(r['image_sha256'])
        if len(selected)==count:break
    for r,group,(a,b) in selected:
        source=dict(id=r['id'],image=r['image'],sha256=r['image_sha256'],group=group,time_s=0.,split='train')
        image=load_image(source)
        clip=output/(r['id']+'_clip.json');write_json(clip,dict(frames=[source]))
        q=np.asarray(r['quad'],float);start,end=(q[0]+q[3])/2,(q[1]+q[2])/2
        prompts=dict(clip_sha256=sha256(clip),objects=[dict(object_id=1,frame_index=0,
            points=[(start+(end-start)*(a+b)/2/719).tolist()],labels=[1],source='historical coarse training endpoints; weak derived prompt, not human mask')])
        corners=np.array([q[0]+(q[1]-q[0])*f for f in (a/719,b/719)]+[q[3]+(q[2]-q[3])*f for f in (a/719,b/719)])
        path=box_prompt(output/(r['id']+'_prompts.json'),prompts,corners,image.shape)
        propose(clip,path,model,output/('sam_'+r['id']+'_box'))
    write_json(output/'expansion.json',dict(dataset_sha256=sha256(dataset),selected_ids=[r['id'] for r,_,_ in selected],
        requested_count=count,policy='First eligible train records, unique original hashes and date/block groups; fixed before evaluation.',human_labels=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['dataset','previous','model','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--count',type=int,default=6)
    a=p.parse_args();run(a.dataset,a.previous,a.model,a.output,a.count)
