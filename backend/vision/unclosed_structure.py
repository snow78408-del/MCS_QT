"""Identify a narrow axial structure whose end continues beyond the image."""
from __future__ import annotations

import math

import cv2
import numpy as np


def unclosed_axial_ranges(gray: np.ndarray) -> list[list[float]]:
    """Reject visible continuous ribbons, independently of the requested flow.

    This is only negative completeness evidence. It never invents droplet
    endpoints or calls an empty frame a no-droplet operating condition.
    """
    if gray.ndim != 2 or min(gray.shape) < 8 or not np.isfinite(gray).all():
        raise ValueError('finite original channel strip required')
    image=gray.astype(np.float32);height,width=image.shape
    vertical=cv2.GaussianBlur(image,(1,0),sigmaX=2.5,sigmaY=2.5)
    smooth=cv2.GaussianBlur(image,(0,0),.7)
    residual=image-smooth
    noise=max(.25,float(1.4826*np.median(abs(residual-np.median(residual)))))
    dark=((vertical-image)>=max(2.,4*noise)).astype(np.uint8)
    dark[:math.ceil(height*.2)]=0;dark[math.floor(height*.8):]=0
    dark=cv2.morphologyEx(dark,cv2.MORPH_CLOSE,np.ones((1,3),np.uint8))
    count,_,stats,_=cv2.connectedComponentsWithStats(dark)
    ranges=[]
    for x,y,w,h,area in stats[1:count]:
        if (w>=4*(height-1) and h<=max(3,.45*height) and area/w>=1.2
                and (x<=1 or x+w>=width-1)):
            ranges.append([float(max(0,x-.6*(height-1))),float(min(width-1,x+w+.6*(height-1)))])
    return ranges
