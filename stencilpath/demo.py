"""Procedural paper stencil plans, the black backing, and photographed cutouts."""
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw

from .frame import Frame, Scene

WIDTH, HEIGHT = 466, 288
TRAINING_SOURCE = "stencilpath-papercut-k6-v1"
TRAINING_LABEL = "K-6 · Paper stencil and cutout exposures"


def stencil_picture(index):
    y,x=np.indices((HEIGHT,WIDTH))
    sheet=(x>=42)&(x<=421)&(y>=35)&(y<=252)
    hole=(x>=94)&(x<=367)&(y>=78)&(y<=194)
    left=(x>=160)&(x<=193)&(y>=110)&(y<=156)
    right=(x>=269)&(x<=302)&(y>=108)&(y<=153)
    upper=(x>=165)&(x<=172)&(y>=76)&(y<=115)
    middle=(x>=189)&(x<=271)&(y>=130)&(y<=136)
    lower=(x>=286)&(x<=296)&(y>=151)&(y<=198)
    paper=sheet&~hole | left | right
    if index==1:
        paper |= upper | middle
    if index==2:
        paper |= upper | lower
    if index==3:
        paper=sheet & ~(((x-96)**2+(y-170)**2)<100)
    texture=1.8*np.sin((x+y)/9)+2*np.cos(y/15)+1.8*np.sin(x/3)
    pixels=np.full((HEIGHT,WIDTH,3),[56,58,54],dtype=float)
    pixels[paper]=[215,207,178]
    pixels[paper]+=texture[paper,None]
    edge=hole&~paper
    pixels[edge]+=1.6*np.cos(x[edge,None]/8)
    for center,color in ((67,[47,101,160]),(379,[179,94,67]),(399,[109,142,111])):
        pixels[(abs(x-center)<8)&(y>=50)&(y<=61)]=color
    image=Image.fromarray(np.rint(np.clip(pixels,0,255)).astype(np.uint8))
    draw=ImageDraw.Draw(image)
    draw.text((81,51),"K-6 / NATIVE PAPER STENCIL",fill=(61,58,45))
    draw.text((115,220),"ENTRY                          EXIT",fill=(61,58,45))
    return np.asarray(image)


def survey_frames():
    time=datetime(2026,11,28,9,0,tzinfo=timezone.utc)
    names=("K-6 · Stencil plan","K-6 · Cut stencil","K-6 · Alternative cutout","K-6 · Neutral backing")
    output=[]
    for index,name in enumerate(names):
        mask=np.ones((HEIGHT,WIDTH),dtype=bool)
        if index in (1,2):
            mask[225:229,62+index*12:70+index*12]=False
        kind="stencil-plan" if index==0 else "cut-stencil" if index in (1,2) else "backing-sheet"
        meta=Scene.read({"name":name,"captured_at":(time+timedelta(minutes=index*5)).isoformat(),
            "orientation":"upright","light_mode":"reflected","instrument":"K-6 light-table camera",
            "specimen_kind":kind,"specimen_part":"stencil-window","mm_per_pixel":.025,
            "notes":"Procedural stencil and photographic shadow on a fixed detector grid."},synthetic=True)
        output.append(Frame(stencil_picture(index),mask,meta))
    return output
