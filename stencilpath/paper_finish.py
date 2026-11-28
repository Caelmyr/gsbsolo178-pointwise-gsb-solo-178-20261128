"""Stencil paper residue, fixed neutral backing checks and repeated material samples."""
import numpy as np
from scipy.ndimage import label

from .colour import luminance_from_frame,rgb_lab
from .cover import share,summaries
from .spatial import read_polygon
from .stencil_window import box_for,box_members,original_grid
from .values import InputError,integer,rounded,value_range


def pale_limit(options):
    return value_range(options.get("paper_floor",.45),"Minimum observed backing light",.001,1.)


def patch_stats(light,valid,scope,limit):
    samples=light[scope&valid]
    median=float(np.median(samples)) if len(samples) else None
    return {"expected_paper_pixels":int(scope.sum()),"original_pixels":len(samples),
            "original_coverage":share(len(samples),scope.sum()),
            "pale_original_pixels":int(np.count_nonzero(samples>=limit)),
            "median_linear_light":rounded(median,7) if median is not None else None,
            "mean_absolute_departure":rounded(np.abs(samples-median).mean(),7) if median is not None else None}


def backing_patch(frame,options,bounds,title,saved=False):
    scope,outline=box_members(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    threshold=pale_limit(options)
    actual=scope&valid
    report={"title":title,"annotation":outline,"statistics":patch_stats(light,valid,scope,threshold),
            "legend":"Checks the neutral backing sheet in the actual filmed area."}
    if saved:
        report["guidance"]={"bounds_xyxy":bounds,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                            "scale_mm":frame.metadata.mm_per_pixel,"paper_floor":threshold}
    return report,{"main":np.where(actual,light,np.nan),"support":actual,"selection":actual&(light>=threshold),
                   "uncertain":scope&~valid}


def backing_ledger(frame,options):
    return backing_patch(frame,options,box_for(frame,options),"Backing sheet ledger",True)


def backing_repeat(frame,options):
    from .stencil_window import validated_bounds
    guide=options.get("backing_finding")
    if guide is None:
        return backing_patch(frame,options,box_for(frame,options),"Backing sheet repeat")
    if guide.get("grid")!=list(frame.shape) or guide.get("orientation")!=frame.metadata.orientation:
        raise InputError("Choose a capture on the original backing grid.")
    return backing_patch(frame,guide,validated_bounds(frame,guide.get("bounds_xyxy")),"Backing sheet repeat")


def band_quality(frame,options):
    bounds=box_for(frame,options)
    scope,outline=box_members(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    limit=pale_limit(options)
    depth=integer(options.get("band_px",10),"Backing sheet band depth",1,100)
    left,top,right,bottom=bounds
    rows=[]
    for y in range(top,bottom+1,depth):
        stop=min(y+depth,bottom+1)
        part=np.s_[y:stop,left:right+1]
        rows.append({"top":y,"bottom":stop-1,**patch_stats(light[part],valid[part],scope[part],limit)})
    observed=scope&valid
    return {
        "title":"Backing sheet bands","annotation":outline,
        "statistics":{"native_bands":len(rows),"observed_pixels":int(observed.sum())},
        "bands":rows,"legend":"Shows actual backing light groupings in fixed horizontal strips.",
    },{"main":np.where(observed,light,np.nan),"support":observed,"selection":observed&(light>=limit)}


def residual_islands(frame,options):
    outline,scope=read_polygon(options.get("points"),frame.shape)
    light,valid=luminance_from_frame(frame)
    actual=scope&valid
    limit=value_range(options.get("residue_limit",.22),"Dark material residue light limit",0.,1.)
    residue=actual&(light<=limit)
    groups,n=label(residue)
    threshold=integer(options.get("minimum_pixels",5),"Minimum residue group area",1,16000)
    table=summaries(groups,light,frame.metadata.mm_per_pixel,threshold,90)
    return {
        "title":"Dark paper residue groups","annotation":outline.tolist(),
        "statistics":{"native_pixels":int(actual.sum()),"residue_pixels":int(residue.sum()),
                      "connected_regions":n,"listed_regions":len(table)},
        "components":table,"legend":"Lists dark backing residues by connected native detector evidence.",
    },{"main":np.where(actual,light,np.nan),"support":actual,
        "selection":np.isin(groups,[item["patch"] for item in table]),"uncertain":scope&~valid}


def pigment_cells(frame,options):
    outline,scope=read_polygon(options.get("points"),frame.shape)
    actual=scope&frame.valid
    lab=rgb_lab(frame.rgb)
    side=integer(options.get("cell_px",14),"Material colour cell width",3,120)
    map_plane=np.full(frame.shape,np.nan)
    rows=[]
    for y in range(0,frame.shape[0],side):
        for x in range(0,frame.shape[1],side):
            part=np.s_[y:y+side,x:x+side]
            keep=actual[part]
            values=lab[part][keep]
            if not len(values):
                continue
            median=np.median(values,axis=0)
            map_plane[part][keep]=median[0]
            rows.append({"left":x,"top":y,"original_pixels":len(values),
                         "median_lab":[rounded(element,7) for element in median]})
    return {
        "title":"Backing pigment cells","annotation":outline.tolist(),
        "statistics":{"colour_cells":len(rows),"original_grid_pixels":int(actual.sum())},
        "cells":rows,"legend":"Fixed material colour cells never treat transparent detector gaps as pigment.",
    },{"main":map_plane,"support":actual,"selection":actual}


def backing_change(first,second,options):
    original_grid(first,second)
    outline,scope=read_polygon(options.get("points"),first.shape)
    a,va=luminance_from_frame(first)
    b,vb=luminance_from_frame(second)
    both=scope&va&vb
    image=np.where(both,b-a,np.nan)
    threshold=value_range(options.get("paper_change_limit",.10),"Visible backing change limit",.001,1.)
    plus=both&(image>=threshold)
    minus=both&(image<=-threshold)
    return {
        "title":"Paired backing sheet condition","annotation":outline.tolist(),
        "statistics":{"paired_original_pixels":int(both.sum()),"original_coverage":share(both.sum(),scope.sum()),
                      "brightened_original_pixels":int(plus.sum()),"darkened_original_pixels":int(minus.sum()),
                      "mean_native_difference":rounded(image[both].mean(),7) if both.any() else None},
        "legend":"Compares actual backing light with independent darkening and brightening layers.",
    },{"main":image,"support":both,"selection":plus,"unusual":minus,"uncertain":scope&~both}
