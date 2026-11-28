"""Stationary stencil blueprint scans and independent native cut opening measurements."""
from collections import deque

import numpy as np
from scipy.ndimage import binary_erosion, label

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, rectangle
from .values import InputError, integer, rounded, sequence, value_range


def box_for(frame, options):
    height, width = frame.shape
    ys, xs = rectangle(options.get("points") or [[width*.19,height*.24],[width*.79,height*.79]], frame.shape)
    return [int(xs.start),int(ys.start),int(xs.stop)-1,int(ys.stop)-1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    region = np.zeros(shape,dtype=bool)
    region[top:bottom+1,left:right+1] = True
    outline = [[left,top],[right,top],[right,bottom],[left,bottom]]
    return region, outline


def original_grid(current, source):
    if current.shape != source.shape or current.metadata.orientation != source.metadata.orientation:
        raise InputError("Use stencil exposures on the same detector raster and orientation.")
    if abs(current.metadata.mm_per_pixel/source.metadata.mm_per_pixel-1) > .005:
        raise InputError("Use the pixel spacing of the saved stencil geometry.")


def validated_bounds(frame, raw):
    left,top,right,bottom=sequence(raw,"Saved stencil bounds",4,4)
    height,width=frame.shape
    left=integer(left,"Original left",0,width-1)
    top=integer(top,"Original top",0,height-1)
    right=integer(right,"Original right",left,width-1)
    bottom=integer(bottom,"Original bottom",top,height-1)
    return [left,top,right,bottom]


def ports_for(frame, bounds, options):
    left,top,right,bottom=bounds
    row=int(round((top+bottom)/2))
    raw=options.get("ports") or [[left+3,row],[right-3,row]]
    points=image_points(raw,frame.shape,"Stencil entry and exit",2,2)
    ports=np.rint(points).astype(int).tolist()
    if ports[0]==ports[1] or not all(left<=x<=right and top<=y<=bottom for x,y in ports):
        raise InputError("Entry and exit must be separate original pixels inside the stencil window.")
    return ports


def native_mask(frame, bounds, options):
    scope,_=box_members(frame.shape,bounds)
    light,valid=luminance_from_frame(frame)
    actual=scope&valid
    limit=value_range(options.get("open_limit",.28),"Maximum native open luminance",0.,1.)
    opening=actual&(light<=limit)
    paper=actual&~opening
    return light,scope,actual,opening,paper,limit


def route_centers(aperture, ports, side):
    fits=binary_erosion(aperture,structure=np.ones((side,side),dtype=bool),border_value=0)
    start,end=map(tuple,ports)
    x,y=start
    xx,yy=end
    if not (fits[y,x] and fits[yy,xx]):
        return fits,[]
    height,width=fits.shape
    previous={start:None}
    found=deque([start])
    while found and end not in previous:
        x,y=found.popleft()
        for neighbor in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
            ax,ay=neighbor
            if 0<=ax<width and 0<=ay<height and fits[ay,ax] and neighbor not in previous:
                previous[neighbor]=(x,y)
                found.append(neighbor)
    route=[]
    point=end
    while point in previous:
        route.append(list(point))
        point=previous[point]
    return fits,list(reversed(route))


def groups_for(mask):
    groups,n=label(mask)
    return n, np.bincount(groups.ravel())[1:].tolist()


def basic_report(scope,actual,opening,paper):
    groups,sizes=groups_for(paper)
    return {"window_pixels":int(scope.sum()),"observed_pixels":int(actual.sum()),
            "original_coverage":share(actual.sum(),scope.sum()),"native_open_pixels":int(opening.sum()),
            "native_paper_pixels":int(paper.sum()),"paper_components":groups,
            "largest_paper_component":max(sizes,default=0)}


def stencil_ledger(frame, options):
    bounds=box_for(frame,options)
    _,outline=box_members(frame.shape,bounds)
    ports=ports_for(frame,bounds,options)
    light,scope,actual,opening,paper,limit=native_mask(frame,bounds,options)
    return {
        "title":"Stencil window ledger","annotation":outline,"ports":ports,
        "statistics":basic_report(scope,actual,opening,paper),
        "guidance":{"bounds_xyxy":bounds,"grid":list(frame.shape),"orientation":frame.metadata.orientation,
                    "scale_mm":frame.metadata.mm_per_pixel,"open_limit":limit,"ports":ports},
        "legend":"Separates the native material and cutout of a fixed stencil plan on the measured raster.",
    },{"main":np.where(actual,light,np.nan),"support":actual,"opening":opening,"paper":paper,"uncertain":scope&~actual}


def clearance_review(current, source, options):
    original_grid(current,source)
    guide=options.get("stencil_finding")
    if guide is None:
        guide=options
        bounds=box_for(source,guide)
    else:
        if guide.get("grid")!=list(source.shape) or guide.get("orientation")!=source.metadata.orientation:
            raise InputError("Select the older original used to save this stencil window.")
        bounds=validated_bounds(source,guide.get("bounds_xyxy"))
    ports=ports_for(source,bounds,guide)
    side=integer(options.get("gauge_side",5),"Original square gauge width",1,17)
    if side%2!=1:
        raise InputError("Use an odd square gauge width for a centered original detector reading.")
    light,scope,actual,opening,paper,_=native_mask(current,bounds,guide)
    centers,path=route_centers(opening,ports,side)
    marked=np.zeros(current.shape,dtype=bool)
    if path:
        xy=np.asarray(path)
        marked[xy[:,1],xy[:,0]]=True
    _,outline=box_members(current.shape,bounds)
    single,_=route_centers(opening,ports,1)
    return {
        "title":"Aperture clearance","annotation":outline,"ports":ports,"path":path,
        "statistics":{"window_pixels":int(scope.sum()),"observed_pixels":int(actual.sum()),
                      "original_coverage":share(actual.sum(),scope.sum()),"native_open_pixels":int(opening.sum()),
                      "native_paper_pixels":int(paper.sum()),"gauge_side_px":side,
                      "gauge_side_mm":rounded(side*current.metadata.mm_per_pixel,8),
                      "live_gauge_path":bool(path),"potential_one_pixel_centers":int(single.sum())},
        "legend":"Checks how the centered square gauge can move in the current measured opening.",
    },{"main":np.where(actual,light,np.nan),"support":actual,"opening":opening,"selection":centers,
       "path":marked,"uncertain":scope&~actual}


def paper_transect(frame, options):
    bounds=box_for(frame,options)
    left,top,right,bottom=bounds
    row=integer(options.get("row",int(round((top+bottom)/2))),"Original paper section row",top,bottom)
    light,scope,actual,opening,paper,_=native_mask(frame,[left,row,right,row],options)
    runs=[]
    active=None
    for x in range(left,right+1):
        kind="absent" if not actual[row,x] else "paper" if paper[row,x] else "cut"
        if active is None or active["kind"]!=kind:
            active={"kind":kind,"left":x,"right":x}
            runs.append(active)
        else:
            active["right"]=x
    for run in runs:
        run["original_span_px"]=run["right"]-run["left"]+1
    return {
        "title":"Native stencil section","annotation":[[left,row],[right,row]],"segments":runs,
        "statistics":{"original_row":row,"line_pixels":int(scope.sum()),"observed_pixels":int(actual.sum()),
                      "actual_paper_pixels":int(paper.sum()),"actual_cut_pixels":int(opening.sum())},
        "legend":"Reads consecutive detector intervals and keeps missing detector sites separate.",
    },{"main":np.where(actual,light,np.nan),"support":actual,"opening":opening,
        "path":paper,"uncertain":scope&~actual}
