"""Recover separators across paper folds and locate tables missed by the detector."""
import numpy as np
from printed_rule_grid import Rule, line_mask, mask_rules, polygon_grid, map_cells


def split_header(crop, segmenter, shape, rows, rails, mask):
    if len(rails) != 5 or rows[1].at(shape[1]*.8)-rows[0].at(shape[1]*.8) < .18*shape[1]:
        return rows
    if max(shape) < 768:
        mask, _ = line_mask(segmenter, crop, 768, tiles=True)
    h,w = mask.shape
    sx,sy = shape[1]/w,shape[0]/h
    lines = mask_rules(mask == 1,0)
    result = [rows[0]]
    xs = np.linspace(.1*w,.9*w,41)
    for right in sorted(lines,key=lambda r:r.at(.8*w)):
        if right.stop < .84*w or right.start > .59*w:
            continue
        ys = right.at(xs)
        if right.start > .2*w:
            # A fold can split the same printed rule into two separate contours.
            left = [r for r in lines if r.start < .2*w and
                    0 <= right.start-r.stop < .23*w and
                    abs(r.at(right.start)-right.at(right.start)) < .045*w]
            if len(left) != 1:
                continue
            l = left[0]
            blend = np.clip((xs-l.stop)/max(1,right.start-l.stop),0,1)
            ys = (1-blend)*l.at(xs)+blend*ys
        knots = xs*sx
        curve = ys*sy
        if min(np.min(curve-result[-1].at(knots)),np.min(rows[1].at(knots)-curve)) < .035*shape[1]:
            continue
        # Require actual mask pixels across the table, including both numeric fields.
        ii = np.clip(np.rint(ys).astype(int)[:,None]+np.arange(-3,4),0,h-1)
        hit = (mask[ii,np.rint(xs).astype(int)[:,None]] == 1).any(axis=1)
        if hit.mean() >= .63 and hit[:12].mean() >= .5 and hit[-12:].mean() >= .5:
            result.append(Rule(0,knots,curve,round(knots[0]),round(knots[-1]),
                               float(hit.mean()),"joined_header_rule"))
    return result+rows[1:]


def locate_missing(image, segmenter):
    from receipt_grid_pipeline import fit_grid_roi
    mask,_ = line_mask(segmenter,image,768)
    h,w = mask.shape
    lines = [r for r in mask_rules(mask == 1,0) if r.stop-r.start > .42*w]
    if len(lines)<3:
        return
    sx,sy = image.shape[1]/w,image.shape[0]/h
    roi = [max(0,int((min(r.start for r in lines)-20)*sx)),
           max(0,int((min(r.at(r.start) for r in lines)-24)*sy)),
           min(image.shape[1],int((max(r.stop for r in lines)+20)*sx)),
           min(image.shape[0],int((max(r.at(r.stop) for r in lines)+20)*sy))]
    if roi[3]<=roi[1]:
        return
    grid = fit_grid_roi(image,segmenter,roi,[],resolution=512)
    if grid['cells'] and grid['columns']==4:
        return grid
    # Occluded left rails. Preserve the visible numeric columns and mark estimates.
    rails = sorted(mask_rules(mask==2,1), key=lambda r:r.at(h/2))
    if len(rails)!=5:
        return
    x = np.array([r.at(h/2) for r in rails])
    if min(np.diff(x))<.035*w or x[2]-x[1]<.3*w:
        return
    rows = sorted([r for r in lines if r.stop>x[4]-.09*w and r.start<x[2]-.08*w
                   and rails[3].start-12<=r.at(x[3])<=rails[3].stop+12],key=lambda r:r.at(x[3]))
    if len(rows)<3:
        return
    cells = polygon_grid(rows,rails)
    if cells:
        return dict(cells=map_cells(cells,[0,0,*image.shape[1::-1]],0,mask.shape),
                    row_count=len(rows)-1,columns=4,reason="occluded_rails")
