"""Propose visible-region grid caps when a receipt and its table meet the frame.

The virtual cap describes image visibility, not a detected printed grid line.
Caller must preserve its provenance and must not treat it as proof of completeness.
"""
from copy import deepcopy

SIDES=('left','right','top','bottom')

def frame_hints(paper_roi, table_box, image_size, tolerance=2):
    """Return directional hints only where BOTH regions approach the same frame edge.

    Size is (width,height), boxes are xyxy. The paper ROI must come from the
    current image; this function does not estimate paper or table confidence.
    """
    w,h=image_size
    if paper_roi is None or table_box is None:
        return {s:False for s in SIDES}
    p,t=paper_roi,table_box
    return {'left':p[0]<=tolerance and t[0]<=tolerance,
            'right':p[2]>=w-tolerance and t[2]>=w-tolerance,
            'top':p[1]<=tolerance and t[1]<=tolerance,
            'bottom':p[3]>=h-tolerance and t[3]>=h-tolerance}

def add_virtual_caps(fit, hints, image_size, min_separation=8):
    """Return a copy with optional extrapolated caps, plus explicit limitations.

    Vertical cap requires exactly four existing rails, matching the current
    four-column experiment. Horizontal cap requires at least two row rules.
    Opposite-side ambiguity is refused. Curves and counts stay consistent.
    This cannot recover off-frame content or determine whether a cap is a true
    physical border; the caller must keep an uncertain/partial status.
    """
    f=deepcopy(fit);w,h=image_size; added=[];reasons=[]
    if f.get('status')!='CURVES_FITTED':
        return f,added,['fit_not_usable']
    for axis, sides, limit, count_key in [
        ('v',('left','right'),w,'vertical_boundaries'),
        ('h',('top','bottom'),h,'horizontal_boundaries')]:
        positions=f.get(axis+'_positions',[]);curves=f.get(axis+'_curves',[])
        requested=[s for s in sides if hints.get(s)]
        if not requested:continue
        if len(requested)>1:
            reasons.append(axis+'_both_sides_ambiguous');continue
        if len(positions)!=len(curves) or any(c is None for c in curves):
            reasons.append(axis+'_missing_curve_data');continue
        if axis=='v' and len(positions)!=4:
            reasons.append('vertical_count_ambiguous');continue
        if axis=='h' and len(positions)<2:
            reasons.append('horizontal_count_ambiguous');continue
        side=requested[0];coordinate=0 if side==sides[0] else limit-1
        if not positions or min(abs(x-coordinate) for x in positions)<min_separation:
            reasons.append(side+'_already_near_frame');continue
        insert_at=0 if side==sides[0] else len(positions)
        positions.insert(insert_at,coordinate);curves.insert(insert_at,[float(coordinate)])
        f[count_key]=len(positions)
        added.append({'side':side,'axis':axis,'coordinate':coordinate,'source':'virtual_frame_cap',
                      'printed_line_observed':False,'outside_image_unknown':True})
    return f,added,reasons
