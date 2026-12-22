"""Follow a printed separator through a fold in a narrow band of source pixels."""
import cv2
import numpy as np

from printed_rule_grid import Rule


def _trace_ridge(gray, seed, rails, scale, *, header=False):
    sx, sy = scale
    middle = seed.at(np.median([rail.at(rail.start) for rail in rails]))
    limits = np.array([rail.at(middle) for rail in rails])
    left, right = limits[[0,-1]]
    span = (right-left)*sx
    if span < 100 or min(np.diff(limits))*sx < 12:
        return None
    # Average along short runs to favor a printed stroke over individual letters.
    n = min(66,max(18,round(span/11)))
    xs = np.linspace(left+4/sx,right-4/sx,n)
    taps = xs[:,None] + np.array([-4,-2,0,2,4],np.float32)/sx
    pixel_x = (taps+.5)*sx-.5
    pixel_y = (seed.at(taps)+.5)*sy-.5
    radius = 13
    shifts = np.arange(-radius,radius+1,dtype=np.float32)
    y = pixel_y.reshape(1,-1)+shifts[:,None]
    if float(y.min()) < 0 or float(y.max()) >= gray.shape[0]-3:
        return None
    x = np.broadcast_to(pixel_x.reshape(1,-1),y.shape).astype(np.float32)
    y = np.vstack([y-2.4,y,y+2.4]).astype(np.float32)
    sample = cv2.remap(gray,np.tile(x,(3,1)),y,cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    above, center, below = np.split(sample,3)
    contrast = (np.minimum(above,below)-center).reshape(len(shifts),n,-1)
    evidence = .58*(contrast>4).mean(axis=2) + .42*(np.clip(contrast,0,22)/22).mean(axis=2)
    # Ignore intersections with the vertical rules while following the horizontal one.
    valid = np.all(np.abs(xs[:,None]-limits)*sx>5,axis=1)
    if valid.sum() < 13:
        return None
    evidence[:,~valid] = 0
    scores = evidence - .008*np.abs(shifts[:,None])
    steps = shifts[:,None]-shifts
    transition = np.where(np.abs(steps)<=4,-.044*np.abs(steps),-100)
    previous = scores[:,0]
    back = np.zeros((n,len(shifts)),np.int8)
    states = np.arange(len(shifts))
    for i in range(1,n):
        choices = previous[:,None]+transition
        back[i] = choices.argmax(axis=0)
        previous = choices[back[i],states]+scores[:,i]
    route = np.empty(n,np.int8)
    route[-1] = previous.argmax()
    for i in range(n-1,0,-1):
        route[i-1] = back[i,route[i]]

    support = ((contrast[route,np.arange(n)]>4).mean(axis=1))
    original = ((contrast[radius]>4).mean(axis=1))
    gain = float((support[valid]-original[valid]).mean())
    # A continuous stroke must have support on both sides, even near a fold.
    side_support = [support[valid & section].mean() for section in
                    (xs<=np.median(xs),xs>np.median(xs)) if (valid & section).sum()>=5]
    quality = float(support[valid].mean())
    if len(side_support)!=2 or min(side_support)<(.54 if header else .45):
        return None
    if quality < (.61 if header else .54) or (not header and gain < .11):
        return None
    # Interpolate the observed absolute coordinates inside the traced span.
    # Interpolating shifts on top of the prior would keep its old corners
    # between observations, even along a smooth and well-observed line.
    observed = valid & (support>=.4)
    anchors = xs[observed]
    ordinates = seed.at(anchors)+shifts[route[observed]]/sy
    outer_knots = seed.knots[(seed.knots<anchors[0]) | (seed.knots>anchors[-1])]
    knots = np.unique(np.r_[outer_knots,anchors])
    curve = np.interp(knots,anchors,ordinates)
    for side, bound in ((knots<anchors[0],0),(knots>anchors[-1],-1)):
        curve[side] = seed.at(knots[side])+ordinates[bound]-seed.at(anchors[bound])
    source = "header_ridge_recovered" if header else "fold_ridge_traced"
    rule = Rule(0,knots,curve,seed.start,seed.stop,quality,source)
    return rule,round(gain,3)


def _header_seed(rows, rails, shape, sy):
    first = rows[0]
    starts = np.array([r.start for r in rails],dtype=float)
    rail_x = np.array([r.at(r.start) for r in rails])
    offsets = (first.at(rail_x)-starts)*sy
    left = float(np.median(offsets[:2]))
    if not max(24,shape[0]*sy*.032) <= left <= min(124,shape[0]*sy*.17):
        return None
    # The starts of at least three rails must also support a missing row.
    near = np.abs(offsets-left) <= max(14,.25*left)
    if near.sum()<len(rails)-1 or not near[:2].all():
        return None
    xs = rail_x[near]
    # The first separator provides the bend through weak ink. Rail starts
    # anchor the height, with less influence where their tips are imprecise.
    anchors = np.interp(first.knots,xs,offsets[near])
    delta = (.32*anchors+.68*np.median(offsets[near]))/sy
    return Rule(0,first.knots,first.curve-delta,first.start,first.stop)


def _ordered(rule, index, rows, rails, sy):
    middle = rule.at(np.median([r.at(r.start) for r in rails]))
    xs = np.linspace(rails[0].at(middle),rails[-1].at(middle),41)
    ys = rule.at(xs)
    # Refuse an adjustment that lets horizontal rules touch or cross.
    return ((index<=0 or np.all(ys-rows[index-1].at(xs)>=5/sy))
            and (index+1>=len(rows) or np.all(rows[index+1].at(xs)-ys>=5/sy)))


def selective_fold(gray, shape, rows, rails):
    """Only retrace weak, bent horizontal lines. Never move a vertical rail."""
    sy = gray.shape[0] / shape[0]
    sx = gray.shape[1] / shape[1]
    candidates = []
    for i, row in enumerate(rows):
        if row.support >= .78 and "bridged" not in row.source:
            continue
        x = np.linspace(row.start, row.stop, 25)
        y = row.at(x)
        # Subtract perspective tilt. A straight but slanted row needs no repair.
        bend = float(np.ptp(y - np.linspace(y[0], y[-1], len(y)))) * sy
        if bend >= max(5, .007 * (row.stop-row.start) * sx):
            candidates.append(i)
    if not candidates:
        return rows, {}
    updated = list(rows)
    audit = {"mode":"selective", "attempted":candidates[:4], "snapped":{}}
    peak = 0.
    for i in audit["attempted"]:
        found = _trace_ridge(gray, rows[i], rails, (sx,sy))
        if found is not None and _ordered(found[0],i,updated,rails,sy):
            updated[i], audit["snapped"][str(i)] = found
            xs = found[0].knots
            peak = max(peak, float(np.max(np.abs(found[0].at(xs)-rows[i].at(xs))))*sy)
    # Do not resample OCR crops for a grid with only single-pixel jitter.
    if audit["snapped"] and peak < 1.5:
        audit.update(snapped={}, skipped="minor_shift")
        return rows, audit
    return (updated if audit["snapped"] else rows), audit


def repair_fold(image, rotation, shape, rows, rails, *, allow_header=True):
    """Only inspect pixels when the existing fit reports a gap or missing top."""
    if len(rows)<3 or len(rails)<5:
        return rows,{}
    h,w = image.shape[:2] if rotation%2==0 else image.shape[:2][::-1]
    sx,sy = w/shape[1],h/shape[0]
    seed = _header_seed(rows,rails,shape,sy) if allow_header else None
    bridged = [i for i,row in enumerate(rows) if row.source.startswith("unet_mask_bridged")]
    if seed is None and not bridged:
        return rows,{}
    suspects = list(dict.fromkeys([*bridged,*(
        i for i,row in enumerate(rows[:4]) if row.support<.71
    )]))[:4]
    gray = cv2.cvtColor(np.ascontiguousarray(np.rot90(image,rotation)),cv2.COLOR_BGR2GRAY)
    updated = list(rows)
    report = {"attempted":suspects,"snapped":{},"header_attempted":seed is not None,
              "header_recovered":False}
    for i in suspects:
        found = _trace_ridge(gray,rows[i],rails,(sx,sy))
        if found is not None:
            rule,gain = found
            if _ordered(rule,i,updated,rails,sy):
                updated[i] = rule
                report["snapped"][str(i)] = gain
    if seed is not None:
        if "0" in report["snapped"]:
            seed = _header_seed(updated,rails,shape,sy) or seed
        found = _trace_ridge(gray,seed,rails,(sx,sy),header=True)
        if found is not None:
            rule,gain = found
            if _ordered(rule,-1,updated,rails,sy):
                updated.insert(0,rule)
                report.update(header_recovered=True,header_gain=gain)
    return updated,report
