"""Fit shared receipt grid boundaries to the horizontal/vertical UNet mask.

This adapter consumes geometry only. It targets the four- and six-column layouts.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Rule:
    axis: int
    knots: np.ndarray
    curve: np.ndarray
    start: int
    stop: int
    support: float = 0.0
    source: str = "unet_mask"

    def at(self, position):
        return np.interp(position, self.knots, self.curve)


def line_mask(model, image, size, tiles=False, tile_aspect=1.75):
    model.inp_width = model.inp_height = size
    height, width = image.shape[:2]
    if not tiles or height <= 2.65*width:
        return model.infer(model.preprocess(image)), 1
    # Tile the long axis with overlap and keep the better-centered predictions.
    tile_height = min(height, round(tile_aspect*width))
    n_tiles = min(4, 1+int(np.ceil((height-tile_height)/(tile_height*.70))))
    # Keep the overlap even when the maximum tile count is reached.
    tile_height = min(height, max(tile_height, int(np.ceil(height/(1+.70*(n_tiles-1))))))
    starts = np.rint(np.linspace(0, height-tile_height, n_tiles)).astype(int)
    cuts = np.r_[0, (starts[:-1]+starts[1:]+tile_height)//2, height]
    out_width = min(width, round(size*width/tile_height))
    y_scale = out_width/width
    result = np.empty((round(height*y_scale), out_width), np.uint8)
    def infer_tile(start):
        return model.infer(model.preprocess(image[start:start+tile_height]))

    # Fixed input size for the whole call. Preserve tile order at the seams.
    if getattr(model, "parallel_tiles", False):
        with ThreadPoolExecutor(max_workers=2) as pool:
            masks = list(pool.map(infer_tile, starts))
    else:
        masks = map(infer_tile, starts)
    for i, (start, mask) in enumerate(zip(starts, masks)):
        lo, hi = round(cuts[i]*y_scale), round(cuts[i+1]*y_scale)
        y = (np.arange(lo,hi)+.5) / y_scale - start
        y = np.clip((y*mask.shape[0]/tile_height).astype(int), 0, mask.shape[0]-1)
        result[lo:hi] = cv2.resize(mask[y], (out_width,hi-lo), interpolation=cv2.INTER_NEAREST)
    return result, n_tiles


def _block_centers(cols, rows, width):
    """Exact per-strip medians with the same boundaries as numpy.array_split."""
    n = max(5, round(width / 17))
    step, extra = divmod(width, n)
    boundaries = np.arange(1, n) * step + np.minimum(np.arange(1, n), extra)
    group = np.searchsorted(boundaries, cols, side="right")
    counts = np.bincount(group, minlength=n)
    stops = counts.cumsum()
    valid = counts > 0
    lo = (stops - (counts // 2) - 1)[valid]
    hi = (stops - ((counts + 1) // 2))[valid]

    def medians(values):
        ordered = values[np.lexsort((values, group))]
        return (ordered[lo] + ordered[hi]) * .5

    return medians(cols), medians(rows)


def mask_rules(mask, axis):
    direction = np.ascontiguousarray(mask if axis == 0 else mask.T, dtype=np.uint8)
    return rules_from_contours(direction, axis, rule_contours(direction))


def rule_contours(direction):
    """Find joined strokes in an oriented, single-channel uint8 mask."""
    gap = max(5, round(direction.shape[1] * .04)) | 1
    closed = cv2.morphologyEx(direction, cv2.MORPH_CLOSE, np.ones((1, gap), np.uint8))
    return cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]


def rules_from_contours(direction, axis, contours):
    width = direction.shape[1]
    rules = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < width * (.18 if axis == 0 else .27) or w < 2 * h:
            continue
        ink = np.zeros((h, w), np.uint8)
        cv2.drawContours(ink, [contour - [x, y]], -1, 1, cv2.FILLED)
        cv2.bitwise_and(ink, direction[y:y+h, x:x+w], dst=ink)
        rows, cols = ink.nonzero()
        sx, sy = _block_centers(cols, rows, w)
        if len(sx) < 5:
            continue
        sx += x
        sy += y
        polynomial = np.polynomial.Polynomial.fit(sx, sy, 2)
        residual = np.abs(sy - polynomial(sx))
        keep = residual <= max(2.0, 3 * np.median(residual))
        if not keep.all() and keep.sum() >= 5:
            polynomial = np.polynomial.Polynomial.fit(sx[keep], sy[keep], 2)
        # Extend at the tangent to the observed trace, not the quadratic.
        knots = np.unique(np.r_[0, np.linspace(x, x+w-1, 21), width-1])
        observed = np.clip(knots, x, x+w-1)
        curve = polynomial(observed) + polynomial.deriv()(observed) * (knots-observed)
        rules.append(Rule(axis, knots, curve, x, x+w-1))
    return rules


def oriented(image, mask, rotation):
    mask = np.rot90(mask, rotation)
    if rotation % 2:
        horizontal, vertical = mask == 2, mask == 1
    else:
        horizontal, vertical = mask == 1, mask == 2
    return np.ascontiguousarray(np.rot90(image, rotation)), horizontal, vertical


def join_row_fragments(rules, span):
    """Propose bridges only between nonoverlapping pieces with agreeing ends."""
    joined = []
    for left in rules:
        for right in rules:
            gap = right.start-left.stop
            if not -3 <= gap <= span*.40:
                continue
            middle = (right.start+left.stop)/2
            if abs(left.at(middle)-right.at(middle)) > max(4, span*.021):
                continue
            if (right.stop-left.start < span*.76
                    or left.stop-left.start+right.stop-right.start < span*.51):
                continue
            l_end, r_start = left.stop, max(left.stop+1, right.start)
            knots = np.r_[left.knots[left.knots < l_end], l_end,
                          r_start, right.knots[right.knots > r_start]]
            curve = np.r_[left.at(knots[knots <= l_end]), right.at(knots[knots >= r_start])]
            joined.append(Rule(0, knots, curve, left.start, right.stop,
                               source="unet_mask_bridged"))
    return joined


def select_rules(horizontal, vertical, shape, frame_edges):
    height, width = shape
    longest = max((r.stop-r.start for r in vertical), default=0)
    rails = sorted((r for r in vertical if r.stop-r.start >= longest*.71),
                   key=lambda rule: rule.at(height/2))
    if len(rails) == 4 and len(frame_edges.intersection({"left","right"})) == 1:
        side = next(iter(frame_edges.intersection({"left","right"})))
        x = 0 if side == "left" else width-1
        if sum(r.start <= 4 if side == "left" else r.stop >= width-5 for r in horizontal) >= 3:
            cap = Rule(1, np.array([0, height-1]), np.array([x,x]),
                       int(np.median([r.start for r in rails])),
                       int(np.median([r.stop for r in rails])), source="image_edge")
            rails = [cap, *rails] if side == "left" else [*rails, cap]
    if len(rails) not in (5,7):
        return None
    rail_positions = np.array([rail.at(height/2) for rail in rails])
    span = rail_positions[-1] - rail_positions[0]
    if span < width * .45:
        return None
    # Number, description, quantity, price. This ordering also resolves 90/180°.
    widths = np.diff(rail_positions) / span
    profile = (
        ((.035,.20),(.38,.74),(.065,.27),(.10,.34)) if len(rails)==5 else
        ((.035,.13),(.26,.48),(.08,.23),(.08,.23),(.07,.21),(.08,.23))
    )
    if not all(low < span_fraction < high for span_fraction,(low,high) in zip(widths,profile)):
        return None
    low = float(np.median([r.start for r in rails]))
    high = float(np.median([r.stop for r in rails]))
    center = (rail_positions[0]+rail_positions[-1])/2
    lines = []
    options = [*horizontal, *join_row_fragments(horizontal, span)]
    left_end = np.median([r.stop for r in rails[:2]])
    for rule in sorted(options, key=lambda rule: rule.at(center)):
        at = rule.at(center)
        left, right = rails[0].at(at), rails[-1].at(at)
        overlap = min(rule.stop, right) - max(rule.start, left)
        if not (low-7 <= at <= high+7 and overlap >= .76*(right-left)):
            continue
        left_y = np.median([rule.at(r.at(at)) for r in rails[:2]])
        if left_y > left_end+max(5, height*.016):
            continue
        if lines and at - lines[-1].at(center) < 5:
            if rule.stop-rule.start > lines[-1].stop-lines[-1].start:
                lines[-1] = rule
            continue
        lines.append(rule)
    if len(lines) < 3:
        return None
    # Check where the first and last rows meet the number/description rails,
    # which end before the separately printed grand total.
    endpoint_error = max(
        np.median([abs(lines[0].at(r.at(r.start))-r.start) for r in rails[:2]]),
        np.median([abs(lines[-1].at(r.at(r.stop))-r.stop) for r in rails[:2]]),
    )
    return lines, rails, center, float(endpoint_error)


def follow_frame_edge(gray, shape, rail, rows, rails):
    """Let a frame-edge cap follow the printed border while it stays in frame."""
    height, width = shape
    scale = (gray.shape[1]/width, gray.shape[0]/height)
    middle = rail.at(height/2)
    if middle < width*.25:
        base, sign, neighbour = 0., 1., rails[1]
    elif middle > width*.75:
        base, sign, neighbour = width-1., -1., rails[-2]
    else:
        return rail
    top, bottom = rows[0].at(base), rows[-1].at(base)
    if bottom-top < height*.25:
        return rail
    margin = max(8, round(.10*width))
    count = 36
    ys = np.linspace(top, bottom, count)
    offsets = sign*np.arange(0, margin+.01, .5)
    samples = ridge_scores(gray, np.full_like(ys, base), ys, 1, offsets, scale).astype(np.float32)
    contrast = np.minimum(samples[:-8], samples[8:]) - samples[4:-4]
    offsets = offsets[4:-4]
    # Only the strip next to the frame can hold the clipped table border.
    reach = neighbour.at(ys) if sign > 0 else width-1-neighbour.at(ys)
    contrast[np.abs(offsets)[:, None] >= np.maximum(3., .55*reach)[None, :]] = -1e3
    best = contrast.argmax(axis=0)
    score = contrast[best, np.arange(count)]
    inward = offsets[best]*sign
    keep = (score > 3.5) & (inward > .75)
    if keep.sum() < 5:
        return rail
    py, pd = ys[keep], inward[keep]
    # Robust line fit: the printed border is straight, other ink near the edge is not.
    i, j = np.triu_indices(len(py), 1)
    span = py[j]-py[i]
    valid = np.abs(span) >= 4
    i, j, span = i[valid], j[valid], span[valid]
    if not len(i):
        return rail
    slope = (pd[j]-pd[i])/span
    ok = np.abs(slope) <= .30
    i, j, slope = i[ok], j[ok], slope[ok]
    if not len(i):
        return rail
    intercept = pd[i]-slope*py[i]
    residual = np.abs(pd[None, :]-(slope[:, None]*py[None, :]+intercept[:, None]))
    support = (residual <= 1.1).sum(axis=1)
    best = int(support.argmax())
    if support[best] < max(5, round(.28*count)):
        return rail
    slope_fit, intercept_fit = slope[best], intercept[best]
    for _ in range(2):
        inlier = np.abs(pd-(slope_fit*py+intercept_fit)) <= 1.1
        if inlier.sum() < max(5, round(.28*count)):
            return rail
        slope_fit, intercept_fit = np.polyfit(py[inlier], pd[inlier], 1)
    if abs(slope_fit) > .30 or not 1.0 <= slope_fit*top+intercept_fit <= margin:
        return rail
    knots = np.unique(np.r_[0., np.linspace(top, bottom, 21), height-1.])
    curve = np.clip(base+sign*(slope_fit*knots+intercept_fit), 0, width-1)
    if np.ptp(curve) < .75:
        return rail
    return Rule(rail.axis, knots, curve, rail.start, rail.stop, rail.support, rail.source)


def trace(image, mask, frame_edges=()):
    for rotation in (0, 1, 3, 2):
        _, horizontal_mask, vertical_mask = oriented(image[:1, :1], mask, rotation)
        shape = horizontal_mask.shape
        sides = ("left", "bottom", "right", "top")
        oriented_edges = {sides[(sides.index(side)+rotation)%4] for side in frame_edges}
        vertical = mask_rules(vertical_mask, 1)
        longest = max((r.stop-r.start for r in vertical), default=0)
        count = sum(r.stop-r.start >= longest*.71 for r in vertical)
        if count not in (5, 7) and not (count == 4 and len(oriented_edges & {"left","right"}) == 1):
            continue
        horizontal = mask_rules(horizontal_mask, 0)
        candidate = select_rules(horizontal, vertical, shape, oriented_edges)
        if candidate is not None:
            return rotation, shape, candidate
    return None


def ridge_scores(gray, x, y, axis, offsets, scale):
    cross = np.asarray(offsets, dtype=np.float32)[:, None]
    xx = np.broadcast_to(x, (len(offsets), len(x))) + (cross if axis == 1 else 0)
    yy = np.broadcast_to(y, (len(offsets), len(y))) + (cross if axis == 0 else 0)
    return cv2.remap(gray, (xx*scale[0]).astype(np.float32), (yy*scale[1]).astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def refine_rule(gray, rule, scale, start, stop, crossings):
    # Seek a narrow dark ridge along the model trace. Score in long strips so
    # isolated dark letters cannot attract the entire boundary.
    if rule.source == "image_edge":
        return rule
    positions = np.linspace(start, stop, max(24, min(192, round((stop-start)*.65))))
    values = rule.at(positions)
    x, y = (positions, values) if rule.axis == 0 else (values, positions)
    offsets = np.arange(-8, 8.1, .5)
    samples = ridge_scores(gray, x, y, rule.axis, offsets, scale).astype(np.float32)
    contrast = np.minimum(samples[:-12], samples[12:]) - samples[6:-6]
    offsets = offsets[6:-6]
    valid = np.all(np.abs(positions[:, None]-np.asarray(crossings)) > 4, axis=1)
    if valid.sum() < 12:
        return rule
    # Reuse threshold votes for the global and local boundary shifts.
    indices = np.flatnonzero(valid)
    votes = contrast[:, indices] > 3
    support_by_shift = votes.mean(axis=1)
    best_index = int(np.argmax(support_by_shift - .012*np.abs(offsets)))
    global_shift = offsets[best_index]
    support = float(support_by_shift[best_index])
    if support >= .33:
        # Same contiguous groups as array_split. Positions are monotonic,
        # so each median is the mean of the two central samples.
        n = min(10, max(2, round((stop-start)/50)))
        size, extra = divmod(len(indices), n)
        groups = np.arange(n)
        starts = groups*size + np.minimum(groups, extra)
        lengths = size + (groups < extra)
        local = np.add.reduceat(votes, starts, axis=1) / lengths
        local -= .055*np.abs(offsets-global_shift)[:, None]
        best = local.argmax(axis=0)
        take = (lengths >= 6) & (local[best, groups] > .36)
        mid = starts + lengths//2
        knots = (positions[indices[mid]] + positions[indices[mid-(lengths%2 == 0)]])*.5
        knot_positions = knots[take]
        deltas = offsets[best[take]]
        delta = (np.interp(rule.knots, knot_positions, deltas)
                 if len(knot_positions) >= 2 else global_shift)
        return Rule(rule.axis, rule.knots, rule.curve + delta, rule.start, rule.stop,
                    support, rule.source + "_and_printed_ridge")
    return Rule(rule.axis, rule.knots, rule.curve, rule.start, rule.stop, support)


def refine_name_separator(gray, shape, rows, rails):
    """Follow the continuous printed rule when the number column bulges into text."""
    if len(rails)!=5 or len(rows)<6 or any(r.source=="image_edge" for r in rails[:3]):
        return
    sx, sy = gray.shape[1]/shape[1], gray.shape[0]/shape[0]
    rule=rails[1]
    ends = [r.at(shape[1]/2) for r in (rows[0], rows[-1])]
    top, bottom = rows[0].at(rule.at(ends[0])), rows[-1].at(rule.at(ends[1]))
    if (bottom-top)*sy < 160:
        return
    y=np.linspace(top,bottom,32)
    span=rails[2].at(y)-rails[0].at(y)
    if span.min()<=0 or np.ptp((rule.at(y)-rails[0].at(y))/span)<.014:
        return
    # Compare both sides of the stroke in photo pixels. A letter stem may
    # have high contrast but seldom extends across an entire strip.
    count=round((bottom-top)*sy/18)
    ys=np.linspace(top,bottom,count*18)
    xs=(rule.at(ys)+.5)*sx-.5
    shifts=np.arange(-8,8.1,.5)
    xx=(xs[None,:]+shifts[:,None]).astype('f')
    yy=np.broadcast_to((ys+.5)*sy-.5,xx.shape).astype('f')
    strip=cv2.remap(gray,xx,yy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype('f')
    ridge=np.minimum(strip[:-8],strip[8:])-strip[4:-4]
    shifts=shifts[4:-4]
    score=np.clip((ridge-2)/9,0,1).reshape(len(shifts),count,18).mean(axis=2).T
    # Bound local changes in direction and prefer the existing mesh on ties.
    cost=np.abs(shifts[:,None]-shifts[None,:])
    penalty=np.where(cost<=1.5,cost*.10,100)
    path=score-.012*np.abs(shifts)
    parents=np.zeros(path.shape,int)
    for i in range(1,count):
        options=path[i-1,:,None]-penalty
        parents[i]=options.argmax(axis=0)
        path[i]+=options.max(axis=0)
    idx=np.empty(count,int)
    idx[-1]=path[-1].argmax()
    for i in range(count-1,0,-1):
        idx[i-1]=parents[i,idx[i]]
    delta=shifts[idx]
    support=score[np.arange(count),idx]
    gain=support-score[:,len(shifts)//2]
    strong=(delta<=-1.5)&(support>.45)&(gain>.20)
    if not np.any(strong[2:] & strong[1:-1] & strong[:-2]):
        return
    centers=ys.reshape(count,18).mean(axis=1)
    knots=np.unique(np.r_[rule.knots,centers])
    curve=rule.at(knots)+np.interp(knots,centers,delta)/sx
    rails[1]=Rule(1,knots,curve,rule.start,rule.stop,rule.support,"printed_name_separator")


def refine(image, rotation, shape, rows, rails):
    gray = image if rotation == 0 and image.ndim == 2 else cv2.cvtColor(
        np.ascontiguousarray(np.rot90(image, rotation)), cv2.COLOR_BGR2GRAY)
    scale = (gray.shape[1]/shape[1], gray.shape[0]/shape[0])
    middle_y = (rows[0].at(shape[1]/2)+rows[-1].at(shape[1]/2))/2
    new_rows = []
    for row in rows:
        y = row.at(shape[1]/2)
        xs = [rail.at(y) for rail in rails]
        new_rows.append(refine_rule(gray, row, scale, xs[0], xs[-1], xs))
    new_rails = []
    for rail in rails:
        x = rail.at(middle_y)
        ys = [row.at(x) for row in new_rows]
        new_rails.append(refine_rule(gray, rail, scale, ys[0], ys[-1], ys))
    return new_rows, new_rails


def align_printed_rows(image, rotation, shape, rows, rails):
    """Align nearly straight separators against ink across multiple columns."""
    gray = cv2.cvtColor(np.ascontiguousarray(np.rot90(image, rotation)), cv2.COLOR_BGR2GRAY)
    sx,sy = gray.shape[1]/shape[1],gray.shape[0]/shape[0]
    shifts, tilts = np.meshgrid(np.arange(-7,7.1,1.),np.arange(-6,6.1,2.))
    shifts,tilts = shifts.ravel(),tilts.ravel()
    offsets = 2.4
    adjusted = []
    for row in rows:
        middle = row.at(shape[1]/2)
        columns = np.array([rail.at(middle) for rail in rails])
        if min(np.diff(columns))*sx < 12:
            adjusted.append(row)
            continue
        xs = np.concatenate([np.linspace(a+3/sx,b-3/sx,18) for a,b in zip(columns,columns[1:])])
        x = xs*sx
        fraction = (xs-columns[0])/(columns[-1]-columns[0])
        model_y = row.at(xs)*sy
        linear_y = np.interp(xs,columns[[0,-1]],row.at(columns[[0,-1]]))*sy
        ys = linear_y + shifts[:,None] + tilts[:,None]*(fraction-.5)
        ys = np.vstack((ys,model_y))
        xmap = np.broadcast_to(x,ys.shape).astype(np.float32)
        sample_maps = np.vstack((ys-offsets,ys,ys+offsets)).astype(np.float32)
        samples = cv2.remap(gray,np.tile(xmap,(3,1)),sample_maps,
                            cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        above,center,below = np.split(samples,3)
        contrast = np.minimum(above,below)-center
        votes = (contrast>4).reshape(len(ys),len(rails)-1,18).mean(axis=2)
        score = .6*votes.mean(axis=1)+.4*np.sort(votes,axis=1)[:,1]
        best = int(np.argmax(score[:-1]-.004*np.abs(shifts)-.002*np.abs(tilts)))
        # Three narrow columns can hide a local bend across the wide name column.
        straight = (len(rows) >= 16 and len(rails) == 5 and score[best] >= .9
                    and votes[best,1] >= .5 and votes[best,1] >= votes[-1,1] + .1
                    and np.max(np.abs(model_y-linear_y)) >= 4)
        gain = .015 if straight else .075
        if score[best] < max(.52,score[-1]+gain) or (votes[best]>.40).sum()<len(rails)-2:
            adjusted.append(row)
            continue
        # Only use the model outside the observed section, with a smooth transition
        # at the endpoints. The new geometry remains shared across cells.
        ends = row.at(columns[[0,-1]]) + (shifts[best]+tilts[best]*np.array([-.5,.5]))/sy
        span_fraction = (row.knots-columns[0])/(columns[-1]-columns[0])
        curve = ends[0]+np.diff(ends)[0]*span_fraction
        adjusted.append(Rule(row.axis,row.knots,curve,row.start,row.stop,
                             max(row.support,float(score[best])),"printed_ink_aligned"))
    return adjusted


def recover_curved_tail(gray, shape, rows, rails):
    """Trace continuous ink across an oversized gap ending in a weak border."""
    if len(rows) < 4 or rows[-1].support >= .31 or len(rails) != 5:
        return rows
    mid = shape[1]/2
    heights = np.diff([row.at(mid) for row in rows])
    if heights[-1] < max(40, 1.5*np.median(heights[:-1])):
        return rows
    scale = gray.shape[1]/shape[1], gray.shape[0]/shape[0]
    left, right = rails[0].at(rails[0].stop), rails[-1].at(rails[-1].stop)
    if right-left < 100:
        return rows
    xs = np.arange(left+3, right-3, .5)
    start = int(min(rows[-2].at(xs)))+6
    stop = min(shape[0]-2, max(r.stop for r in rails)+12)
    if stop-start < 30:
        return rows
    samples = ridge_scores(gray, xs, np.zeros_like(xs), 0, np.arange(start-2,stop+2,.5), scale).astype(np.float32)
    ink = (np.minimum(samples[:-8], samples[8:])-samples[4:-4] > 6).astype(np.float32)
    # Follow the strongest paths from left to right with bounded slope.
    scores = cv2.blur(ink,(7,1))[:,::7]
    best = scores[:,0]
    paths = []
    for column in scores.T[1:]:
        choices = np.lib.stride_tricks.sliding_window_view(np.pad(best,2,constant_values=-np.inf),5)
        paths.append(choices.argmax(axis=1)-2)
        best = column + choices.max(axis=1)
    peaks = np.flatnonzero((best == cv2.dilate(best[:,None],np.ones((25,1),np.uint8))[:,0])
                           & (best > .48*scores.shape[1]))
    added = []
    for peak in peaks:
        trace = [peak]
        for step in reversed(paths):
            trace.append(trace[-1]+step[trace[-1]])
        curve = np.polyval(np.polyfit(xs[::7],start+.5*np.array(trace[::-1]),2),xs)
        if np.min(curve-(added or rows[:-1])[-1].at(xs)) < 8:
            continue
        columns = [r.at(np.median(curve)) for r in rails]
        if min(np.diff(columns)) < 8:
            continue
        values = ridge_scores(gray,xs,curve,0,[-2,0,2],scale).astype(np.float32)
        hits = np.minimum(values[0],values[2])-values[1] > 6
        votes = [hits[(xs>a+2)&(xs<b-2)].mean() for a,b in zip(columns,columns[1:])]
        if min(votes) >= .4 and hits.mean() >= .57:
            added.append(Rule(0,xs[::7],curve[::7],round(left),round(right),float(hits.mean()),"curved_printed_ridge"))
    if len(added) < 2:
        return rows
    # Require the replacement border to terminate at the vertical rules.
    errors = [abs(added[-1].at(r.at(r.stop))-r.stop) for r in rails]
    if np.median(errors) > max(10, .03*shape[0]):
        return rows
    return rows[:-1]+added


def recover_rows(image, rotation, shape, rows, rails):
    """Look between consecutive rows for a narrow ridge spanning the columns."""
    gray = image if rotation == 0 and image.ndim == 2 else cv2.cvtColor(
        np.ascontiguousarray(np.rot90(image, rotation)), cv2.COLOR_BGR2GRAY)
    sx, sy = gray.shape[1]/shape[1], gray.shape[0]/shape[0]
    center = shape[1]/2
    recovered = []
    for upper, lower in zip(rows, rows[1:]):
        recovered.append(upper)
        first, last = upper.at(center), lower.at(center)
        distance = last-first
        if distance < 20:
            continue
        columns = np.array([rail.at((first+last)/2) for rail in rails])
        chunks = [np.linspace(x0+3,x1-3,max(6, min(60,round((x1-x0)*.65))))
                  for x0,x1 in zip(columns, columns[1:])]
        if min(np.diff(columns)) < 8:
            continue
        xs = np.concatenate(chunks)
        n = round(distance)+1
        fraction = np.linspace(0,1,n)
        ys = upper.at(xs) + fraction[:,None]*(lower.at(xs)-upper.at(xs))
        values = cv2.remap(gray, np.broadcast_to(xs*sx, ys.shape).astype(np.float32),
                           (ys*sy).astype(np.float32), cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        ridges = np.minimum(values[:-4],values[4:])-values[2:-2] > 6
        offsets = np.cumsum([0, *map(len, chunks)])
        votes = np.array([ridges[:,a:b].mean(axis=1) for a,b in zip(offsets,offsets[1:])]).T
        strengths = (votes >= .49).sum(axis=1)
        choices = np.flatnonzero((strengths >= len(rails)-2) & (votes[:,0] >= .44)
                                 & (votes[:,1] >= .53) & (votes.mean(axis=1) >= .49))
        peaks = []
        for index in sorted(choices, key=lambda i: -votes[i].mean()):
            i = index+2
            if min(i,n-1-i) < 8 or any(abs(i-other)<8 for other in peaks):
                continue
            peaks.append(i)
        if not peaks:
            continue
        knots = np.unique(np.r_[upper.knots,lower.knots])
        for i in sorted(peaks):
            f = fraction[i]
            curve = upper.at(knots)*(1-f)+lower.at(knots)*f
            recovered.append(Rule(0,knots,curve,round(columns[0]),round(columns[-1]),
                                  float(votes[i-2].mean()),"printed_ridge_between_rows"))
    recovered.append(rows[-1])
    for first in (True,False):
        outer = recovered[0 if first else -1]
        ends = [rail.start if first else rail.stop for rail in rails[:2]]
        distances = [y-outer.at(rail.at(y)) for rail,y in zip(rails[:2],ends)]
        distance = float(np.median(distances))
        if (first and distance > -9) or (not first and distance < 9) or abs(distance) > 38:
            continue
        y = outer.at(center)+distance
        zones = [r.at(y) for r in rails]
        if min(np.diff(zones)) < 8:
            continue
        xs = np.concatenate([np.linspace(a+3,b-3,32) for a,b in zip(zones,zones[1:])])
        offsets = np.arange(distance-8,distance+8.1,.5)
        samples = ridge_scores(gray, xs, outer.at(xs), 0, offsets, (sx,sy)).astype(np.float32)
        votes = (np.minimum(samples[:-8],samples[8:])-samples[4:-4] > 6).reshape(-1,len(rails)-1,32).mean(axis=2)
        scores = votes.mean(axis=1) - .012*np.abs(offsets[4:-4]-distance)
        index = int(scores.argmax())
        if (abs(offsets[index+4]) < 7 or scores[index] < .49
                or votes[index,0] < .50 or votes[index,1] < .55
                or (votes[index] >= .50).sum() < len(rails)-2):
            continue
        added = Rule(0, outer.knots, outer.curve+offsets[index+4], round(zones[0]),
                     round(zones[-1]), float(votes[index].mean()), "printed_ridge_at_table_end")
        if first:
            recovered.insert(0,added)
        else:
            recovered.append(added)
    return recover_curved_tail(gray, shape, recovered, rails)


def _row_samples(rule, start, end):
    positions = np.linspace(start,end,9)
    if rule.source not in ("fold_ridge_traced","header_ridge_recovered"):
        return positions
    left,right = sorted((start,end))
    anchors = np.linspace(left,right,9)
    knots = rule.knots[(rule.knots>left)&(rule.knots<right)]
    if not len(knots):
        return positions
    y = rule.at(knots)
    locked = {0,8}
    # Keep the vertex count used by callers and make room for sharp bends.
    for _ in range(2):
        error = np.abs(y-np.interp(knots,anchors,rule.at(anchors)))
        index = int(error.argmax())
        if error[index] < .4:
            break
        replace = min((i for i in range(1,8) if i not in locked),
                      key=lambda i: abs(anchors[i]-knots[index]))
        if not anchors[replace-1] < knots[index] < anchors[replace+1]:
            break
        anchors[replace] = knots[index]
        locked.add(replace)
    return anchors if start<end else anchors[::-1]


def polygon_grid(rows, rails):
    # Adjacent cells share the very same curve on a common boundary.
    x = np.broadcast_to([r.at(0) for r in rails], (len(rows), len(rails))).copy()
    for _ in range(7):
        y = np.array([r.at(pos) for r, pos in zip(rows, x)])
        x = np.array([r.at(pos) for r, pos in zip(rails, y.T)]).T
    if np.any(np.diff(x, axis=1) < 4) or np.any(np.diff(y, axis=0) < 5):
        return []
    if all(row.source not in ("fold_ridge_traced", "header_ridge_recovered") for row in rows):
        # Sample all cells in one pass, retaining the original winding and
        # separate forward/backward linspace rounding for each side.
        cells = np.empty((len(rows)-1, len(rails)-1, 32, 2))
        cells[:, :, :9, 0] = np.linspace(x[:-1,:-1], x[:-1,1:], 9, axis=-1)
        cells[:, :, 16:25, 0] = np.linspace(x[1:,1:], x[1:,:-1], 9, axis=-1)
        cells[:, :, 9:16, 1] = np.linspace(y[:-1,1:], y[1:,1:], 9, axis=-1)[:,:,1:-1]
        cells[:, :, 25:, 1] = np.linspace(y[1:,:-1], y[:-1,:-1], 9, axis=-1)[:,:,1:-1]
        for j in range(len(rows)-1):
            cells[j,:,:9,1] = rows[j].at(cells[j,:,:9,0])
            cells[j,:,16:25,1] = rows[j+1].at(cells[j,:,16:25,0])
        for i in range(len(rails)-1):
            cells[:,i,9:16,0] = rails[i+1].at(cells[:,i,9:16,1])
            cells[:,i,25:,0] = rails[i].at(cells[:,i,25:,1])
        return list(cells.reshape(-1,32,2))
    cells = []
    for j in range(len(rows)-1):
        for i in range(len(rails)-1):
            xt = _row_samples(rows[j],x[j,i],x[j,i+1])
            xb = _row_samples(rows[j+1],x[j+1,i+1],x[j+1,i])
            yr = np.linspace(y[j,i+1], y[j+1,i+1], 9)
            yl = np.linspace(y[j+1,i], y[j,i], 9)
            cells.append(np.column_stack((
                np.r_[xt, rails[i+1].at(yr)[1:-1], xb, rails[i].at(yl)[1:-1]],
                np.r_[rows[j].at(xt), yr[1:-1], rows[j+1].at(xb), yl[1:-1]],
            )))
    return cells


def map_cells(cells, roi, rotation, shape):
    x0, y0, x1, y1 = roi
    w, h = x1-x0, y1-y0
    ow, oh = (h, w) if rotation % 2 else (w, h)
    if len(cells) and all(len(cell) == len(cells[0]) for cell in cells):
        pts = np.asarray(cells)
        x = (pts[...,0]+.5)*ow/shape[1]-.5
        y = (pts[...,1]+.5)*oh/shape[0]-.5
        if rotation == 1:
            x, y = w-1-y, x
        elif rotation == 2:
            x, y = w-1-x, h-1-y
        elif rotation == 3:
            x, y = y, h-1-x
        return np.stack((np.clip(x,0,w-1)+x0, np.clip(y,0,h-1)+y0), axis=-1).tolist()
    mapped = []
    for cell in cells:
        x = (cell[:,0]+.5)*ow/shape[1]-.5
        y = (cell[:,1]+.5)*oh/shape[0]-.5
        x, y = ((x, y), (w-1-y, x), (w-1-x, h-1-y), (y, h-1-x))[rotation]
        mapped.append(np.column_stack((np.clip(x,0,w-1)+x0, np.clip(y,0,h-1)+y0)).tolist())
    return mapped
