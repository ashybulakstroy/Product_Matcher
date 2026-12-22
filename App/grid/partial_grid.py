"""Recover a review-only grid from a partially visible four-column table."""
import numpy as np
from printed_rule_grid import Rule, mask_rules, polygon_grid, map_cells


def partial_grid(mask, roi):
    h, w = mask.shape
    if h > 2*w or w > 2.65*h:
        return
    rails = sorted(mask_rules(mask == 2, 1), key=lambda r: r.at(h/2))
    if len(rails) != 5:
        return
    x = np.array([r.at(h/2) for r in rails])
    widths = np.diff(x)/w
    if not (.035 < widths[0] < .19 and .35 < widths[1] < .62
            and .07 < widths[2] < .24 and .12 < widths[3] < .32):
        return
    starts = np.array([r.start for r in rails])
    stops = np.array([r.stop for r in rails])
    top = np.median(starts[2:])
    bottom = np.median(stops[2:])
    # Shortened left rails with surviving right-hand separators, or a
    # shallow table with all five rails starting well below its top.
    left_gap = bottom > .82*h and max(stops[:2]) < bottom-.09*h
    header_gap = w > 2*h and min(starts) > .24*h and np.ptp(starts) < .08*h
    left_gap = left_gap and not header_gap
    if not (left_gap or header_gap):
        return
    rows = sorted((r for r in mask_rules(mask == 1, 0)
                   if r.stop > x[-1]-.06*w and r.start < (x[3]-.03*w if left_gap else x[2]-.04*w)
                   and top-.06*h <= r.at(x[2]) <= bottom+.02*h),
                  key=lambda r: r.at(x[2]))
    if not 3 <= len(rows) <= 14:
        return
    if left_gap and not (rows[-1].start > x[1] and rows[-1].at(x[2]) > max(stops[:2])):
        return
    if header_gap and (len(rows) != 3 or rows[-1].at(x[2]) < .65*h):
        return
    if min(np.diff([r.at(x[2]) for r in rows])) < 8:
        return

    def extend(rule, length):
        # Fit only the visible portion. Quadratic extrapolation across an
        # occlusion can move the estimated corner far outside the receipt.
        t = np.linspace(rule.start, rule.stop, 25)
        values = rule.at(t)
        slope, intercept = np.polyfit(t, values, 1)
        knots = np.r_[0., t, length-1.]
        return Rule(rule.axis, knots, np.r_[intercept, values, slope*(length-1)+intercept],
                    rule.start, rule.stop)

    lines = [extend(r,w) for r in rows]
    columns = [extend(r,h) for r in rails]
    cells = polygon_grid(lines,columns)
    if not cells:
        return
    estimated = []
    for j,r in enumerate(rows[:-1]):
        for k in range(4):
            pair = rows[j:j+2]
            sides = rails[k:k+2]
            if (any(line.start > x[k]+.05*w for line in pair)
                    or any(side.start > r.at(x[k])+.04*h or
                           side.stop < rows[j+1].at(x[k])-.04*h for side in sides)):
                estimated.append(j*4+k)
    return dict(status="review_required", reason="left_gap" if left_gap else "header_gap",
                row_count=len(rows)-1, columns=4, estimated_cell_indices=estimated,
                cells=map_cells(cells,roi,0,mask.shape))
