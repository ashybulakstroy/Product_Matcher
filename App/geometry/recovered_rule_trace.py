"""Trace a recovered boundary on printed pixels, without a global line fit."""
import numpy as np


class ExtendedVerticalRule:
    """Measured upper extension; exact original evaluation below the join."""
    def __init__(self, base, points, shape, join):
        from .geometry_lab.structure_diagnostics import PolylineRule
        self.axis = 'v'
        self.base = base
        self.join = float(join)
        self.extent = shape[0]
        self.extension = PolylineRule(points, 'v', shape)
        self.domain = (self.extension.domain[0], max(base.domain[1], self.join))
        self.support = base.support
        self.position = float(self.eval(0.))

    def eval(self, coord):
        y = np.asarray(coord)*self.extent+self.extent/2
        return np.where(y < self.join, self.extension.eval(coord), self.base.eval(coord))


def trace_vertical_extensions(vertical, upper, old_top, response, matrix, shape, pad):
    """Measure only the new bands, with a bounded, continuous original join."""
    import cv2
    from .geometry_lab.algorithms import intersection
    inverse = np.linalg.inv(matrix)
    result, records = [], []
    for base in vertical:
        start = intersection(base, upper, shape)
        finish = intersection(base, old_top, shape)
        limits = cv2.perspectiveTransform(np.float32([[start, finish]]), matrix)[0]
        y0 = max(0, int(np.floor(limits[0, 1]))-2)
        y1 = min(response.shape[0], int(np.ceil(limits[1, 1]))+3)
        level = float(np.mean(limits[:, 0]))+pad
        path, diag = trace_boundary(response[y0:y1].T, level, radius=10)
        patch_points = np.column_stack((path[:, 1]-pad, path[:, 0]+y0))
        points = cv2.perspectiveTransform(patch_points.astype(np.float32)[None], inverse)[0].astype(float)
        keep = points[:, 1] < finish[1]-2
        points = points[keep]
        if len(points) < 10:
            raise ValueError('recovered_vertical_short_extension')
        offset = abs(float(points[-1, 0])-float(base.eval((points[-1, 1]-shape[0]/2)/shape[0])))
        if offset > 3:
            raise ValueError('recovered_vertical_discontinuous_join:' + str(offset))
        points = np.vstack((points, finish))
        rule = ExtendedVerticalRule(base, points, shape, finish[1])
        result.append(rule)
        records.append({**diag, 'join_offset_px': offset,
                        'source_points': points.round(3).tolist()})
    return result, records


def trace_boundary(response, level, *, radius=18, min_strength=3):
    """Follow a locally continuous ridge inside a narrow recovery corridor.

    Every column is measured. Only short broken-ink gaps are interpolated;
    neither endpoint may be obtained by extrapolating the middle of the rule.
    """
    lo = max(0, int(round(level))-radius)
    hi = min(response.shape[0], int(round(level))+radius+1)
    strip = np.asarray(response[lo:hi], float)
    if strip.shape[0] < 3 or strip.shape[1] < 20:
        raise ValueError('recovered_trace_empty_corridor')
    strength = strip.T
    n, m = strength.shape
    local = 3*(strength >= min_strength) + np.minimum(strength, 25)/10
    local -= .015*np.abs(np.arange(lo, hi)-level)[None, :]
    back = np.zeros((n, m), np.int16)
    score = local[0].copy()
    states = np.arange(m)
    for x in range(1, n):
        transitions = []
        for step in (-2, -1, 0, 1, 2):
            previous = states+step
            valid = (previous >= 0) & (previous < m)
            transitions.append(np.where(valid, score[previous.clip(0, m-1)]-.65*abs(step), -1e9))
        transitions = np.asarray(transitions)
        best = transitions.argmax(axis=0)
        back[x] = states + best-2
        score = transitions[best, states]+local[x]
    indices = np.empty(n, int)
    indices[-1] = int(score.argmax())
    for x in range(n-2, -1, -1):
        indices[x] = back[x+1, indices[x+1]]
    supported = strength[np.arange(n), indices] >= min_strength
    thirds = [float(a.mean()) for a in np.array_split(supported, 3)]
    longest = run = 0
    for ok in supported:
        run = 0 if ok else run+1
        longest = max(longest, run)
    endpoint_window = min(6, n)
    if (supported.mean() < .75 or min(thirds) < .65 or
            longest > max(12, round(.035*n)) or
            not supported[:endpoint_window].any() or not supported[-endpoint_window:].any()):
        raise ValueError('recovered_trace_insufficient_ink:' + str({
            'thirds': thirds, 'longest_gap': longest,
            'left': bool(supported[:endpoint_window].any()),
            'right': bool(supported[-endpoint_window:].any())}))
    observed = np.flatnonzero(supported)
    # Endpoints must be measured nearby; interpolate only across the verified
    # short gaps, with constant extension of at most five pixels at the ends.
    path = np.interp(np.arange(n), observed, indices[observed]+lo)
    points = np.column_stack((np.arange(n), path))
    return points, {'method': 'continuous_pixel_ridge', 'samples': n,
                    'coverage': float(supported.mean()), 'thirds': thirds,
                    'max_gap_px': longest,
                    'endpoint_gap_px': [int(observed[0]), int(n-1-observed[-1])],
                    'patch_points': points[::max(1, n//80)].round(3).tolist()}
