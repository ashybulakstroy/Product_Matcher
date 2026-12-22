"""Locate a boxed grand total below the rectangular product grid, without OCR."""
import cv2
import numpy as np


def total_row(image, grid, *, review=False):
    if not grid["cells"] or (not review and grid["state"] == "not_confident"):
        return {"state": "grid_unavailable"}
    columns = grid["columns"]
    if columns != 4:
        return {"state": "unsupported_layout"}

    last = np.asarray(grid["cells"][-columns:])
    edge = np.vstack([p[24:16:-1] for p in last] + [last[-1, 16]])
    axis = edge[-1] - edge[0]
    width = np.linalg.norm(axis)
    if width < 100:
        return {"state": "low_resolution"}
    unit = axis / width
    u = (edge-edge[0]) @ unit * (600/width)
    if np.any(np.diff(u) <= 0):
        return {"state": "invalid_edge"}
    down = np.array([-unit[1], unit[0]]) * (width/600)
    def project(x, y):
        top = np.stack([np.interp(x,u,v) for v in edge.T],axis=-1)
        return top + np.asarray(y)[...,None]*down

    # Sample outside the detector crop, using the local curvature of the last rule.
    coords = project(np.arange(601), np.arange(64)[:,None]).astype(np.float32)
    strip = cv2.remap(image,coords,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    gray = cv2.cvtColor(strip,cv2.COLOR_BGR2GRAY).astype(np.float32)
    def ridge(a):
        return np.minimum(a[:-4],a[4:])-a[2:-2]

    h,w = image.shape[:2]
    def cell(a,b,top,bottom,slope=0):
        xs = np.r_[a,u[(u>a)&(u<b)],b]
        return np.vstack([project(xs,top),project(xs[::-1],bottom+slope*(xs[::-1]-500))])

    horizontal = np.minimum(gray[:-8],gray[8:])-gray[4:-4]
    vertical = ridge(gray.T).T
    xs = np.arange(430,585)
    slopes = np.arange(-5,6)*.01
    offsets = np.rint(slopes[:,None]*(xs-500)).astype(int)
    support = (horizontal[np.arange(22,50)[:,None,None]+offsets,xs]>5).mean(axis=2)
    level,angle = np.unravel_index((support-abs(slopes)*.5).argmax(),support.shape)
    y,slope = int(level)+26,float(slopes[angle])
    left = (vertical[4:y-3,218:432]>5).mean(axis=0)
    x = int(left.argmax())+220
    info = dict(bottom_support=round(float(support.max()),3),
                left_support=round(float(left.max()),3))
    if support.max()<.32 or left.max()<.42:
        return dict(state="weak_border", **info)
    if (gray[4:y-3,425:590] < np.median(gray[4:y-3,425:590])-25).mean()<.025:
        return dict(state="no_amount_ink", **info)
    amount = cell(x,600,0,y,slope)
    clipped = np.clip(amount,0,[w-1,h-1])
    if np.max(abs(amount-clipped)) > width*.012:
        return dict(state="out_of_frame", **info)
    return dict(state="boxed_candidate", amount=clipped.tolist(),
                label_region=np.clip(cell(0,x,0,y),0,[w-1,h-1]).tolist() if x<406 else None, **info)
