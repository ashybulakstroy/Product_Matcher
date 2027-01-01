"""FastestDet receipt boundaries followed by validated four-column geometry."""

from concurrent.futures import ThreadPoolExecutor
import time
import numpy as np
import cv2
import onnxruntime as ort
from fast_receipt_grid import _candidate, _strokes, grid, pipeline


class FastestGrid:
    def __init__(self, path=None):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(path or pipeline.ROOT / "models/fastest_grid.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )

    def solve(self, image):
        return self.solve_with_prefetch(image, None)

    def solve_with_prefetch(self, image, prefetch, *, segmenter=None):
        h, w = image.shape[:2]
        small = cv2.resize(image, (160, 224), interpolation=cv2.INTER_LINEAR)
        x = np.ascontiguousarray(small.transpose(2, 0, 1)[None], dtype=np.float32) / 255
        coords = self.session.run(["bounds"], {"image": x})[0]
        if (
            coords.shape != (4,)
            or not np.isfinite(coords).all()
            or np.any((coords < 0) | (coords > 1))
        ):
            return None, "invalid_bounds"
        return improved(image, coords * [w, h, w, h], prefetch=prefetch, segmenter=segmenter,
                        template_lookup=getattr(self,'template_lookup',None))


def rails(im, box, *, expanded=False, angles=None, tops=None):
    x, y, u, v = box
    width = u - x
    if width < 60 or not 0.18 < (v - y) / width < 4.6:
        return
    if not expanded and not 0.28 < (v - y) / width < 2.85:
        return
    pad = 0.15 * width
    l, t = max(0, int(x - pad)), max(0, int(y - pad))
    if expanded:
        t = 0
    crop = im[t : (None if expanded else int(v + pad)), l : int(u + pad)]
    scale = 560 / width
    gray = cv2.cvtColor(cv2.resize(crop, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 5
    )
    mask = cv2.morphologyEx(
        cv2.transpose(_strokes(cv2.transpose(ink))), cv2.MORPH_CLOSE, np.ones((17, 1), np.uint8)
    )
    lines = []
    contours = {}
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        a, b, w, h = cv2.boundingRect(c)
        if h < 0.48 * (v - y) * scale or w > 0.28 * h:
            continue
        lines.append(np.array([a, b, a + w, b + h]) / scale + [l, t, l, t])
        if angles is not None:
            contours[tuple(lines[-1])] = c
    # Match the four-column layout, excluding nearby paper edges.
    from itertools import combinations

    if not 5 <= len(lines) <= 10:
        return
    best = 1e9
    for group in combinations(sorted(lines, key=lambda r: r[0]), 5):
        arr = np.array(group)
        mid = arr[:, [0, 2]].mean(1)
        span = mid[-1] - mid[0]
        if span < 0.68 * width:
            continue
        ratios = np.diff(mid) / span
        if min(ratios) < 0.045 or ratios[1] < 0.32:
            continue
        err = np.abs(ratios - [0.1, 0.49, 0.16, 0.25]).sum()
        err += np.abs(arr[:, [1, 3]] - np.median(arr[:, [1, 3]], axis=0)).sum() / width
        if err < best:
            best, lines = err, arr
    if best > 0.65:
        return
    top, bottom = np.median(lines[:, [1, 3]], axis=0)
    if top - t < 4 or t + crop.shape[0] - bottom < 4:
        return
    if lines[-1, 2] - lines[0, 0] < 0.68 * width:
        return
    if angles is not None:
        for line in lines:
            dx,dy,_,_ = cv2.fitLine(contours[tuple(line)], cv2.DIST_L2,0,.01,.01).ravel()
            if abs(dy) > .95:
                angles.append(float(np.degrees(np.arctan(-dx/dy))))
    if tops is not None:
        tops.extend(lines[:,1])
    return np.array([min(lines[:, 0]), top, max(lines[:, 2]), bottom])


def _wrapped_product(image, cells):
    """Require multiple text lines but one centred entry in each numeric cell."""
    for column, cell in enumerate(cells):
        corners = np.float32(cell)[[0, 8, 16, 24]]
        width = np.linalg.norm(corners[1]-corners[0])
        height = np.linalg.norm(corners[3]-corners[0])
        if min(width, height) < 30:
            return False
        h = min(160, round(float(height)))
        w = min(480, round(float(width*h/height)))
        if w < 24:
            return False
        transform = cv2.getPerspectiveTransform(
            corners, np.float32([[0,0],[w,0],[w,h],[0,h]]))
        patch = cv2.warpPerspective(image, transform, (w,h))
        dx, dy = round(.09*w), round(.08*h)
        gray = cv2.cvtColor(patch[dy:-dy, dx:-dx], cv2.COLOR_BGR2GRAY)
        ink = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV,19,12)
        density = (ink > 0).mean(axis=1)
        # A horizontal divider across a numeric cell suggests a missed rule.
        if column != 1 and density.max() > .60:
            return False
        active = (density > .045).astype(np.uint8)
        active = cv2.morphologyEx(active[:,None], cv2.MORPH_CLOSE,
                                  np.ones((3,1),np.uint8)).ravel()
        edges = np.flatnonzero(np.diff(np.r_[0,active,0])).reshape(-1,2)
        bands = [(a/len(active), b/len(active)) for a,b in edges if b-a >= 2]
        if column == 1:
            if len(bands) < 3 or bands[0][0] > .3 or bands[-1][1] < .7:
                return False
        elif len(bands) != 1:
            return False
        else:
            a,b = bands[0]
            if not (.07 <= b-a <= .35 and .40 <= (a+b)/2 <= .60):
                return False
    return True


def repair(im, e, fragmented, *, top_limit=None):
    roi, edges = pipeline.area_for_table(im, dict(xyxy=e,top_limit=top_limit))
    x, y, u, v = roi
    if edges or (e[3] - e[1]) < 0.215 * (e[2] - e[0]):
        return
    if not 0.23 < (v - y) / (u - x) < 4.6:
        return
    crop = im[y:v, x:u]
    width = 440 if (v - y) < 0.45 * (u - x) else 600
    original = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(
        original,
        (width, round(width * (v - y) / (u - x))),
    )
    ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 17, 6
    )
    ink[:, : max(0, round((e[0] - x) * width / (u - x)) - 4)] = 0
    ink[:, round((e[2] - x) * width / (u - x)) + 4 :] = 0

    def stroke(a, n):
        a = cv2.dilate(a, np.ones((3, 1), np.uint8))
        a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((1, 4), np.uint8))
        return cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((1, n), np.uint8))

    vert = stroke(ink.T.copy(), 32).T
    hor = stroke(ink, 26)
    if fragmented:
        # Preserve thin sloping rules by testing local directions separately.
        src = cv2.dilate(ink, np.ones((3, 1), np.uint8))
        src = cv2.morphologyEx(src, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
        for dy in (-4, -2, 2, 4):
            kernel = np.zeros((5, 31), np.uint8)
            cv2.line(kernel, (0, 2 - dy // 2), (30, 2 + dy // 2), 1)
            hor |= cv2.morphologyEx(src, cv2.MORPH_OPEN, kernel)
    elif width == 440:
        hor = stroke(cv2.dilate(ink, np.ones((3, 1), np.uint8)), 36)
    hor[vert != 0] = 0
    shape = gray.shape
    vertical = grid.mask_rules(vert != 0, 1)
    horizontal = grid.mask_rules(hor != 0, 0)
    fit = grid.select_rules(horizontal, vertical, shape, set(edges))
    if not fit or len(fit[1]) != 5:
        return
    rows, rails, center, error = fit
    for rule in rows + rails:
        rule.source = rule.source.replace("unet_mask", "morphology")
    rows, rails = grid.refine(original, 0, shape, rows, rails)
    rows = grid.recover_rows(original, 0, shape, rows, rails)
    grid.refine_name_separator(original, shape, rows, rails)
    gaps = np.diff([r.at(center) for r in rows])
    # A tall item may contain wrapped text. Require extra evidence before
    # accepting a gap that might be two merged products.
    wrapped = None
    if len(gaps) > 4 and gaps.max() > 1.75 * np.median(gaps):
        if gaps.max() > 2.4 * np.median(gaps):
            return
        if fragmented:
            tall = np.flatnonzero(gaps > 1.75 * np.median(gaps))
            if len(tall) != 1 or not 0 < tall[0] < len(gaps)-1:
                return
            wrapped = int(tall[0])
    result = pipeline.blank_result()
    result.update(roi=roi, route="geometry", receipt_length="unknown")
    pipeline.finalize_geometry(result, original, rows, rails, shape, roi, error, edges,
                               expanded_top=top_limit is not None)
    if result["state"] != "candidate_supported":
        return
    if fragmented and result["min_row_support"] < 0.50:
        return
    pts = np.array(result["cells"]).reshape(-1, 2)
    limits = np.array([pts[:, 1].min(), pts[:, 1].max()])
    if max(abs(limits - e[[1, 3]])) > 0.55 * np.diff(limits)[0] / result["row_count"]:
        return
    result["total_row"] = pipeline.total_row(im, result)
    if result["total_row"]["state"] == "boxed_candidate":
        if wrapped is not None:
            if result["min_column_support"] < .65:
                return
            started = time.perf_counter()
            cells = np.asarray(result["cells"]).reshape(len(gaps),4,32,2)
            if not _wrapped_product(im, cells[wrapped]):
                return
            result["timings_ms"]["wrapped_product"] = pipeline.elapsed(started)
        return result


def _direct_long_grid(image, bounds, segmenter):
    aspect = (bounds[3] - bounds[1]) / (bounds[2] - bounds[0])
    size = 384 if aspect < 2 else 448 if aspect < 2.4 else 576
    roi, edges = pipeline.area_for_table(image, dict(xyxy=bounds))
    result = pipeline.fit_grid_roi(image, segmenter, roi, edges, resolution=size)
    if result["state"] != "candidate_supported" or result.get("columns") != 4:
        return
    ys = np.asarray(result["cells"]).reshape(-1, 2)[:, 1]
    pitch = np.ptp(ys) / result["row_count"]
    if max(abs(ys.min() - bounds[1]), abs(ys.max() - bounds[3])) >= .55 * pitch:
        return
    result["total_row"] = pipeline.total_row(image, result)
    if result["total_row"]["state"] == "boxed_candidate":
        result.update(route="direct", receipt_length="unknown")
        return result


def _tilted_short(im, bounds, angles):
    """Deskew a failed short grid only when four independent rails agree."""
    if len(angles) < 4:
        return
    angle = float(np.median(angles))
    if not 2.5 <= abs(angle) <= 12 or sum(abs(a-angle)<1.8 for a in angles)<4:
        return
    h,w = im.shape[:2]
    x,y,u,v = bounds
    pad = int(.20*(u-x))
    l,t = max(0,int(x)-pad),max(0,int(y)-pad)
    crop = im[t:int(v)+pad,l:int(u)+pad]
    center = ((x+u)/2-l,(y+v)/2-t)
    matrix = cv2.getRotationMatrix2D(center,angle,1)
    flat = cv2.warpAffine(crop,matrix,crop.shape[1::-1],borderMode=cv2.BORDER_REPLICATE)
    box = rails(flat,bounds-[l,t,l,t])
    if box is None:
        return
    result = repair(flat,box,False)
    if not result or result['min_row_support'] < .5:
        return
    inverse = cv2.invertAffineTransform(matrix)
    inverse[:,2] += [l,t]
    def restore(points):
        return np.asarray(points) @ inverse[:,:2].T + inverse[:,2]
    cells = restore(result['cells'])
    amount = restore(result['total_row']['amount'])
    pts = np.vstack((cells.reshape(-1,2),amount))
    if np.any(pts<0) or np.any(pts>[w-1,h-1]):
        return
    result['cells'] = cells.tolist()
    result['total_row']['amount'] = amount.tolist()
    if result['total_row'].get('label_region'):
        result['total_row']['label_region'] = np.clip(restore(result['total_row']['label_region']),0,[w-1,h-1]).tolist()
    for rule in result['rules']:
        rule['polyline'] = np.clip(restore(rule['polyline']),0,[w-1,h-1]).tolist()
    result['roi'] = np.r_[pts.min(0),np.ceil(pts.max(0))+1].astype(int).tolist()
    result['deskew_degrees'] = angle
    return result


def _short_grid(im, box, segmenter, reason):
    """Use the existing detector box for compact grids before invoking PicoDet."""
    if segmenter is None or reason not in ("no_rails","broken_rows","shape_or_edge","vertical_profile"):
        return
    x,y,u,v = box
    width = u-x
    if width < 180 or not .22*width < v-y < .46*width:
        return
    h,w = im.shape[:2]
    pad = int((.065 if reason in ("shape_or_edge", "vertical_profile") else .075)*width)
    roi = [max(0,int(x-pad)),max(0,int(y-pad)),min(w,int(u+pad)),min(h,int(v+pad))]
    edges = [side for side,limit in (("left",x),("right",w-u)) if limit<=4]
    touching = [side for side,edge in (("left",roi[0]==0),("right",roi[2]==w)) if edge]
    if reason=="no_rails" and not edges and touching:
        # Padding can reach the frame. Look for horizontal ink near the
        # actual image frame rather than choosing a side by detector rounding.
        band = cv2.cvtColor(im[roi[1]:roi[3]],cv2.COLOR_BGR2GRAY)
        reach = max(10,int(.04*width))
        def support(side):
            strip = band[:,:reach] if side=="left" else band[:,-reach:]
            dark = cv2.adaptiveThreshold(strip,255,cv2.ADAPTIVE_THRESH_MEAN_C,
                                         cv2.THRESH_BINARY_INV,15,6)
            return int((np.count_nonzero(dark,axis=1)>.4*reach).sum())
        left = support("left") if "left" in touching else 0
        right = support("right") if "right" in touching else 0
        if max(left,right)>=2 and left!=right:
            edges = ["left" if left>right else "right"]
    if len(edges)>1:
        return
    start = time.perf_counter()
    source = im
    if reason=="broken_rows":
        l,t,r,b = roi
        gray = cv2.cvtColor(im[t:b,l:r],cv2.COLOR_BGR2GRAY)
        enhanced = cv2.addWeighted(gray,3,cv2.GaussianBlur(gray,(0,0),5),-2,0)
        source = im.copy()
        source[t:b,l:r] = cv2.cvtColor(enhanced,cv2.COLOR_GRAY2BGR)
    size = 576 if reason=="no_rails" else 320
    result = pipeline.fit_grid_roi(source,segmenter,roi,edges,resolution=size)
    if result["state"] not in ("candidate_supported","visible_part_only") or result.get("columns")!=4:
        return
    pts = np.asarray(result["cells"]).reshape(-1,2)
    pitch = np.ptp(pts[:,1])/result["row_count"]
    if max(abs(pts[:,1].min()-y),abs(pts[:,1].max()-v)) > .6*pitch:
        return
    result["total_row"] = pipeline.total_row(im,result)
    if result["total_row"]["state"]!="boxed_candidate":
        return
    result.update(route="direct",receipt_length="unknown")
    result["timings_ms"]["short_grid"] = pipeline.elapsed(start)
    return result


def _compact_geometry(im, box):
    """Recover a vertically shifted detector box from complete horizontal rules."""
    x,y,u,v = box
    width = u-x
    if width < 180 or not .22*width < v-y < .46*width:
        return
    l,_,r,_ = pipeline.area_for_table(im,dict(xyxy=box))[0]
    t,b = max(0,int(y-.45*width)),min(len(im),int(v+.45*width))
    gray = cv2.cvtColor(im[t:b,l:r],cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,15,5)
    contours = cv2.findContours(_strokes(ink),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    lines = [(l+p,t+q,l+p+w,t+q+h) for p,q,w,h in map(cv2.boundingRect,contours)
             if w>.75*width and h<.08*width]
    if len(lines)<4:
        return
    left,top,right,bottom = zip(*lines)
    if max(np.ptp(left),np.ptp(right))>.08*width or max(bottom)-min(top)>.9*width:
        return
    bounds = [min(left),min(top),max(right),max(bottom)]
    result = _candidate(im,[dict(xyxy=bounds)],{"start":time.perf_counter()})
    if result and result["row_count"] == len(lines)-1:
        return result


def improved(im, box, *, prefetch=None, segmenter=None, template_lookup=None):
    angles = [] if 0 < box[3]-box[1] < box[2]-box[0] else None
    tops = []
    e = rails(im, box, angles=angles, tops=tops)
    if e is None:
        if prefetch and box[3]-box[1] > 2.3*(box[2]-box[0]):
            prefetch(paper=True)
        e = rails(im, box, expanded=True, angles=angles, tops=tops)
    if e is None:
        compact = _compact_geometry(im,box)
        if compact:
            return compact, "compact_geometry"
        short = _short_grid(im,box,segmenter,"no_rails")
        if short:
            return short, "short_unet"
        return None, "no_rails"
    audit = {"start": time.perf_counter()}
    # Keep the median for validation, but include the highest rail in the crop.
    # Ignore a lone long stroke extending far above its neighbour.
    w = e[2] - e[0]
    first, second = sorted(tops)[:2]
    original_top = max(0,int(e[1]-max(26,round(.04*w))))
    top_limit = None
    if original_top and first-original_top < 4 and second-first <= .04*w:
        top_limit = max(0,int(first-max(8,.018*w)))
    tables = [dict(xyxy=e.tolist(), score=1.0, top_limit=top_limit)]
    roi, _ = pipeline.area_for_table(im, tables[0])
    l, t, r, b = roi
    # A learned layout only changes the order of attempts. All line, row and
    # total checks still run on the current photo. Standalone tools have no memory.
    if template_lookup:
        hint = template_lookup(im, e)
        if hint:
            start = time.perf_counter()
            candidate = repair(im, e, hint['route']=='wrapped_product', top_limit=top_limit)
            if candidate and candidate['row_count']==hint['rows']:
                mesh = np.asarray(candidate['cells']).reshape(-1,4,32,2)
                widths = np.linalg.norm(mesh[:,:,8]-mesh[:,:,0],axis=2).mean(0)
                if np.max(abs(widths/widths.sum()-hint['widths'])) < .025:
                    candidate['timings_ms']['template_repair'] = pipeline.elapsed(start)
                    return candidate, hint['route']
    # Remove only the side margins beyond the confirmed outer rails.
    result = _candidate(
        im, tables, audit, rail_bounds=(e[0] - l - 0.012 * w, e[2] - l + 0.012 * w)
    )
    if result:
        pts = np.array(result["cells"]).reshape(-1, 2)
        limits = np.array([pts[:, 1].min(), pts[:, 1].max()])
        pitch = (limits[1] - limits[0]) / result["row_count"]
        if max(abs(limits - e[[1, 3]])) > 0.55 * pitch:
            return None, "end_rows"
    if not result:
        fragmented = audit["decision"] == "broken_rows"
        if fragmented and prefetch:
            prefetch()
        if fragmented and segmenter is not None and e[3] - e[1] > 1.75 * w:
            # Geometry uses only the read-only image, independent of the U-Net session.
            with ThreadPoolExecutor(max_workers=1) as pool:
                backup = pool.submit(repair, im, e, fragmented, top_limit=top_limit)
                direct = _direct_long_grid(im, e, segmenter)
                if direct is not None:
                    return direct, "direct_unet"
                result = backup.result()
        else:
            result = repair(im, e, fragmented, top_limit=top_limit)
        if result:
            return result, "wrapped_product" if "wrapped_product" in result["timings_ms"] else "repair"
        if angles and audit["decision"] == "vertical_profile" and e[3]-e[1] < w:
            start = time.perf_counter()
            result = _tilted_short(im,e,angles)
            if result:
                result["timings_ms"]["deskew_repair"] = pipeline.elapsed(start)
                return result, "tilted_geometry"
        # Only after geometric repairs fail, validate the compact ROI with
        # U-Net before paying for a second full-frame table detector.
        short = _short_grid(im,e,segmenter,audit["decision"])
        if short:
            return short, "short_unet"
    return result, audit["decision"]
