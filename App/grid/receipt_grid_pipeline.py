"""Shared grid fitting and PicoDet route for receipt photographs."""
from collections import Counter
import math
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort
from wired_table_rec.table_structure_unet import TSRUnet

from printed_fold_repair import repair_fold, selective_fold
from printed_total import total_row
from printed_rule_grid import (
    align_printed_rows, follow_frame_edge, line_mask, map_cells, polygon_grid, recover_rows, refine,
    refine_name_separator, trace,
)

ROOT = Path(__file__).resolve().parents[2]


def elapsed(start):
    return (time.perf_counter()-start)*1000


def area_for_table(image, table):
    w, h = image.shape[1], image.shape[0]
    x0, y0, x1, y1 = table["xyxy"]
    pad = max(26, round(.04*(x1-x0)))
    # The detector box is quantized to its 608 px input, so a table cut by the
    # frame can sit a few pixels clear of the edge.
    limit = max(4, round(.01*min(w, h)))
    edges = [name for name,gap in zip(("left","top","right","bottom"),(x0,y0,w-x1,h-y1)) if gap <= limit]
    top = max(0,math.floor(y0-pad))
    if table.get('top_limit') is not None:
        top = min(top,table['top_limit'])
    return [max(0,math.floor(x0-pad)),top,
            min(w,math.ceil(x1+pad)),min(h,math.ceil(y1+pad))], edges


UNET_CPU_THREADS = 4  # Shared by normal inference and 768 px retries.


def model(*, threads=UNET_CPU_THREADS, dynamic_block=None):
    path = str(ROOT/"models/unet.onnx")
    segmenter = TSRUnet({"model_path":path,"use_cuda":False,
                         "intra_op_num_threads":threads,"inter_op_num_threads":1})
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    if dynamic_block is None and threads == 4:
        dynamic_block = 2
    if dynamic_block is not None:
        options.add_session_config_entry("session.dynamic_block_base", str(dynamic_block))
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    # The detector, FairScan and the segmenter run sequentially. Idle ONNX
    # worker threads should release the CPU for the next stage.
    options.add_session_config_entry("session.intra_op.allow_spinning","0")
    options.add_session_config_entry("session.inter_op.allow_spinning","0")
    segmenter.session.session = ort.InferenceSession(path,sess_options=options,
                                                     providers=["CPUExecutionProvider"])
    segmenter.parallel_tiles = threads >= 4
    return segmenter


def blank_result():
    return {"state":"not_confident", "reasons":[], "timings_ms":{},
            "cells":[], "rules":[], "roi":None, "frame_edges":[]}


def solve(image, detector, segmenter, *, begin=None, missing_table_fallback=None,
          refine_folds=False, compare_folds=False):
    begin = time.perf_counter() if begin is None else begin
    result = _solve_products(image, detector, segmenter, begin=begin,
                             missing_table_fallback=missing_table_fallback,
                             refine_folds=refine_folds, compare_folds=compare_folds)
    if result["state"] == "not_confident" and not compare_folds:
        started = time.perf_counter()
        retry = _retry_grid(image, detector, segmenter, result, refine_folds)
        if retry is not None:
            retry["initial_reasons"] = result["reasons"]
            retry["initial_timings_ms"] = result["timings_ms"]
            result = retry
        result["timings_ms"]["retry"] = elapsed(started)
    if not result["cells"] and not result.get("partial_grid") and "missing_table_on_regular_paper" in result["reasons"]:
        from grid_recovery import locate_missing
        review = locate_missing(image,segmenter)
        if review:
            result["partial_grid"] = dict(review,status="review_required")
    if result.get("partial_grid") and not result["cells"]:
        partial = result["partial_grid"]
        result.update({k:partial[k] for k in ("row_count","columns","cells")})
        result["header_rows"] = int(partial.get("reason") != "header_gap")
        result["total_row"] = total_row(image,result,review=True)
    result.pop("_attempted_roi", None)
    result.pop("_attempted_compact", None)
    start = time.perf_counter()
    if "total_row" not in result:
        result["total_row"] = total_row(image, result)
    result["timings_ms"]["total_row"] = elapsed(start)
    result["timings_ms"]["internal_total"] = elapsed(begin)-result.get("comparison_only_ms",0)
    return result


def _merged_fragments(boxes):
    """Join side-by-side detections split by a blank print stripe or fold."""
    if len(boxes) < 2:
        return None
    boxes = sorted(([float(v) for v in b] for b in boxes), key=lambda b: b[0])
    left = min(b[0] for b in boxes)
    top = min(b[1] for b in boxes)
    right = max(b[2] for b in boxes)
    bottom = max(b[3] for b in boxes)
    width, height = right-left, bottom-top
    if width <= 0 or height <= 0 or not .18 < height/width < 4.6:
        return None
    area = width*height
    if any((u-x)*(v-y) < .08*area for x,y,u,v in boxes):
        return None
    if sum((u-x)*(v-y) for x,y,u,v in boxes) < .60*area:
        return None
    for i, (x,y,u,v) in enumerate(boxes):
        if v-y < .60*height:
            return None
        neighbours = False
        for j, (a,c,d,e) in enumerate(boxes):
            if i == j:
                continue
            overlap_y = max(0, min(v,e)-max(y,c))
            overlap_x = max(0, min(u,d)-max(x,a))
            gap_x = max(0, max(x,a)-min(u,d))
            if overlap_y >= .60*min(v-y, e-c) and (overlap_x > 0 or gap_x <= .15*width):
                neighbours = True
                break
        if not neighbours:
            return None
    return [left, top, right, bottom]


def _inside_frame(points, edges, shape):
    """Cells may touch the frame only on the sides where the table is clipped."""
    h, w = shape[:2]
    lo, hi = points.min(axis=0), points.max(axis=0)
    return not ((lo[0] <= 3 and "left" not in edges) or (lo[1] <= 3 and "top" not in edges)
                or (hi[0] >= w-4 and "right" not in edges) or (hi[1] >= h-4 and "bottom" not in edges))


def _retry_grid(image, detector, segmenter, previous, refine_folds):
    # Optional experimental policy. Standard callers retain both retry attempts.
    policy = getattr(segmenter, "retry_policy", None)
    if previous.get("retry_skipped") == "partial_grid" and not refine_folds:
        return
    if policy is not None and not refine_folds:
        if policy.skip(previous):
            previous["retry_skipped"] = "weak_vertical_support"
            return
        segmenter = policy.segmenter
    if previous.get("retry_skipped"):
        return
    roi = previous["roi"]
    edges = previous["frame_edges"]
    if edges:
        return
    merged = None
    if previous["reasons"] == ["roi_ambiguous"]:
        # Collapse duplicate detections nested inside one table. A blank thermal
        # stripe can instead split the table into side-by-side fragments.
        boxes = [t["xyxy"] for t in detector.table(image)]
        if not boxes:
            return
        outer = max(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]))
        l,t,r,b = outer
        nested = all(
            max(0,min(r,u)-max(l,x))*max(0,min(b,v)-max(t,y)) >= .95*(u-x)*(v-y)
            for x,y,u,v in boxes
        )
        if not nested:
            merged = _merged_fragments(boxes)
            if merged is None:
                return
            outer = merged
        roi, edges = area_for_table(image, {"xyxy":outer})
    elif previous["reasons"] == ["missing_table_on_regular_paper"]:
        from long_receipt_grid import paper_roi
        x,y,u,v = paper_roi(image.shape, previous["paper"])
        tables = detector.table(image[y:v,x:u])
        if len(tables) != 1:
            return
        box = np.asarray(tables[0]["xyxy"]) + [x,y,x,y]
        roi, edges = area_for_table(image, {"xyxy":box})
    if not roi or (edges and merged is None):
        return
    l,t,r,b = roi
    pad = round(min(r-l,b-t)/6)
    expanded = [max(0,l-pad),max(0,t-pad),min(image.shape[1],r+pad),min(image.shape[0],b+pad)]
    regions = (roi, expanded)
    if (not refine_folds and previous.get("tile_count", 1) > 1
            and previous["reasons"] == ["grid_profile_missing"]
            and expanded[3]-expanded[1] <= 2.65*(expanded[2]-expanded[0])):
        # A wider crop can include both table edges in one U-Net pass.
        regions = (expanded, roi)
    # Two overlapping windows can cover moderately elongated portrait tables.
    # Keep the original 768 retries if the cheaper candidate fails validation.
    attempts = [(region, 768, 1.45, False) for region in regions]
    if (not refine_folds and 2.65 < (b-t)/(r-l) <= 2.04*1.70
            and getattr(segmenter, "compact_retry", True)):
        if (previous.get("route") == "fairscan_tiled"
                and previous["reasons"] == ["grid_profile_missing"]):
            attempts.insert(0, (roi, 640, 2.04, True))
        elif (not previous.get("_attempted_compact") and previous.get("route") == "picodet"
              and previous["reasons"] == ["weak_printed_support"]):
            attempts.insert(0, (roi, 512, 2.04, False))
    if (not refine_folds and merged is None and previous["reasons"] == ["roi_ambiguous"]
            and min(r-l,b-t) >= .85*max(r-l,b-t)):
        # The nested detections agree on the outer box. Try a smaller
        # single pass before the original two full-resolution attempts.
        attempts.insert(0, (roi, 608, 1.45, False))
    if not refine_folds and merged is not None:
        # A single pass over the joined region is cheaper than the 768 attempts.
        attempts.insert(0, (roi, 512, 1.45, False))
    for region, size, aspect, enhance in attempts:
        if size == 768 and region == previous.get("_attempted_roi"):
            continue
        source = image
        if enhance:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            enhanced = cv2.createCLAHE(2.0, (12, 12)).apply(gray)
            source = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        candidate = fit_grid_roi(source,segmenter,region,edges,resolution=size,
                                 tile_aspect=aspect,align_ink=True,refine_folds=refine_folds)
        if (not refine_folds and region == roi and previous.get("route") == "fairscan_tiled"
                and candidate.get("tile_count", 1) >= 3
                and expanded[3]-expanded[1] > 2.65*(expanded[2]-expanded[0])
                and set(candidate["reasons"]) == {"weak_printed_support", "table_end_uncertain"}
                and getattr(segmenter, "skip_weak_expansion", True)):
            # FairScan already covers the paper. Further expansion adds background.
            box = previous["paper"]["box"]
            if l <= box[0] and t <= box[1] and r >= box[2] and b >= box[3]:
                previous["retry_skipped"] = "weak_full_paper_expansion"
                return
        if (candidate["state"] not in ("candidate_supported", "visible_part_only")
                or candidate["row_count"] < 3):
            continue
        points = np.asarray(candidate["cells"]).reshape(-1,2)
        if not _inside_frame(points, set(edges), image.shape):
            continue
        candidate["total_row"] = total_row(image, candidate)
        if candidate["total_row"]["state"] != "boxed_candidate":
            continue
        if merged is not None:
            candidate["retry_method"] = "merged_fragments"
        elif size == 608:
            candidate["retry_method"] = "nested_single"
        elif size != 768:
            candidate["retry_method"] = "two_tiles_clahe" if enhance else "two_tiles"
        for key in ("paper","receipt_length","table_ratio"):
            if key in previous:
                candidate[key] = previous[key]
        candidate["route"] = ("fairscan_picodet" if previous["route"] == "fairscan_no_grid"
                              else previous["route"]) + "_retry"
        return candidate


def _rail_risk(crop):
    """Look for a clipped lower rail or uneven starts of interior separators."""
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(cv2.resize(crop, (400, round(400*h/w))), cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 17, 6)
    vertical = cv2.dilate(ink, np.ones((1, 3), np.uint8))
    vertical = cv2.morphologyEx(vertical, cv2.MORPH_CLOSE, np.ones((3, 1), np.uint8))
    vertical = cv2.morphologyEx(vertical, cv2.MORPH_OPEN, np.ones((42, 1), np.uint8))
    height, width = gray.shape
    starts = []
    border_strokes = set()
    for contour in cv2.findContours(vertical, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, dx, dy = cv2.boundingRect(contour)
        if y == 0 and dy > .3*height:
            if x == 0:
                border_strokes.add("left")
            if x+dx == width:
                border_strokes.add("right")
        if (x+dx >= width-1 and y > .3*height and dy > .3*height
                and y+dy >= .95*height):
            return "clipped"
        if (.1*width < x < .8*width and dy > .75*height and y < .1*height):
            starts.append(y)
    # Strokes touching both upper corners can be background or paper edges.
    if len(border_strokes) < 2 and len(starts) == 3 and max(starts)-min(starts) > .035*width:
        return "uneven"
    return None


def _early_candidate(image, segmenter, roi, size, *, enhance=False):
    source = image
    if enhance:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.createCLAHE(2., (12, 12)).apply(gray)
        source = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    result = fit_grid_roi(source, segmenter, roi, [], resolution=size,
                          tile_aspect=2.04 if enhance or size == 512 else 1.45, align_ink=True)
    if result["state"] != "candidate_supported" or result["row_count"] < 3:
        return
    pts = np.asarray(result["cells"]).reshape(-1, 2)
    if np.any(pts.min(0) <= 3) or np.any(pts.max(0) >= np.array(image.shape[1::-1])-4):
        return
    result["total_row"] = total_row(image, result)
    if result["total_row"]["state"] == "boxed_candidate":
        return result


def _solve_products(image, detector, segmenter, *, begin=None, missing_table_fallback=None,
                    refine_folds=False, compare_folds=False):
    begin = time.perf_counter() if begin is None else begin
    result = blank_result()
    timings = result["timings_ms"]
    start = time.perf_counter()
    tables = detector.table(image)
    detection_ms = elapsed(start)
    if not tables and missing_table_fallback is not None:
        if refine_folds or compare_folds:
            result = missing_table_fallback(image,segmenter,refine_folds=refine_folds,
                                            compare_folds=compare_folds)
        else:
            result = missing_table_fallback(image,segmenter)
        total = elapsed(begin)-result.get("comparison_only_ms",0)
        result["timings_ms"].update(picodet=detection_ms,internal_total=total)
        return result
    timings["picodet"] = detection_ms
    result["route"] = "picodet"
    result["receipt_length"] = "unknown"
    if len(tables) != 1:
        result["reasons"].append("roi_missing" if not tables else "roi_ambiguous")
        timings["internal_total"] = elapsed(begin)
        return result
    roi, edges = area_for_table(image, tables[0])
    x0,y0,x1,y1 = tables[0]["xyxy"]
    short,long = sorted((x1-x0,y1-y0))
    result["table_ratio"] = long/max(1,short)
    if result["table_ratio"] >= 2.65:
        result["receipt_length"] = "long_table"
    if not edges and not (refine_folds or compare_folds):
        l,t,r,b = roi
        aspect = (b-t)/(r-l)
        target = None
        if aspect > 2.65 and getattr(detector, "fragmented", False):
            pad = round((r-l)/6)
            box = [max(0,l-pad),max(0,t-pad),min(image.shape[1],r+pad),min(image.shape[0],b+pad)]
            if box[3]-box[1] <= 2.65*(box[2]-box[0]):
                target = box
        elif 2 <= aspect <= 2.65:
            gray = cv2.cvtColor(cv2.resize(image[t:b,l:r], (160,224)), cv2.COLOR_BGR2GRAY)
            if cv2.mean(cv2.subtract(cv2.blur(gray,(1,9)),gray))[0] < 14:
                target = roi
        if 2 <= aspect <= 2.65 and target is not None:
            if _rail_risk(image[t:b,l:r]) == "clipped":
                pad = round((r-l)/6)
                target = [max(0,l-pad),max(0,t-pad),min(image.shape[1],r+pad),min(image.shape[0],b+pad)]
        elif 1.25 < aspect < 2 and getattr(detector, "fragmented", False):
            if _rail_risk(image[t:b,l:r]) == "uneven":
                target = roi
        if (target is None and 2.65 < aspect <= 2.04*1.70
                and getattr(segmenter, "compact_retry", True)):
            compact = _early_candidate(image, segmenter, roi, 512)
            if compact:
                compact.update(route="picodet", table_ratio=result["table_ratio"],
                               receipt_length=result["receipt_length"], early_method="two_tiles")
                compact["timings_ms"].update(picodet=detection_ms, internal_total=elapsed(begin))
                return compact
            result["_attempted_compact"] = True
        if target is not None:
            size = 688 if aspect < 1.45 else 768
            candidate = _early_candidate(image, segmenter, target, size)
            if candidate:
                candidate.update(route="picodet", table_ratio=result["table_ratio"],
                                 receipt_length=result["receipt_length"],
                                 early_method="expanded" if target != roi else "resolution")
                candidate["timings_ms"].update(picodet=detection_ms, internal_total=elapsed(begin))
                return candidate
            if size == 768:
                result["_attempted_roi"] = target
    fit_grid_roi(image,segmenter,roi,edges,result=result,refine_folds=refine_folds,
                 compare_folds=compare_folds)
    timings["internal_total"] = elapsed(begin)-result.get("comparison_only_ms",0)
    return result


def fit_grid_roi(image, segmenter, roi, edges, *, result=None, resolution=None, tile_aspect=1.75,
                 align_ink=False, refine_folds=False, compare_folds=False):
    if result is None:
        result = blank_result()
    timings = result["timings_ms"]
    result.update(roi=roi,frame_edges=edges)
    x0,y0,x1,y1 = roi
    crop = image[y0:y1, x0:x1]
    h,w = crop.shape[:2]
    if w > 2.65*h:
        turned = cv2.rotate(crop,cv2.ROTATE_90_COUNTERCLOCKWISE)
        rotated_sides = {"left":"bottom","right":"top","top":"left","bottom":"right"}
        fit_grid_roi(turned,segmenter,[0,0,h,w],[rotated_sides[side] for side in edges],
                     result=result,resolution=resolution,tile_aspect=tile_aspect,align_ink=align_ink,
                     refine_folds=refine_folds,compare_folds=compare_folds)
        _undo_roi_rotation(result,x0,y0,w,roi,edges)
        if "fold_baseline" in result:
            _undo_roi_rotation(result["fold_baseline"],x0,y0,w,roi,edges)
        return result
    long = h > 2.65*w
    near_square = min(h,w)/max(h,w) > .87
    if resolution is None:
        resolution = 448 if long or near_square else 512
    start = time.perf_counter()
    mask, tiles = line_mask(segmenter,crop,resolution,tiles=True,tile_aspect=tile_aspect)
    timings["unet"] = elapsed(start)
    start = time.perf_counter()
    fitted = trace(crop,mask,edges)
    timings["trace"] = elapsed(start)
    result["tile_count"] = tiles
    result["model_resolution"] = resolution
    if fitted is None:
        result["reasons"].append("grid_profile_missing")
        if (result.get("route") == "picodet" and not edges and tiles == 1
                and not (refine_folds or compare_folds)
                and getattr(segmenter, "partial_recovery", True)):
            from partial_grid import partial_grid
            partial = partial_grid(mask, roi)
            if partial:
                result.update(partial_grid=partial, retry_skipped="partial_grid")
                return result
        if (getattr(segmenter, "early_exit", False) and result.get("route") == "picodet"
                and not edges and tiles == 1 and not (refine_folds or compare_folds)
                and max(mask.shape) <= 2 * min(mask.shape)):
            from printed_rule_grid import mask_rules
            cols = mask_rules(mask == 2, 1)
            rows = mask_rules(mask == 1, 0)
            tall = sum(r.stop-r.start >= .70*mask.shape[0] for r in cols)
            wide = sum(r.stop-r.start >= .70*mask.shape[1] for r in rows)
            if tall < 5 and 3 <= wide <= 12 and len(rows) >= len(cols):
                result["retry_skipped"] = "weak_vertical_support"
        return result
    rotation, shape, (rows,rails,_,endpoint_error) = fitted
    start = time.perf_counter()
    gray = cv2.cvtColor(np.ascontiguousarray(np.rot90(crop, rotation)), cv2.COLOR_BGR2GRAY)
    if any(rail.source == "image_edge" for rail in rails):
        rails = [follow_frame_edge(gray,shape,rail,rows,rails) if rail.source == "image_edge" else rail
                 for rail in rails]
    rows,rails = refine(gray,0,shape,rows,rails)
    rows = recover_rows(gray,0,shape,rows,rails)
    if rotation == 0 and len(rows) >= 2:
        from grid_recovery import split_header
        rows = split_header(crop,segmenter,shape,rows,rails,mask)
    # Tall, narrow tables can lose a separator in the text of a wrapped name.
    if align_ink or (len(rows) >= 16 and gray.shape[0] >= 2 * gray.shape[1]):
        rows = align_printed_rows(crop,rotation,shape,rows,rails)
    refine_name_separator(gray, shape, rows, rails)
    timings["pixel_refinement"] = elapsed(start)
    original_rows = rows
    if refine_folds or compare_folds:
        start = time.perf_counter()
        orientation = ("left","bottom","right","top")
        at_top = any(orientation[(orientation.index(side)+rotation)%4]=="top" for side in edges)
        rows, audit = repair_fold(crop,rotation,shape,rows,rails,allow_header=not at_top)
        timings["fold_refinement"] = elapsed(start)
        if audit:
            result["fold_repair"] = audit
    else:
        start = time.perf_counter()
        rows, audit = selective_fold(gray, shape, rows, rails)
        timings["fold_refinement"] = elapsed(start)
        if audit:
            result["fold_repair"] = audit
    _finalize_grid(result,rows,rails,shape,roi,rotation,endpoint_error,edges)
    if rows is not original_rows and not result["cells"]:
        # The candidate must preserve the original table topology.
        recovered = blank_result()
        _finalize_grid(recovered,original_rows,rails,shape,roi,rotation,endpoint_error,edges)
        previous_ms = timings["polygon_and_checks"]
        timings["polygon_and_checks"] = previous_ms+recovered["timings_ms"].pop("polygon_and_checks")
        recovered.pop("timings_ms")
        result.update(recovered,roi=roi,frame_edges=edges)
        result["fold_repair"].update(reverted=True,snapped={},header_recovered=False)
        return result
    audit = result.get("fold_repair",{})
    if compare_folds and (audit.get("snapped") or audit.get("header_recovered")):
        start = time.perf_counter()
        original = blank_result()
        _finalize_grid(original,original_rows,rails,shape,roi,rotation,endpoint_error,edges)
        result["fold_baseline"] = original
        result["comparison_only_ms"] = elapsed(start)
    return result


def _undo_roi_rotation(result, x0, y0, width, roi, edges):
    result["cells"] = [[[x0+width-1-y,y0+x] for x,y in polygon] for polygon in result["cells"]]
    for rule in result["rules"]:
        rule["polyline"] = [[x0+width-1-y,y0+x] for x,y in rule["polyline"]]
    if "rotation_ccw" in result:
        result["rotation_ccw"] = (90+result["rotation_ccw"]) % 360
    result.update(roi=roi,frame_edges=edges)


def _header_corner(gray, shape, row, rails):
    """Anchor the outer span to a continuous dark stroke near the crop boundary."""
    sx, sy = gray.shape[1]/shape[1], gray.shape[0]/shape[0]
    for outer, inner in ((rails[0],rails[1]),(rails[-1],rails[-2])):
        a,b = [r.at(row.at(r.at(0))) for r in (outer,inner)]
        if row.at(a)*sy > 22 or (row.at(b)-row.at(a))*sy < 3 or abs(b-a)*sx < 28:
            continue
        xs = np.linspace(a,b,49)[3:-3]
        x = np.rint((xs+.5)*sx-.5).astype(int)
        y = np.rint((row.at(xs)+.5)*sy-.5).astype(int)
        if x.min()<0 or x.max()>=gray.shape[1] or y.min()<8 or y.max()+8>=len(gray):
            continue
        band = gray[y+np.arange(-8,9)[:,None],x].astype(float)
        contrast = np.minimum(band[:-6],band[6:])-band[3:-3]
        valid = contrast.max(0)>12
        if valid.mean()<.75:
            continue
        observed = y+contrast.argmax(0)-5
        points = np.column_stack((x,observed))[valid].astype('f')
        dx,dy,x0,y0 = cv2.fitLine(points,cv2.DIST_HUBER,0,.01,.01).ravel()
        if abs(dx)<.95:
            continue
        def fitted(pos):
            return (y0+(((pos+.5)*sx-.5)-x0)*dy/dx+.5)/sy-.5
        residual = abs(y0+(x-x0)*dy/dx-observed)
        if ((residual<1.5)&valid).mean()<.72 or abs(fitted(b)-row.at(b))*sy>3:
            continue
        if abs(fitted(a)-row.at(a))*sy>6:
            continue
        knots = np.unique(np.r_[row.knots,a,b])
        curve = row.at(knots)
        side = knots<=b if a<b else knots>=b
        curve[side] = fitted(knots[side])
        row = type(row)(0,knots,curve,row.start,row.stop,row.support,row.source)
    return row


def finalize_geometry(result, gray, rows, rails, shape, roi, error, edges, *, expanded_top=False):
    """Share selective repair across plain and reconstructed FastestDet grids."""
    start = time.perf_counter()
    adjusted, audit = selective_fold(gray, shape, rows, rails)
    timings = result["timings_ms"]
    timings["fold_refinement"] = elapsed(start)
    if expanded_top:
        start = time.perf_counter()
        header = _header_corner(gray,shape,adjusted[0],rails)
        if header is not adjusted[0]:
            adjusted = [header,*adjusted[1:]]
            audit['header_corner_refined'] = True
        timings["header_corner"] = elapsed(start)
    if audit:
        result["fold_repair"] = audit
    _finalize_grid(result, adjusted, rails, shape, roi, 0, error, edges)
    if adjusted is not rows and result["state"] == "not_confident":
        result.update(cells=[], rules=[], reasons=[], state="not_confident")
        audit.update(reverted=True, snapped={})
        previous = timings["polygon_and_checks"]
        _finalize_grid(result, rows, rails, shape, roi, 0, error, edges)
        timings["polygon_and_checks"] += previous


def _finalize_grid(result, rows, rails, shape, roi, rotation, endpoint_error, edges):
    timings = result["timings_ms"]
    start = time.perf_counter()
    cells = polygon_grid(rows,rails)
    result["cells"] = map_cells(cells,roi,rotation,shape)
    sources = Counter(r.source for r in [*rows,*rails])
    # Keep the original photo coordinates, including provenance of the cap.
    for rule in [*rows,*rails]:
        coords = (np.column_stack((rule.knots,rule.curve)) if rule.axis == 0
                  else np.column_stack((rule.curve,rule.knots)))
        if rule.source == "image_edge":
            # Restrict the cap drawing to the reconstructed table.
            x = rule.curve[0]
            y0, y1 = rows[0].at(x), rows[-1].at(x)
            for _ in range(3):
                x = float(rule.at((y0+y1)/2))
                y0, y1 = rows[0].at(x), rows[-1].at(x)
            stops = np.linspace(y0, y1, 33)
            coords = np.column_stack((rule.at(stops), stops))
        result["rules"].append({"axis":"row" if rule.axis==0 else "column",
                                "source":rule.source,"contrast_support":rule.support,
                                "polyline":map_cells([coords],roi,rotation,shape)[0]})
    result.update(rotation_ccw=rotation*90, row_count=len(rows)-1, columns=len(rails)-1,
                  endpoint_error_before_recovery=endpoint_error, sources=dict(sources))
    reasons = result["reasons"]
    min_rows = min(row.support for row in rows)
    min_rails = min((rail.support for rail in rails if rail.source!="image_edge"),default=0)
    result.update(min_row_support=min_rows,min_column_support=min_rails)
    final_error = max(
        np.median([abs(rows[0].at(r.at(r.start))-r.start) for r in rails[:2]]),
        np.median([abs(rows[-1].at(r.at(r.stop))-r.stop) for r in rails[:2]]),
    )
    result["endpoint_error"] = float(final_error)
    if not cells:
        reasons.append("grid_intersections_invalid")
    if min_rows < .31 or min_rails < .35:
        reasons.append("weak_printed_support")
    if final_error > max(13, shape[0]*.042):
        reasons.append("table_end_uncertain")
    if edges:
        reasons.append("at_image_edge")
    if not reasons:
        result["state"]="candidate_supported"
    elif reasons == ["at_image_edge"]:
        result["state"]="visible_part_only"
    timings["polygon_and_checks"] = elapsed(start)
