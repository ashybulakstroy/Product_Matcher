"""Upright four-column path. Fall back to the standard solver on uncertainty."""
from concurrent.futures import ThreadPoolExecutor
import time

import cv2
import numpy as np

import printed_rule_grid as grid
import receipt_grid_pipeline as pipeline
from receipt_roi_validator import MEAN, STD, ReceiptValidator


_RGB = (np.arange(256, dtype=np.float32)[:, None, None] / 255 - MEAN) / STD


class FastDetector(ReceiptValidator):
    """Apply the same PicoDet normalization once per possible channel value."""

    def table(self, im):
        h, w = im.shape[:2]
        small = cv2.resize(im, (608, 800), interpolation=cv2.INTER_CUBIC)
        image = cv2.LUT(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), _RGB)
        pred, count = self.session.run(None, {
            "image": np.ascontiguousarray(image.transpose(2, 0, 1)[None]),
            "scale_factor": np.array([[800/h, 608/w]], np.float32),
        })
        return [{"score": float(v[1]), "xyxy": v[2:6].tolist()}
                for v in pred[:int(count[0])] if int(v[0]) == 0 and v[1] >= .5]


class AutoDetector(FastDetector):
    """Reuse one GPU worker per batch. A failed worker stays disabled for the batch."""
    def __init__(self, cpu=False, *, fastest=True, weights=None):
        self.fastest = None
        self.fastest_error = None
        if fastest:
            from fastest_grid import FastestGrid
            try:
                self.fastest = FastestGrid(weights)
            except Exception as exc:
                self.fastest_error = str(exc)
        self.fallback_reason = None
        self.backend = 'cpu'
        if not cpu:
            try:
                from hybrid_picodet import HybridSession
                self.session = HybridSession()
                self.backend = 'directml_features_cpu_boxes'
                return
            except (OSError, RuntimeError, ImportError, ValueError) as exc:
                self.fallback_reason = str(exc)
        super().__init__(allow_spinning=False)

    def table(self, im):
        if self.backend == 'cpu':
            return super().table(im)
        try:
            return super().table(im)
        except (OSError, RuntimeError, ValueError) as exc:
            self.fallback_reason = str(exc)
            self.close()
            super().__init__(allow_spinning=False)
            return super().table(im)

    def close(self):
        if self.backend != 'cpu':
            self.session.close()
            self.backend = 'cpu'


class _Detected:
    """Cache only the current full frame. Paper crops need their own detections."""

    def __init__(self, detector, image):
        self.detector = detector
        self.image = image
        self.tables = detector.table(image)

    def table(self, image):
        return self.tables if image is self.image else self.detector.table(image)


def _strokes(ink):
    a = cv2.dilate(ink, np.ones((3, 1), np.uint8))
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8))
    return cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((1, 42), np.uint8))


def _spans(mask):
    return _lengths(grid.rule_contours(mask))


def _lengths(contours):
    return [w - 1 for _, _, w, h in map(cv2.boundingRect, contours) if w >= 2*h]


def _screen(crop, rail_bounds=None, *, reuse=False):
    h, w = crop.shape[:2]
    original = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(original,
                      (600, round(600*h/w)), interpolation=cv2.INTER_LINEAR)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 15, 5)
    ink[:, :12] = ink[:, -12:] = 0
    if rail_bounds is not None:
        # Exclude side clutter after thresholding to avoid synthetic edges.
        left, right = rail_bounds
        ink[:, :max(0, round(left*600/w))] = 0
        ink[:, min(600, round(right*600/w)):] = 0
    vertical = _strokes(cv2.transpose(ink))
    vc = grid.rule_contours(vertical)
    lengths = _lengths(vc)
    longest = max(lengths, default=0)
    rails = [x for x in lengths if x >= .71*longest]
    if longest < .70 * len(gray) or len(rails) != 5:
        return None, "vertical_profile"
    # The amount box can extend two rails by about one row. A larger
    # discrepancy suggests an occlusion or a missing end of the table.
    if longest - min(rails) > .16 * gray.shape[1]:
        return None, "uneven_columns"
    horizontal = _strokes(ink)
    cv2.subtract(horizontal, cv2.transpose(vertical), dst=horizontal)
    hc = grid.rule_contours(horizontal)
    spans = [x for x in _lengths(hc) if x >= .18 * gray.shape[1]]
    complete = sum(x >= .60 * gray.shape[1] for x in spans)
    # Allow the total box plus one split horizontal separator.
    fragments = sum(x < .75 * gray.shape[1] for x in spans)
    if complete < 3 or complete * 2 < len(spans) or fragments > 3:
        return None, "broken_rows"
    if reuse:
        return (horizontal, vertical, hc, vc, original), "eligible"
    return (horizontal, vertical), "eligible"


def _candidate(image, tables, audit, *, rail_bounds=None):
    if len(tables) != 1:
        audit["decision"] = "table_count"
        return
    roi, edges = pipeline.area_for_table(image, tables[0])
    x, y, u, v = roi
    if edges or u <= x or not .38 < (v-y)/(u-x) < 2.6:
        audit["decision"] = "shape_or_edge"
        return
    crop = image[y:v, x:u]
    masks, audit["decision"] = _screen(crop, rail_bounds, reuse=True)
    if masks is None:
        return
    audit["screen_ms"] = pipeline.elapsed(audit["start"])
    horizontal, vertical, hc, vc, original = masks
    shape = horizontal.shape
    rows = grid.rules_from_contours(horizontal, 0, hc)
    rails = grid.rules_from_contours(vertical, 1, vc)
    fit = grid.select_rules(rows, rails, shape, set())
    if not fit or len(fit[1]) != 5:
        audit["decision"] = "profile_failed"
        return
    rows, rails, _, error = fit
    for rule in [*rows, *rails]:
        rule.source = rule.source.replace("unet_mask", "morphology")
    result = pipeline.blank_result()
    result.update(roi=roi, route="geometry", receipt_length="unknown")
    timings = result["timings_ms"]
    timings["trace"] = pipeline.elapsed(audit["start"]) - audit["screen_ms"]
    start = time.perf_counter()
    rows, rails = grid.refine(original, 0, shape, rows, rails)
    rows = grid.recover_rows(original, 0, shape, rows, rails)
    grid.refine_name_separator(original, shape, rows, rails)
    timings["pixel_refinement"] = pipeline.elapsed(start)
    pipeline.finalize_geometry(result, original, rows, rails, shape, roi, error, [],
                               expanded_top=tables[0].get('top_limit') is not None)
    if result["state"] != "candidate_supported":
        audit["decision"] = "grid_failed"
        return
    start = time.perf_counter()
    result["total_row"] = pipeline.total_row(image, result)
    timings["total_row"] = pipeline.elapsed(start)
    if result["total_row"]["state"] != "boxed_candidate":
        audit["decision"] = "total_failed"
        return
    audit["decision"] = "geometry"
    return result


def _sideways_grid(image, fast):
    """Try upright geometry and return all polygons in original photo coordinates."""
    height, width = image.shape[:2]
    for turn in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        result, _ = fast.solve(cv2.rotate(image, turn))
        if not result or result["state"] != "candidate_supported":
            continue
        if result.get("total_row", {}).get("state") != "boxed_candidate":
            continue
        l, t, r, b = result["roi"]
        if turn == cv2.ROTATE_90_CLOCKWISE:
            def restore(points):
                return [[y, height-1-x] for x,y in points]
            result.update(roi=[t,height-r,b,height-l], rotation_ccw=270)
        else:
            def restore(points):
                return [[width-1-y, x] for x,y in points]
            result.update(roi=[width-b,l,width-t,r], rotation_ccw=90)
        result["cells"] = [restore(cell) for cell in result["cells"]]
        for rule in result["rules"]:
            rule["polyline"] = restore(rule["polyline"])
        for key in ("amount", "label_region"):
            if result["total_row"].get(key):
                result["total_row"][key] = restore(result["total_row"][key])
        return result


def _timed_detection(detector, image):
    start = time.perf_counter()
    detected = _Detected(detector, image)
    return detected, pipeline.elapsed(start)


def solve_routed(image, detector, segmenter, *, begin=None, missing_table_fallback=None,
                 overlap_long=True, direct_long=True,
                 refine_folds=False, compare_folds=False):
    begin = time.perf_counter() if begin is None else begin
    start = time.perf_counter()
    audit = {"start": start, "decision": "fold_mode"}
    result = None
    detection_ms = 0.0
    pool = pending = paper_job = None

    def prefetch(*, paper=False):
        # One full-frame detection at most. Geometry retains priority.
        nonlocal pool, pending, paper_job
        if pending is None:
            pool = ThreadPoolExecutor(max_workers=2 if paper else 1)
            pending = pool.submit(_timed_detection, detector, image)
            if paper and hasattr(missing_table_fallback, "with_paper"):
                paper_job = pool.submit(missing_table_fallback.locate_timed, image)

    if not (refine_folds or compare_folds) and getattr(detector, "fastest", None) is not None:
        try:
            fast = detector.fastest
            if hasattr(fast, "solve_with_prefetch"):
                parallel = overlap_long and getattr(detector, "backend", "cpu") != "cpu"
                result, audit["fastest_decision"] = fast.solve_with_prefetch(
                    image, prefetch if parallel else None,
                    segmenter=segmenter if direct_long else None)
            else:
                result, audit["fastest_decision"] = fast.solve(image)
            if result is None and image.shape[1] > 1.3 * image.shape[0]:
                result = _sideways_grid(image, fast)
                if result:
                    audit["fastest_decision"] = "sideways_geometry"
        except Exception as exc:
            detector.fastest_error = str(exc)
            detector.fastest = None
        finally:
            audit["fastest_ms"] = pipeline.elapsed(start)
            if pool is not None:
                pool.shutdown(wait=True)
                audit["picodet_overlapped"] = True
        if result is not None:
            audit["decision"] = "fastest_grid"
            result["timings_ms"]["fastest_grid"] = audit["fastest_ms"]
    if result is None:
        detected, detection_ms = (pending.result() if pending is not None
                                  else _timed_detection(detector, image))
        if not (refine_folds or compare_folds):
            result = _candidate(image, detected.tables, audit)
    if getattr(detector, "fastest_error", None):
        audit["fastest_error"] = detector.fastest_error
    audit["attempt_ms"] = pipeline.elapsed(audit.pop("start"))
    audit.setdefault("screen_ms", audit["attempt_ms"])
    if result is None:
        detected.fragmented = audit.get("fastest_decision") == "broken_rows"
        if paper_job is not None and not detected.tables:
            missing_table_fallback = missing_table_fallback.with_paper(image, paper_job.result())
            audit["fairscan_overlapped"] = True
        result = pipeline.solve(image, detected, segmenter, begin=begin,
                                missing_table_fallback=missing_table_fallback,
                                refine_folds=refine_folds, compare_folds=compare_folds)
    result["routing"] = audit
    if isinstance(detector, AutoDetector):
        import onnxruntime as ort
        result["onnxruntime_version"] = ort.__version__
        result["picodet_backend"] = detector.backend
        result["picodet_worker"] = detector.backend != 'cpu' and detector.session.process is not None
        if detector.fallback_reason:
            result["picodet_fallback"] = detector.fallback_reason
    result["timings_ms"]["picodet"] = detection_ms
    result["timings_ms"]["internal_total"] = pipeline.elapsed(begin)-result.get("comparison_only_ms", 0)
    return result
