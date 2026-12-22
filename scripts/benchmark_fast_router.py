"""Experimental speed-first router; one pass per input, no OCR, no silent fallback.

This is a conservative experiment, not an independently validated production gate.
Uses the local project-18 geometry copy; never imports the benchmark runner.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'App' / 'grid')]
from receipt_roi_validator import ReceiptValidator
from App.geometry.autogrid_gridrefine_v3.fitter import fit_grid
from App.geometry.grid_completeness import audit_printed_rows

TEMP = Path(os.environ['TEMP']) / 'grid_speed_first_router'
OUT = ROOT / 'reports/быстрый_роутер_данные.json'

def ms(t):
    return (time.perf_counter() - t) * 1000

def padded(box, w, h):
    x0, y0, x1, y1 = box
    return [max(0, math.floor(x0 - 10)), max(0, math.floor(y0 - 10)),
            min(w, math.ceil(x1 + 10)), min(h, math.ceil(y1 + 10))]

def nodes_from_fit(r, roi):
    x0, y0, x1, y1 = roi
    xref, yref = int(x0 + .45*(x1-x0)), int(y0 + .52*(y1-y0))
    result = []
    for y0ref, hc in zip(r['h_positions'], r['h_curves']):
        row = []
        for x0ref, vc in zip(r['v_positions'], r['v_curves']):
            x, y = float(x0ref), float(y0ref)
            for _ in range(12):
                y = float(np.polyval(hc, (x-xref)/500))
                x = float(np.polyval(vc, (y-yref)/500))
            row.append([x, y])
        result.append(row)
    return np.asarray(result, float)

def gate(image, roi, r):
    if r.get('status') != 'CURVES_FITTED':
        return False, 'fit_' + str(r.get('status')), None
    hp, vp = r.get('h_positions', []), r.get('v_positions', [])
    x0, y0, x1, y1 = roi
    if len(hp) < 3 or len(vp) != 5:
        return False, 'boundary_count', None
    if min(np.diff(hp)) < 8 or max(np.diff(hp)) > .5*(y1-y0):
        return False, 'horizontal_spacing', None
    if min(np.diff(vp)) <= 4:
        return False, 'vertical_spacing', None
    try:
        nodes = nodes_from_fit(r, roi)
        if not np.isfinite(nodes).all():
            return False, 'invalid_intersections', None
        if (np.diff(nodes[:,:,0], axis=1) <= 4).any() or (np.diff(nodes[:,:,1], axis=0) <= 4).any():
            return False, 'crossing_lines', None
        if nodes[:,:,0].min() < x0+4 or nodes[:,:,0].max() > x1-4 or nodes[:,:,1].min() < y0+4 or nodes[:,:,1].max() > y1-4:
            return False, 'grid_hits_roi_edge', None
        ok, info = audit_printed_rows(image[y0:y1, x0:x1], nodes - np.array([x0,y0]), paper_bbox=None)
        return bool(ok), 'audit_pass' if ok else 'audit_' + str(info.get('reason')), info
    except Exception as exc:
        return False, 'gate_exception_' + type(exc).__name__, None

def run(detector, image):
    start = time.perf_counter(); t = time.perf_counter()
    boxes = detector.table(image); detect_ms = ms(t)
    out = {'boxes': boxes, 'route': None, 'decision': 'not_confident', 'reason': None,
           'timings_ms': {'picodet': detect_ms}, 'fit': None, 'audit': None}
    overlay = image.copy(); h,w = image.shape[:2]
    if len(boxes) != 1:
        out.update(route='NOT_CONFIDENT', reason='table_not_found' if not boxes else 'multiple_tables')
    else:
        out['route'] = 'TABLE_PRIOR_SINGLE'
        roi = padded(boxes[0]['xyxy'], w, h); out['roi'] = roi
        t = time.perf_counter()
        try:
            fit = fit_grid(image, roi, relaxed_horizontal_support=False, anchor_right=False)
            out['timings_ms']['fit'] = ms(t)
            overlay = fit.get('overlay', overlay)
            out['fit'] = {k: fit.get(k) for k in ('status','horizontal_boundaries','vertical_boundaries','h_positions','v_positions')}
            t = time.perf_counter(); ok, why, audit = gate(image, roi, fit)
            out['timings_ms']['gate'] = ms(t); out['audit'] = audit; out['reason'] = why
            if ok:
                out['decision'] = 'candidate_passed_checks'
        except Exception as exc:
            out['timings_ms']['fit_or_error'] = ms(t)
            out['reason'] = 'exception_' + type(exc).__name__
        x0,y0,x1,y1 = roi
        cv2.rectangle(overlay, (x0,y0), (x1,y1), (0,165,255), max(2,w//400))
    out['timings_ms']['total'] = ms(start)
    return out, overlay

def main():
    TEMP.mkdir(exist_ok=True); cv2.setNumThreads(4)
    inventory = json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
    previous = json.loads((ROOT/'reports/однопроходный_эксперимент_сетки_данные.json').read_text(encoding='utf8'))
    t = time.perf_counter(); detector = ReceiptValidator(threads=4); load = ms(t)
    blank = np.full((240,180,3),255,np.uint8); detector.table(blank)
    try: fit_grid(blank,[0,0,180,240],relaxed_horizontal_support=False,anchor_right=False)
    except Exception: pass
    result = {'setup': {'runs_per_photo': 1, 'warmup': 'synthetic only', 'threads': 4, 'model_load_ms': load,
                       'strategy': 'one PicoDet, at most one fit and audit; uncertain => no automatic fallback',
                       'note': 'candidate checks are uncalibrated; rotation and completeness not verified; existing App is local copy of project 18'}, 'images': []}
    for i in range(54):
        x = inventory[i]; t = time.perf_counter()
        im = cv2.imdecode(np.fromfile(str(ROOT/x['path']),np.uint8),1); read_ms = ms(t)
        record, overlay = run(detector, im)
        cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY,84])[1].tofile(str(TEMP/f'{i}.jpg'))
        result['images'].append({'index': i, 'path': x['path'], 'sha256': x['sha256'], 'read_ms': read_ms,
                                 'experiment': record, 'previous': previous['images'][i]})
        OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        print(i, record['decision'], record['reason'], round(record['timings_ms']['total']), flush=True)

if __name__ == '__main__':
    main()
