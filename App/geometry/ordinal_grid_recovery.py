"""Printed ordinals audit the mesh; missing boundaries require real ink."""
import html
import json
import re
from time import perf_counter

import cv2
import numpy as np


def classify_sequence(observations, threshold=.85):
    matches, mismatches, unknown = [], [], []
    for row, result in observations.items():
        raw = str((result or {}).get('text', '')).strip()
        confidence = float((result or {}).get('confidence') or 0)
        value = int(raw.rstrip('.)')) if re.fullmatch(r'\d{1,4}[.)]?', raw) else None
        item = {'row': int(row), 'raw': raw, 'value': value, 'confidence': confidence,
                'model_id': (result or {}).get('model_id'), 'wall_ms': (result or {}).get('wall_ms')}
        if value is None:
            unknown.append(item)
        elif value == int(row):
            matches.append(item)
        else:
            item['offset'] = value-int(row)
            mismatches.append(item)
    positive = [x for x in mismatches if x['offset'] > 0]
    repeated = any(a['offset'] == b['offset'] and 0 < b['row']-a['row'] <= 2
                   for a, b in zip(positive, positive[1:]))
    return {'status': 'mismatch' if mismatches else 'consistent' if matches else 'unverified',
            'matches': matches, 'mismatches': mismatches, 'unknown': unknown,
            'consistent_shift': repeated,
            'missing_hint': max((x['offset'] for x in positive), default=0)}


def _ordinal_value(result):
    raw = str((result or {}).get('text', '')).strip()
    return int(raw.rstrip('.)')) if re.fullmatch(r'\d{1,4}[.)]?', raw) else None


def _digit_focus_crop(gray):
    """Trim to likely digit ink; drop full-height/width border noise."""
    if gray is None or not getattr(gray, 'size', 0):
        return None
    h, w = gray.shape[:2]
    if h < 4 or w < 4:
        return None
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, centroids = cv2.connectedComponentsWithStats((binary > 0).astype(np.uint8), 8)
    candidates = []
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        cx, cy = centroids[i]
        if area < 8:
            continue
        touches_border = x <= 0 or y <= 0 or x + ww >= w or y + hh >= h
        spans_tall = hh >= h * 0.75
        spans_wide = ww >= w * 0.75
        # reject border-like rulers/noise that span the crop
        if touches_border and (spans_tall or spans_wide) and area < (h * w * 0.35):
            continue
        # prefer compact components near center
        center_dist = ((cx - w / 2) / max(1, w / 2)) ** 2 + ((cy - h / 2) / max(1, h / 2)) ** 2
        score = area - (40 * center_dist)
        candidates.append((score, i, x, y, ww, hh, area))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    _, best, x, y, ww, hh, _ = candidates[0]
    bx0, by0, bx1, by1 = x, y, x + ww, y + hh
    merged = {best}
    changed = True
    while changed:
        changed = False
        for score, i, x, y, ww, hh, area in candidates:
            if i in merged:
                continue
            if x < bx1 + 5 and x + ww > bx0 - 5 and y < by1 + 10 and y + hh > by0 - 10:
                bx0, by0 = min(bx0, x), min(by0, y)
                bx1, by1 = max(bx1, x + ww), max(by1, y + hh)
                merged.add(i)
                changed = True
    pad = 3
    x0, y0 = max(0, bx0 - pad), max(0, by0 - pad)
    x1, y1 = min(w, bx1 + pad), min(h, by1 + pad)
    crop = gray[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    # normalize to a compact, non-elongated patch for recognizer
    ch, cw = crop.shape[:2]
    side = max(ch, cw, 24)
    margin = max(6, side // 8)
    canvas = np.full((side + margin * 2, side + margin * 2), 255, dtype=np.uint8)
    yo = (canvas.shape[0] - ch) // 2
    xo = (canvas.shape[1] - cw) // 2
    canvas[yo:yo + ch, xo:xo + cw] = crop
    return canvas


def _ordinal_variants(image):
    variants = [('original', image)]
    if image is None or not getattr(image, 'size', 0):
        return variants
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape[:2]
    # digit-focused crop first: handles tall/ noisy ordinal cells where full crop confuses OCR
    focused = _digit_focus_crop(gray)
    if focused is not None:
        variants.append(('digit_focus', focused))
        for scale in (2, 3, 4):
            up = cv2.resize(focused, (max(1, focused.shape[1] * scale), max(1, focused.shape[0] * scale)),
                            interpolation=cv2.INTER_CUBIC)
            variants.append((f'digit_focus_x{scale}', up))
            blur = cv2.GaussianBlur(up, (3, 3), 0)
            _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append((f'digit_focus_otsu_x{scale}', otsu))
    for scale in (2, 3):
        up = cv2.resize(gray, (max(1, w*scale), max(1, h*scale)), interpolation=cv2.INTER_CUBIC)
        variants.append((f'gray_x{scale}', up))
        blur = cv2.GaussianBlur(up, (3, 3), 0)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append((f'otsu_x{scale}', otsu))
        variants.append((f'otsu_inv_x{scale}', 255-otsu))
        adapt = cv2.adaptiveThreshold(up, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9)
        variants.append((f'adapt_x{scale}', adapt))
    # widened crop from the center to recover clipped digits
    if w > 4 and h > 4:
        pad_x = max(2, w // 5)
        pad_y = max(2, h // 8)
        canvas = np.full((h + pad_y*2, w + pad_x*2), 255, dtype=np.uint8)
        canvas[pad_y:pad_y+h, pad_x:pad_x+w] = gray
        up = cv2.resize(canvas, (canvas.shape[1]*3, canvas.shape[0]*3), interpolation=cv2.INTER_CUBIC)
        _, otsu = cv2.threshold(cv2.GaussianBlur(up, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        variants.append(('padded_otsu_x3', otsu))
    seen = set()
    out = []
    for name, img in variants:
        key = (name, img.shape[1], img.shape[0])
        if key in seen:
            continue
        seen.add(key)
        out.append((name, img))
    return out


def reread_ordinals(observations, crops, read, *, threshold=.85):
    # Keep the first pass intact for diagnostics. OCR readers return text,
    # whereas only the retry variants used to populate the numeric value.
    observations = dict(observations)
    initial = classify_sequence(observations)
    bad = {item['row'] for item in initial['mismatches'] + initial['unknown']}
    offsets = [item['offset'] for item in initial['mismatches']]
    shifted = initial['consistent_shift'] or len(set(offsets)) < len(offsets)
    nearby = {n+d for n in bad for d in (-1,0,1)}
    attempts = []
    for row, item in observations.items():
        expected = int(row)
        if not shifted and (expected not in nearby or
                (expected not in bad and float(item.get('confidence') or 0)>=threshold)):
            continue
        crop = crops.get(row)
        if crop is None:
            continue
        chosen = None
        for name, variant in _ordinal_variants(crop):
            started = perf_counter()
            result = dict(read(variant, row) or {})
            result.setdefault('wall_ms', round((perf_counter()-started)*1000, 3))
            result['variant'] = name
            result['value'] = _ordinal_value(result)
            attempt = {'row': expected, 'expected': expected, 'variant': name,
                       'raw': result.get('text', ''), 'value': result.get('value'),
                       'confidence': float(result.get('confidence') or 0)}
            if result.get('value') == expected:
                chosen = result
                attempt['accepted'] = True
                attempts.append(attempt)
                break
            attempts.append({**attempt, 'accepted': False})
        if chosen is not None:
            observations[row] = {**observations[row], **chosen, 'reread': True}
    report = classify_sequence(observations)
    report['observations'] = observations
    report['reread_scope'] = 'full' if shifted else 'local'
    report['reread_attempts'] = attempts
    return report


def inspect_ordinals(rect, number_col, crop, read):
    t0 = perf_counter()
    observations, crops = {}, {}
    if number_col is None:
        return {'status': 'unverified', 'observations': {}, 'reason': 'no_number_column'}, crops
    for row in range(1, len(rect.ys)-1):
        cell, _, bbox = crop(rect, row, number_col)
        started = perf_counter()
        result = dict(read(cell, row) or {})
        result.setdefault('wall_ms', round((perf_counter()-started)*1000, 3))
        result['source_bbox'] = bbox
        observations[row] = result
        crops[row] = cell
    report = classify_sequence(observations)
    report.update(observations=observations, elapsed_ms=round((perf_counter()-t0)*1000, 3))
    return report, crops


def confirm_repaired_sequence(before, after):
    """Every reliable shifted witness must reappear at its printed position."""
    verified = {item['row'] for item in after.get('matches', [])}
    witnesses = {item['value'] for item in before.get('mismatches', []) if item['offset'] > 0}
    if (after.get('status') != 'consistent' or len(verified) < 2 or 1 not in verified
            or not witnesses or not witnesses.issubset(verified)):
        raise ValueError('ordinal_recovery_sequence_not_confirmed')


def same_separator(first, second, probe):
    """Two paths sharing ends and most of their span are not two rows."""
    delta = np.abs(first.eval(probe)-second.eval(probe))
    return (float(np.median(delta)) < 2 and float((delta < 3).mean()) >= .75
            and max(float(delta[0]), float(delta[-1])) < 3)


def recover_missing_boundaries(image, rect, report):
    """Scan the affected physical bands; trace only independently visible rules."""
    from .recovered_rule_trace import trace_boundary
    from .trace_printed_rules_v16 import MeasuredPolylineRule
    graph = rect.info.get('source_grid')
    mapping = rect.info.get('cell_mesh') if rect.method == 'original_cells' else rect
    missing = report.get('missing_hint', 0)
    if graph is None or mapping is None or not 1 <= missing <= 4:
        raise ValueError('ordinal_recovery_no_bounded_missing_row_hint')
    if len(mapping.xs) != len(graph['vertical']) or len(mapping.ys) != len(graph['horizontal']):
        raise ValueError('ordinal_recovery_mapping_mismatch')
    xs, ys = list(map(round, mapping.xs)), list(map(round, mapping.ys))
    # A positive jump localizes the lost separator between the last matched
    # ordinal and this band. Include the header when the first item is missing.
    # Avoid repeatedly scanning the same unverified tail after an early jump.
    # Search only up to the first reliable witness for each observed offset.
    bands = set()
    for offset in sorted({x['offset'] for x in report['mismatches'] if x['offset'] > 0}):
        witness = next(x for x in report['mismatches'] if x['offset'] == offset)
        earlier = [x['row'] for x in report['matches'] if x['row'] < witness['row']]
        earlier += [x['row'] for x in report['mismatches']
                    if 0 < x['offset'] < offset and x['row'] < witness['row']]
        # The witness itself can be a merged band whose OCR kept only its
        # second number. Inspect it as well as the bands before the jump.
        bands.update(range(max([0]+earlier), min(witness['row']+1, len(ys)-1)))
    candidates, records, band_records = [], [], []
    for band in sorted(bands):
        x0, x1 = xs[0], xs[-1]
        y0, y1 = ys[band], ys[band+1]
        if y1-y0 < 28:
            continue
        # Include a margin for morphological kernels and reference borders.
        xa, xb = max(0, x0-5), min(mapping.map_x.shape[1], x1+6)
        ya, yb = max(0, y0-5), min(mapping.map_x.shape[0], y1+6)
        patch = cv2.remap(image, mapping.map_x[ya:yb, xa:xb].astype('f'),
                          mapping.map_y[ya:yb, xa:xb].astype('f'), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
        bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 1), np.uint8))
        ridge = cv2.morphologyEx(bh, cv2.MORPH_OPEN, np.ones((1, max(7, min(11, round(.015*(x1-x0))))), np.uint8))
        ridge = ridge[:, x0-xa:x1-xa+1]
        cov = (ridge >= 3).mean(axis=1)
        top, bottom = y0-ya, y1-ya
        # Outer table borders are often darker/thicker than internal rules.
        # Compare a missing internal separator with existing internal borders.
        reference_levels = ([top] if band > 0 else []) + ([bottom] if band+1 < len(ys)-1 else [])
        if not reference_levels:
            continue
        borders = [ridge[max(0, y-3):min(len(ridge), y+4)].max(axis=0).astype(float)
                   for y in reference_levels]
        reference_coverage = float(np.median([(v >= 3).mean() for v in borders]))
        reference_contrast = float(np.median([np.median(v) for v in borders]))
        margin = max(9, round(.12*(y1-y0)))
        trace_radius = max(5, min(12, round(.12*(y1-y0))))
        # A real slanted/bent separator need not occupy one raster row.
        # This broad screen proposes seeds only; the final narrow continuous
        # path must still satisfy the original optical and column thresholds.
        corridor_coverage = (cv2.dilate(ridge, np.ones((2*trace_radius+1, 1), np.uint8)) >= 3).mean(axis=1)
        seed_score = corridor_coverage + .02*cov
        seeds = []
        for y in range(top+margin, bottom-margin):
            if (corridor_coverage[y] >= max(.75, .8*reference_coverage)
                    and seed_score[y] == max(seed_score[max(0, y-4):y+5])):
                if not seeds or y-seeds[-1] > 7:
                    seeds.append(y)
                elif seed_score[y] > seed_score[seeds[-1]]:
                    seeds[-1] = y
        band_records.append({'band': band, 'height': y1-y0, 'trace_radius': trace_radius,
                             'max_single_row_coverage': float(cov[top+margin:bottom-margin].max(initial=0)),
                             'max_corridor_coverage': float(corridor_coverage[top+margin:bottom-margin].max(initial=0)),
                             'seeds': seeds})
        for seed in seeds:
            try:
                pts, proof = trace_boundary(ridge, seed, radius=trace_radius)
                yy = np.rint(pts[:, 1]).astype(int)
                support = ridge[yy, np.arange(len(pts))] >= 3
                contrast = float(np.median(ridge[yy, np.arange(len(pts))]))
                # Internal header separators may be printed much paler than
                # their neighbours. Relative quality here measures continuous
                # supported length; contrast retains an absolute ink floor.
                # Full-column support and every shifted OCR witness remain
                # mandatory before this proposal can replace the mesh.
                if support.mean() < .80*reference_coverage or contrast < 3:
                    raise ValueError('ordinal_separator_below_relative_quality:' + str({
                        'coverage': float(support.mean()), 'reference_coverage': reference_coverage,
                        'contrast': contrast, 'reference_contrast': reference_contrast}))
                per_column = [float(support[a-x0:b-x0].mean()) for a, b in zip(xs[:-1], xs[1:])]
                if min(per_column) < .65:
                    raise ValueError('ordinal_separator_not_supported_in_every_column')
                px = (pts[:, 0]+x0).astype('f')[None]
                py = (pts[:, 1]+ya).astype('f')[None]
                sx = cv2.remap(mapping.map_x, px, py, cv2.INTER_LINEAR)[0]
                sy = cv2.remap(mapping.map_y, px, py, cv2.INTER_LINEAR)[0]
                source = np.column_stack((sx, sy))
                rule = MeasuredPolylineRule(source, image.shape)
                probe = (source[:, 0]-image.shape[1]/2)/image.shape[1]
                if (np.min(rule.eval(probe)-graph['horizontal'][band].eval(probe)) < 6 or
                        np.min(graph['horizontal'][band+1].eval(probe)-rule.eval(probe)) < 6):
                    raise ValueError('ordinal_separator_crosses_existing_rule')
                # A second seed may follow the same physical separator and
                # briefly wander into nearby glyphs. Shared endpoints and a
                # shared majority of its span cannot define a second row.
                if any(same_separator(rule, other, probe) for other in candidates):
                    records.append({'band': band, 'status': 'duplicate', 'seed': seed})
                    continue
                candidates.append(rule)
                records.append({'band': band, 'status': 'candidate', 'reference_coverage': reference_coverage,
                                'reference_contrast': reference_contrast, 'contrast': contrast,
                                'column_coverage': per_column, **proof,
                                'source_points': source[::max(1, len(source)//80)].round(3).tolist()})
            except ValueError as exc:
                records.append({'band': band, 'status': 'rejected', 'reason': str(exc)})
    if len(candidates) != missing:
        raise ValueError('ordinal_recovery_boundary_count:' + str({'expected': missing, 'found': len(candidates),
                                                                 'scans': records, 'bands': band_records}))
    horizontal = sorted(list(graph['horizontal'])+candidates, key=lambda r: r.position)
    return {**graph, 'horizontal': horizontal}, {'added_rows': len(candidates), 'preserved_horizontal': len(graph['horizontal']),
                                                'method': 'printed_ordinal_guided_pixel_separators', 'boundaries': records,
                                                'scanned_bands': band_records}


def save_ordinal_debug(job_dir, report, crops, *, label='initial'):
    directory = job_dir/'problem_grid_numbers'
    directory.mkdir(exist_ok=True)
    (directory/f'{label}.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = []
    for row, result in report['observations'].items():
        name = f'{label}_{row:03d}.png'
        (directory/name).write_bytes(cv2.imencode('.png', crops[row])[1].tobytes())
        rows.append('<tr><td>'+str(row)+'</td><td>'+html.escape(str(result.get('text', '')))+
                    '</td><td>'+html.escape(str(result.get('confidence')))+
                    '</td><td>'+html.escape(str(result.get('model_id')))+
                    '</td><td>'+html.escape(str(result.get('wall_ms')))+
                    '</td><td><img style="max-height:160px" src="'+name+'"></td></tr>')
    (directory/f'{label}.html').write_text('<!doctype html><meta charset="utf-8"><title>Печатные номера строк</title>'
        '<h1>Печатные номера строк: '+label+'</h1><p>Номер сетки сравнивается с реальным OCR, а не с производной нумерацией.</p>'
        '<table border="1"><tr><th>Номер сетки</th><th>OCR</th><th>Уверенность</th><th>Модель</th><th>Время, мс</th><th>Фото</th></tr>'+
        ''.join(rows)+'</table>', encoding='utf-8')
