"""Retry uncertain Torgsoft names against the same catalogue, before invoicing."""
import logging
import re
import time

from .diameter import diameter
from .text_selective import join, segments


def confident(match, threshold):
    best = match.get('best') or {}
    return match.get('source') == 'manual_mapping' or (
        best.get('score', 0) >= threshold and not best.get('missing_query_numbers')
        and (match.get('status') == 'exact_name' or match.get('gap', 0) >= 5))


def alternate_lines(cell, image):
    from . import engine
    lines = cell.get('text_selective', {}).get('lines', [])
    bands = [line['band'] for line in lines] or segments(image)[0] or [(0, image.shape[0])]
    left, top = cell['bbox'][:2]
    for i, (a, b) in enumerate(bands):
        block = next(iter(cell.get('blocks', [])[i:i+1]), {})
        previous = block.get('model_id') or cell.get('model_id') or ''
        english = previous == 'v5_cyrillic_mobile'
        model = 'v5_english_mobile' if english else 'v5_cyrillic_mobile'
        read = engine._run_english_rec if english else engine._text_selective_v5
        with engine._lock:
            output = read(image[a:b])
        if not output.txts or not str(output.txts[0]).strip():
            return
        yield dict(text=str(output.txts[0]), confidence=float(output.scores[0]), model_id=model,
                   bbox=[left, top+a, left+image.shape[1], top+b], cell_id=cell.get('cell_id'),
                   row_id=cell.get('row_id'), column_id='name')


def retry_name(cell, match, matcher, threshold, crop):
    if confident(match, threshold) or cell.get('catalog_retry'):
        return match
    start = time.perf_counter()
    trace = dict(original=cell['text'], model=cell.get('model_id'), attempts=[], accepted=False)
    cell['catalog_retry'] = trace
    try:
        image = crop()
        if image is None or not image.size:
            trace['error'] = 'missing_crop'
            return match
        lines = cell.get('text_selective', {}).get('lines', [])
        original = cell.get('blocks', [])
        def candidates():
            if len(lines) == len(original) == 1:
                for item in lines[0]['candidates']:
                    if item['model_id'] != original[0].get('model_id') and item['text'].strip():
                        yield 'existing', [dict(original[0], **item)]
            blocks = list(alternate_lines(cell, image))
            if blocks and len(blocks) == (len(lines) or len(segments(image)[0]) or 1):
                yield 'retry', blocks
        for route, blocks in candidates():
            raw = join([b['text'] for b in blocks])
            text = diameter(dict(cell, text=raw, blocks=blocks), image)
            # Reuse the image-confirmed diameter only for the identical numeric suffix.
            if cell.get('before_diameter') and 'Ø' in cell['text']:
                suffix = cell['text'].rsplit('Ø', 1)[1]
                if re.match(r'\d', suffix):
                    text = re.sub(r'(?<!\w)[0OОоo]' + re.escape(suffix) + r'$', lambda _: 'Ø'+suffix, text)
            candidate = matcher.match(text)
            score = (candidate.get('best') or {}).get('score', 0)
            models = list(dict.fromkeys(b['model_id'] for b in blocks))
            trace['attempts'].append(dict(route=route, text=text, models=models, score=score))
            if not confident(candidate, threshold):
                continue
            if score < ((match.get('best') or {}).get('score') or 0):
                continue
            trace['accepted'] = True
            cell.pop('before_diameter', None)
            if text != raw:
                cell['before_diameter'] = raw
            cell.update(text=text, blocks=blocks, model_ids=models,
                        model_id=models[0] if len(models)==1 else 'mixed',
                        confidence=min(b['confidence'] for b in blocks))
            return candidate
    except Exception as exc:
        trace['error'] = type(exc).__name__
        logging.exception('Alternate OCR failed for %s', cell.get('cell_id'))
    finally:
        trace['wall_ms'] = round((time.perf_counter()-start)*1000, 2)
    return match
