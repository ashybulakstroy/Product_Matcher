"""Retry uncertain Torgsoft names against the same catalogue, before invoicing."""
import logging
from itertools import combinations, islice, product
import re
import time

from .diameter import diameter
from .ocr_catalog_eval import CatalogMatcher, normalize_name
from .text_selective import fragment_key, join, segments, suspect


def confident(match, threshold):
    best = match.get('best') or {}
    return match.get('source') == 'manual_mapping' or (
        best.get('score', 0) >= threshold and not best.get('missing_query_numbers')
        and (match.get('status') == 'exact_name' or match.get('gap', 0) >= 5))


def _uncertain_lines(cell):
    lines = cell.get('text_selective', {}).get('lines', [])
    blocks = cell.get('blocks', [])
    if not lines or len(lines) != len(blocks):
        return None  # No reliable mapping from text to image bands.
    indices = []
    for i, (line, block) in enumerate(zip(lines, blocks)):
        text = block.get('text', '').strip()
        if line.get('word_wrap'):
            text = text.removesuffix('-')
        score = block.get('confidence') or 0
        # A high-confidence alternative can still drop a size or article number.
        digits = re.findall(r'\d+', text)
        conflict = any(re.findall(r'\d+', c['text']) != digits
                       for c in line.get('candidates', []) if c.get('text'))
        if conflict or score < .90 or suspect(text, score):
            indices.append(i)
    return indices


def _saved_variants(lines, original, indices):
    options = {}
    for i in indices:
        seen = {normalize_name(original[i]['text'])}
        for item in lines[i].get('candidates', []):
            key = normalize_name(item.get('text') or '')
            if key and key not in seen:
                seen.add(key)
                options.setdefault(i, []).append(dict(original[i], **item))
    # Try individual replacements before changing several lines together.
    for size in range(1, len(options)+1):
        for changed in combinations(options, size):
            for replacements in product(*(options[i] for i in changed)):
                blocks = list(original)
                for i, replacement in zip(changed, replacements):
                    blocks[i] = replacement
                yield blocks


def _attributes(text):
    # Keep slash sizes and hyphenated model codes that normalization splits.
    normalized = normalize_name(text)
    tokens = re.findall(r'\b\w*\d[\w.]*|[ø⌀]|\b(?:мм|см|кг|мл|mm|cm|kg|ml)\b', normalized)
    codes = re.findall(r'\b\w+[-/](?=\w*\d)\w+', text)
    return tokens, [normalize_name(code) for code in codes]


def alternate_lines(cell, image, indices=None):
    from . import engine
    lines = cell.get('text_selective', {}).get('lines', [])
    bands = [line['band'] for line in lines] or segments(image)[0] or [(0, image.shape[0])]
    left, top = cell['bbox'][:2]
    for i, (a, b) in enumerate(bands):
        block = next(iter(cell.get('blocks', [])[i:i+1]), {})
        if indices is not None and i not in indices:
            yield dict(block)
            continue
        previous = block.get('model_id') or cell.get('model_id') or ''
        english = previous == 'v5_cyrillic_mobile'
        model = 'v5_english_mobile' if english else 'v5_cyrillic_mobile'
        read = engine._run_english_rec if english else engine._text_selective_v5
        crop = image[a:b]
        prior = [c for c in lines[i]['candidates']
                 if c.get('model_id') == model and c.get('fragment_key')] if lines else []
        cached = None
        if prior:
            key = fragment_key(crop)
            cached = next((c for c in prior if c['fragment_key'] == key), None)
        if cached is not None:
            text, score = cached['text'], cached['confidence']
        else:
            with engine._lock:
                output = read(crop)
            if not output.txts:
                return
            text, score = str(output.txts[0]), float(output.scores[0])
        if not text.strip():
            return
        yield dict(text=text, confidence=score, model_id=model,
                   bbox=[left, top+a, left+image.shape[1], top+b], cell_id=cell.get('cell_id'),
                   row_id=cell.get('row_id'), column_id='name')


def retry_name(cell, match, matcher, threshold, crop):
    if confident(match, threshold) or cell.get('catalog_retry'):
        return match
    start = time.perf_counter()
    trace = dict(original=cell['text'], model=cell.get('model_id'), attempts=[], accepted=False)
    cell['catalog_retry'] = trace
    try:
        indices = _uncertain_lines(cell)
        if indices is not None:
            trace['target_lines'] = [i+1 for i in indices]
            if not indices:
                return match
        image = crop()
        if image is None or not image.size:
            trace['error'] = 'missing_crop'
            return match
        lines = cell.get('text_selective', {}).get('lines', [])
        original = cell.get('blocks', [])
        pool = matcher.retry_choices(cell['text']) if indices and isinstance(matcher, CatalogMatcher) else {}
        winner = None
        def candidates():
            if pool and indices:
                trace['pool_size'] = len(pool)
                for blocks in islice(_saved_variants(lines, original, indices), 5):
                    yield 'local', blocks
                if winner is not None:
                    return
            elif len(lines) == len(original) == 1:
                for item in lines[0]['candidates']:
                    if item['model_id'] != original[0].get('model_id') and item['text'].strip():
                        yield 'existing', [dict(original[0], **item)]
            blocks = list(alternate_lines(cell, image, indices))
            if blocks and len(blocks) == (len(lines) or len(segments(image)[0]) or 1):
                yield 'retry', blocks
        seen = {normalize_name(cell['text'])}
        local_ms = 0.
        for route, blocks in candidates():
            started = time.perf_counter()
            raw = join([b['text'] for b in blocks])
            text = diameter(dict(cell, text=raw, blocks=blocks), image)
            # Reuse the image-confirmed diameter only for the identical numeric suffix.
            if cell.get('before_diameter') and 'Ø' in cell['text']:
                suffix = cell['text'].rsplit('Ø', 1)[1]
                if re.match(r'\d', suffix):
                    text = re.sub(r'(?<!\w)[0OОоo]' + re.escape(suffix) + r'$', lambda _: 'Ø'+suffix, text)
            if route == 'local':
                query = normalize_name(text)
                if query in seen:
                    continue
                seen.add(query)
                candidate = matcher.match_saved(query, pool)
                local_ms += (time.perf_counter()-started)*1000
                trace['local_ms'] = round(local_ms, 3)
            else:
                candidate = matcher.match(text)
            score = (candidate.get('best') or {}).get('score', 0)
            models = list(dict.fromkeys(b['model_id'] for b in blocks))
            trace['attempts'].append(dict(route=route, text=text, models=models, score=score))
            if route == 'local':
                best = candidate.get('best') or {}
                attrs = _attributes(text)
                if attrs != _attributes(cell['text']) or attrs != _attributes(best['name']):
                    continue
                if candidate['status'] != 'exact_name' and (
                        score < 95 or best.get('normalized') != (match.get('best') or {}).get('normalized')):
                    continue
            if not confident(candidate, threshold):
                continue
            if score < ((match.get('best') or {}).get('score') or 0):
                continue
            if winner is None or score > winner[0]:
                winner = score, candidate, text, raw, blocks, models, route
            if route != 'local' or candidate['status']=='exact_name':
                break
        if winner is None:
            return match
        _, candidate, text, raw, blocks, models, route = winner
        trace.update(accepted=True, accepted_route=route)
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
