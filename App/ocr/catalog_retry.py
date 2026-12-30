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


def _fragmented_worse(original, candidate):
    """Reject an alternate reading that only splits words into short tokens."""
    before = normalize_name(original).split()
    after = normalize_name(candidate).split()
    if not after:
        return True
    short = lambda tokens: sum(len(token) <= 2 for token in tokens)
    return (short(after) >= short(before) + 2
            and len(re.findall(r'\d+', candidate)) <= len(re.findall(r'\d+', original)))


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


def _resolved_thread(original, text, match, candidate):
    """Only resolve an OCR tie when another reading explicitly states the thread."""
    if match.get('gap') != 0 or not re.search(r'\bnana\b', original, re.I):
        return False
    best = candidate.get('best') or {}
    if best.get('score', 0) < 92 or not re.search(r'\bпапа\b', text, re.I):
        return False
    def size(value):
        return re.findall(r'(?<!\d)0?([1-9]\d?/\d{2})(?!\d)', value)
    return (bool(size(original)) and size(original) == size(text) == size(best['name'])
            and re.search(r'\bпапа\b', best['name'], re.I)
            and any(t['name'] == best['name'] for t in match.get('top_matches', [])[:2]))


def _diameter_retry(cell, match, image):
    """Verify a possible slashed zero with a second reading at a larger scale."""
    import cv2
    from . import engine
    best = (match.get('best') or {}).get('name', '')
    suffix = re.search(r'Ø(\d{2,3})$', best)
    if not suffix or len(cell.get('blocks', [])) != 1:
        return
    digits = suffix[1]
    if normalize_name(cell['text']) != normalize_name(best.replace('Ø', '2')):
        return
    out = engine._text_selective_v5(cv2.resize(image, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC))
    if not out.txts:
        return
    raw = str(out.txts[0]).strip()
    corrected = re.sub(r'(?<!\w)[0ОO](?=' + digits + r'$)', 'Ø', raw)
    if normalize_name(corrected) == normalize_name(best):
        return dict(cell['blocks'][0], text=raw, confidence=float(out.scores[0]),
                    model_id='v5_cyrillic_mobile'), corrected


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
            if not indices and len(cell.get('blocks', [])) == 1 and (match.get('best') or {}).get('missing_query_numbers'):
                indices = [0]
                trace['target_lines'] = [1]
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
            verified = _diameter_retry(cell, match, image)
            if verified:
                block, corrected = verified
                yield 'diameter_retry', [dict(block, diameter_text=corrected)]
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
            if route == 'diameter_retry':
                text = blocks[0]['diameter_text']
            if (route == 'local' and re.search(r'\bPPR\b', normalize_name(text), re.I)
                    and re.search(r'\d{2}/\d{2}\s+nana\d/\d', text, re.I)):
                # English OCR joins the Cyrillic thread label to the fraction and brand.
                fixed = re.sub(r'\bnana(\d/\d)(?=[a-z])', r'папа \1 ', text, flags=re.I)
                if fixed != text:
                    verified = matcher.match(fixed)
                    target = verified.get('best') or {}
                    if (confident(verified, threshold) and target.get('score', 0) >= 95
                            and 'папа' in target['name'].lower()):
                        text, route = fixed, 'fitting_retry'
            # Reuse the image-confirmed diameter only for the identical numeric suffix.
            if cell.get('before_diameter') and 'Ø' in cell['text']:
                suffix = cell['text'].rsplit('Ø', 1)[1]
                if re.match(r'\d', suffix):
                    text = re.sub(r'(?<!\w)[0OОоo]' + re.escape(suffix) + r'$', lambda _: 'Ø'+suffix, text)
            models = list(dict.fromkeys(b['model_id'] for b in blocks))
            if route == 'local':
                query = normalize_name(text)
                if query in seen:
                    continue
                seen.add(query)
                candidate = matcher.match_saved(query, pool)
                if _resolved_thread(cell['text'], text, match, candidate):
                    candidate = matcher.match(text)
                    if not _resolved_thread(cell['text'], text, match, candidate):
                        continue
                    route = 'thread_retry'
                local_ms += (time.perf_counter()-started)*1000
                trace['local_ms'] = round(local_ms, 3)
            else:
                if route == 'retry' and _fragmented_worse(cell['text'], text):
                    trace['attempts'].append(dict(route=route, text=text, models=models,
                                                  score=0, skipped='fragmented'))
                    continue
                candidate = verified if route == 'fitting_retry' else matcher.match(text)
            score = (candidate.get('best') or {}).get('score', 0)
            trace['attempts'].append(dict(route=route, text=text, models=models, score=score))
            if route == 'local':
                best = candidate.get('best') or {}
                attrs = _attributes(text)
                if attrs != _attributes(cell['text']) or attrs != _attributes(best['name']):
                    continue
                if candidate['status'] != 'exact_name' and (
                        score < 95 or best.get('normalized') != (match.get('best') or {}).get('normalized')):
                    continue
            if route == 'thread_retry':
                # A runner-up missing a required dimension cannot settle a thread tie.
                other = [t for t in candidate['top_matches'][1:] if not t.get('missing_query_numbers')]
                if not other or score - other[0]['score'] < 5 or candidate['best'].get('missing_query_numbers'):
                    continue
            elif not confident(candidate, threshold):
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
            cell['before_thread_retry' if route == 'fitting_retry' else 'before_diameter'] = raw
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
