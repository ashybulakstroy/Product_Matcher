"""Optical proposals for a missing header; OCR confirmation is mandatory."""
from copy import deepcopy
import re

import cv2
import numpy as np


def propose_header(image, scan):
    """Compare a nearby upper rule with existing rules, within 20 percent.

    This only proposes a graph. It never approves a table without header and
    printed ordinal evidence, and does not relax mesh safety or rail support.
    """
    if scan.get('anchor', {}).get('status') != 'unconfirmed':
        raise ValueError('relative_header_requires_unconfirmed_anchor')
    required = ('depth', 'width', 'pitch', 'source_to_patch')
    if scan.get('status') != 'suspect' or any(key not in scan for key in required):
        raise ValueError('relative_header_requires_source_evidence')
    depth, width, pitch = scan['depth'], scan['width'], scan['pitch']
    band = scan['anchor']['candidate_first_product_y'] - depth
    matrix = np.asarray(scan['source_to_patch'], float)
    patch = cv2.warpPerspective(image, matrix, (width + 1, depth + band + 24), borderValue=(255, 255, 255))
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch
    bh = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((9, 1), np.uint8))
    ridge = cv2.morphologyEx(bh, cv2.MORPH_OPEN, np.ones((1, max(15, round(.05 * width))), np.uint8))
    radius = max(5, round(.16 * pitch))

    def quality(y):
        lo, hi = max(0, round(y)-radius), min(len(ridge), round(y)+radius+1)
        response = ridge[lo:hi].max(axis=0).astype(float)
        return {'coverage': float(np.mean(response > 3)),
                'contrast': float(np.median(response))}

    reference_rules = [quality(depth), quality(depth + band)]
    reference = {k: float(np.median([q[k] for q in reference_rules])) for k in ('coverage', 'contrast')}
    if reference['coverage'] < .60 or reference['contrast'] <= 3:
        raise ValueError('relative_header_weak_reference')
    candidates = []
    for edge in scan.get('edges', []):
        y = float(edge['y'])
        if not .40 * pitch <= depth-y <= 1.8 * pitch:
            continue
        q = quality(y)
        ratios = {k: q[k]/reference[k] for k in reference}
        if min(ratios.values()) >= .80 and q['coverage'] >= .60:
            candidates.append((y, edge, q, ratios))
    if len(candidates) != 1:
        raise ValueError('relative_header_not_unique:' + str(len(candidates)))
    y, edge, q, ratios = candidates[0]
    result = deepcopy(scan)
    result['edges'] = [edge]
    result['internal_edges'] = []
    # recover_graph still checks actual continuations of the existing rails,
    # fits the observed boundary and validates every node against the source.
    result['anchor'].update(status='candidate', header_top_patch_y=y,
                            first_product_patch_y=depth)
    result['relative_header'] = {'tolerance': .20, 'reference_rules': reference_rules,
                                 'reference': reference, 'candidate': q, 'ratios': ratios,
                                 'requires_header_and_ordinals': True}
    return result


def confirm_header_ordinals(rect, crop, read_header, read_number):
    """Require ordered semantic roles and actual printed 1,2,(3) cells."""
    if len(rect.xs) != 5 or len(rect.ys) < 4:
        raise ValueError('relative_header_wrong_table_shape')
    texts = []
    for col in range(4):
        cell, offset, _ = crop(rect, 0, col)
        texts.append(str(read_header(cell, offset).get('text', '')))
    clean = [t.casefold().translate(str.maketrans({'ғ': 'г', 'ң': 'н', 'қ': 'к'})) for t in texts]
    patterns = (r'^\s*(?:№|n[º°oоeе]?\.?|#)\s*$', r'тауар|атау|наимен|назван',
                r'саны|кол.?во|колич', r'бага|цена|стоим')
    if not all(re.search(pattern, text) for pattern, text in zip(patterns, clean)):
        raise ValueError('relative_header_roles_not_confirmed:' + repr(texts))
    observations = []
    for row in range(1, min(4, len(rect.ys)-1)):
        cell, _, _ = crop(rect, row, 0)
        result = read_number(cell) or {}
        raw = str(result.get('text', '')).strip()
        confidence = float(result.get('confidence') or 0)
        observations.append({'row': row, 'raw': raw, 'confidence': confidence})
        if not re.fullmatch(str(row) + r'[.)]?', raw) or confidence < .85:
            raise ValueError('relative_header_ordinals_not_confirmed:' + repr(observations))
    return {'header_texts': texts, 'ordinals': observations, 'confirmed': True}
