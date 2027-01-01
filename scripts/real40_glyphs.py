"""Matched Arial samples for glyphs that differ by a small stroke."""
import random

import cv2
import numpy as np
from PIL import Image, ImageDraw

PAIRS = ('6б', '3З', '0О', '8В', '5S', 'Ø0')


def render_pair(font, pair, seed, *, evaluation=False):
    rng = random.Random(seed)
    prefix = rng.choice(('TR-', 'QX ', '№ ', 'XY/')) if evaluation else rng.choice(
        ('АК-', 'Кран ', 'Модель ', 'PPR ', 'AB', 'Код ', 'Тип ', ''))
    suffix = str(rng.randint(10, 99)) + rng.choice(('', ' мм', '-A', '/2'))
    height = rng.choice((13, 17, 21, 26, 33, 37))
    ratio = rng.uniform(.90, 1.10)
    blur = rng.uniform(.22, .65)
    for char in pair:
        text = prefix + char + suffix
        width = round(font.getlength(text)) + 10
        image = Image.new('L', (width, 84), 255)
        ImageDraw.Draw(image).text((5, 61), text, font=font, anchor='ls', fill=0)
        small = cv2.resize(np.asarray(image), (round(width * height * ratio / 84), height),
                           interpolation=cv2.INTER_AREA)
        yield cv2.GaussianBlur(small, (3, 3), blur), text, len(prefix)


def evaluate_pairs(session, chars, count=40):
    """Use different templates and seeds from training. Count both glyphs and whole codes."""
    from PIL import ImageFont
    from rapidfuzz.distance import Levenshtein
    from App.ocr.real40 import fast

    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 64)
    results = {}
    for pair in PAIRS:
        cases = [sample for i in range(count)
                 for sample in render_pair(font, pair, 10000 + i, evaluation=True)]
        images = [cv2.cvtColor(im, cv2.COLOR_GRAY2BGR) for im, _, _ in cases]
        outputs = fast(session, chars, images, list(range(len(images))), context=False)
        glyphs = exact = 0
        for (_, text, index), output in zip(cases, outputs):
            # Ignore the Cyrillic/Latin encoding of visually identical B and O.
            fold = str.maketrans('BO', 'ВО')
            ref = text.translate(fold)
            result = output.translate(fold)
            exact += ref == result
            glyphs += any(op.tag == 'equal' and op.src_start <= index < op.src_end
                          for op in Levenshtein.opcodes(ref, result))
        results[pair] = dict(glyphs=glyphs, exact=exact, total=len(cases))
    return results

def context_groups(samples):
    """Index genuine line crops with both possible directions of each confusion."""
    groups = {c: [] for c in set(''.join(PAIRS))}
    for image, text in samples:
        for i, char in enumerate(text):
            if char not in groups:
                continue
            neighbors = text[max(0, i-1):i] + text[i+1:i+2]
            if char.isdigit():
                valid = any(c.isdigit() for c in neighbors) or text[i+1:i+3] in ('мм', 'см', 'м ')
            elif char == 'Ø':
                valid = text[i+1:i+2].isdigit()
            else:
                valid = any(c.isalpha() for c in neighbors)
            if valid:
                groups[char].append((image, text, i))
    return groups


def context_batch(groups, pair, seed):
    rng = random.Random(seed)
    for char, other in (pair, pair[::-1]):
        image, text, i = rng.choice(groups[char])
        yield image, text, text[:i] + other + text[i+1:]
