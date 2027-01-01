from pathlib import Path

import numpy as np
import pytest
from PIL import ImageFont

from scripts.real40_glyphs import PAIRS, render_pair


@pytest.mark.parametrize('pair', PAIRS)
def test_pair_changes_only_target(pair):
    path = Path('C:/Windows/Fonts/arial.ttf')
    if not path.exists():
        pytest.skip('Requires project Arial font')
    font = ImageFont.truetype(str(path), 64)
    (a, left, i), (b, right, j) = render_pair(font, pair, 3)
    assert i == j and left[i] + right[j] == pair
    assert left[:i] == right[:j] and left[i+1:] == right[j+1:]
    assert a.shape[0] == b.shape[0] and not np.array_equal(a, b)
    evaluation = next(render_pair(font, pair, 10003, evaluation=True))
    assert evaluation[1] != left


@pytest.mark.parametrize('pair', PAIRS)
def test_context_distractor(pair):
    from scripts.real40_glyphs import context_groups, context_batch
    samples = [(i, text) for i,text in enumerate(
        ['Обои 16', 'Зонт 13', 'Вилка 18', 'STAYER 15', 'Ø20'])]
    groups = context_groups(samples)
    result = list(context_batch(groups, pair, 42))
    assert len(result) == 2
    for (image, truth, alternative), char in zip(result, pair):
        assert samples[image][1] == truth
        assert len(truth) == len(alternative)
        assert [(x,y) for x,y in zip(truth,alternative) if x != y] == [
            (char, pair.replace(char,''))]
