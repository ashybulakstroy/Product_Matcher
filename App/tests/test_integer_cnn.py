from types import SimpleNamespace

import numpy as np
import pytest

from App import pipeline
from App.ocr import thermal_digits


def glyph():
    image = np.full((32, 28, 3), 255, np.uint8)
    image[6:25, 4:10] = 0
    return image


def test_integer_filter_rejects_decimal_touching_digits_and_second_line():
    decimal, joined, multiline = glyph(), glyph(), glyph()
    decimal[23:26, 13:15] = 0
    joined[6:25, 10:24] = 0
    multiline[27:31, 4:10] = 0
    assert thermal_digits.read_integers(dict(enumerate([decimal, joined, multiline]))) == {}


def test_integer_batch_checks_weakest_digit(monkeypatch):
    two = glyph()
    two[6:25, 14:20] = 0
    def predict(patches, weights):
        assert len(patches) == 3
        return np.array([[0, 1], [.2, .8], [0, 1]])
    monkeypatch.setattr(thermal_digits, 'predict', predict)
    assert thermal_digits.read_integers({'two': two, 'one': glyph()}) == {'one': ('1', 1.)}


@pytest.mark.parametrize('footer,accepted', [
    (dict(total='200.00', boxed=True), True),
    (dict(total='201', boxed=True), False),
    (dict(total='200'), False),
    (None, False),
])
def test_recheck_only_cnn_cells(monkeypatch, footer, accepted):
    cells = [SimpleNamespace(row_id=1, column_id=k) for k in ('quantity', 'price')]
    values = {(1, 'quantity'): dict(text='2', model_id='thermal_cnn'),
              (1, 'price'): dict(text='100', model_id='v6_tiny_cyrillic_optional')}
    def read(selected, **kwargs):
        assert selected == cells[:1]
        return {(1, 'quantity'): dict(text='3')}, {}
    monkeypatch.setattr(pipeline, 'read_cells', read)
    stats = {}
    pipeline._verify_integer_reads(cells, values, footer, stats, None)
    assert values[1, 'quantity']['text'] == ('2' if accepted else '3')
    assert stats['cnn_verified' if accepted else 'cnn_rechecked'] == 1
