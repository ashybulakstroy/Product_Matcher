from types import SimpleNamespace

import numpy as np
import pytest

from App import pipeline
from App.ocr import thermal_digits


def glyph():
    image = np.full((32, 28, 3), 255, np.uint8)
    image[6:25, 4:10] = 0
    return image


def test_strict_digits_ignore_only_distant_boundary_specks():
    image = glyph()
    image[7:9,-1] = 0
    assert len(list(thermal_digits.plain_digits(image,strict=True)))==1
    for y,x in [(24,13),(7,0),(7,25)]:
        marked = image.copy()
        marked[y,x] = 0
        assert not list(thermal_digits.plain_digits(marked,strict=True))


def test_short_box_requires_complete_arithmetic():
    cells = {(1,'quantity'):dict(text='2'),(1,'price'):dict(text='26000'),
             (2,'quantity'):dict(text='8320'),(2,'price'):dict(text='1')}
    assert pipeline._box_matches_cells(cells,2,'60320.00')
    assert not pipeline._box_matches_cells(cells,2,'6032.00')
    cells[2,'price']['text']=''
    assert not pipeline._box_matches_cells(cells,2,'60320.00')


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


@pytest.mark.parametrize('total,accepted', [('600',True),('601',False)])
def test_partial_check_requires_exact_total(monkeypatch,total,accepted):
    cells = [SimpleNamespace(row_id=i,column_id=f) for i in range(1,4)
             for f in ('quantity','price')]
    values = {(c.row_id,c.column_id):dict(model_id='thermal_cnn',
              text='2' if c.column_id=='quantity' else '100') for c in cells}
    values[2,'quantity'] = dict(model_id='tiny',text='00')
    def collect(crops):
        assert set(crops)=={(2,'quantity')}
        return dict(attempted=set(crops),errors=[],observations=[
            dict(row_id=2,field='quantity',text='2',confidence=.99)])
    monkeypatch.setattr(pipeline,'collect_v5_candidates',collect)
    monkeypatch.setattr(pipeline,'read_cells',lambda *args,**kw:({},{}))
    stats = {}
    evidence = pipeline._verify_integer_reads(cells,values,
        dict(total=total,boxed=True,lines=[dict(confidence=.95)]),
        stats,None,dict.fromkeys(values,object()))
    assert bool(evidence)==accepted
    assert stats['cnn_verified' if accepted else 'cnn_rechecked']==5
    assert values[2,'quantity']['text']=='00'
