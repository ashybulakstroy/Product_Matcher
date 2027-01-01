from unittest.mock import Mock
import numpy as np
import pytest

from App.ocr.experiment_footer import scan_footer
from App.workspace import confirm_compact_name


def test_price_evidence_selects_footer_without_overwriting_cells(monkeypatch):
    from App import pipeline
    monkeypatch.setattr(pipeline,'setting',lambda key,default:default)
    rows = [dict(row_id=1,kind='product',cells=dict(price=dict(text='1ОО'),quantity=dict(text='2'))),
            dict(row_id=2,kind='tax',cells=dict(price=dict(text='1'),quantity=dict(text='32')))]
    footer = dict(total='232',attempts=[dict(total='232',confidence=.91)])
    assert pipeline._prices_support_footer(rows,{1:'100'},footer)
    assert rows[0]['cells']['price']['text']=='1ОО'
    assert not pipeline._prices_support_footer(rows,{1:'110'},footer)
    assert not pipeline._prices_support_footer(rows[:1],{1:'100'},footer)
    footer['attempts'][0]['confidence']=.5
    assert not pipeline._prices_support_footer(rows,{1:'100'},footer)


@pytest.mark.parametrize('verified', [True, False])
def test_duplicate_totals_require_matrix_confirmation(verified):
    detector = Mock(return_value=[])
    line = Mock(return_value={'text':'125744.00','confidence':.96})
    confirm = Mock(return_value=verified)
    scan_footer(np.zeros((300,500,3),np.uint8),100,'25744',89744,
                read_line=line,read_full=detector,confirm_total=confirm,max_probes=5)
    confirm.assert_called_once()
    assert detector.called != verified
    assert line.call_count == (2 if verified else 4)


@pytest.mark.parametrize('diameter', [28,25])
def test_compact_retry_preserves_diameter(monkeypatch,diameter):
    cell = dict(real40_raw='Уеплитоль Ø28',real40_review=True)
    best = dict(name='Утеплитель Ø28',score=89)
    match = dict(status='review',best=best,gap=3)
    matcher = Mock()
    matcher.match.return_value = dict(status='suggested',best=dict(best,score=96),gap=10)
    monkeypatch.setattr('App.ocr.real40.second_view',
                        lambda *_:(f'Утеплитель Ø{diameter}',.95,False))
    confirm_compact_name(cell,match,matcher,object)
    assert cell['real40_review'] == (diameter!=28)
