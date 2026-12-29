from decimal import Decimal

import pytest

from App.pipeline import _confirmed_v5


@pytest.mark.parametrize('reading,confidence,confirmed', [
    ('80', .95, True),
    ('8о', .95, False),
    ('81', .95, False),
    ('80', .60, False),
])
def test_v5_requires_observed_digits_and_trusted_total(reading, confidence, confirmed):
    rows = [dict(row_id=1, kind='product',
                 cells=dict(quantity=dict(text='8о'), price=dict(text='1230')))]
    key = (1, 'quantity')
    collected = dict(observations=[dict(row_id=1, field='quantity', text=reading)])
    footer = [dict(total='98400', confidence=confidence)]
    assert _confirmed_v5(rows, collected, [key], '98400', footer, Decimal(16)) == (
        {key} if confirmed else set())
    assert rows[0]['cells']['quantity']['text'] == '8о'
