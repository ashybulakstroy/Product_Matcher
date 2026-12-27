from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from App.ocr import catalog_retry, engine

WEAK = dict(status='review', best=dict(score=81), gap=2)
EXACT = dict(status='exact_name', best=dict(score=100))
IMAGE = np.full((40, 240, 3), 255, dtype=np.uint8)


def sample():
    return dict(text='Ko0 LTM Ø25/15', before_diameter='Ko0 LTM 025/15',
                bbox=[0, 0, 240, 40], blocks=[dict(model_id='v5_english_mobile', bbox=[0, 0, 240, 40])],
                text_selective=dict(lines=[dict(band=[0, 40], candidates=[])]))


def test_saved_cyrillic_candidate():
    cell = sample()
    cell['text_selective']['lines'][0]['candidates'].append(
        dict(text='Кольцо LТМ 025/15', model_id='v6_tiny_cyrillic_optional', confidence=.98))
    matcher = Mock()
    matcher.match.return_value = EXACT
    assert catalog_retry.retry_name(cell, WEAK, matcher, 87, lambda: IMAGE) == EXACT
    matcher.match.assert_called_once_with('Кольцо LТМ Ø25/15')
    assert cell['catalog_retry']['accepted']


def test_second_model_and_weak_result(monkeypatch):
    cell = sample()
    run = Mock(return_value=SimpleNamespace(txts=['Другой'], scores=[.99]))
    monkeypatch.setattr(engine, '_text_selective_v5', run)
    matcher = Mock()
    matcher.match.return_value = WEAK
    assert catalog_retry.retry_name(cell, WEAK, matcher, 87, lambda: IMAGE) == WEAK
    assert cell['text'] == 'Ko0 LTM Ø25/15'
    assert run.call_count == 1


def test_no_retry_for_confirmed_names():
    crop = Mock()
    for match in (EXACT, dict(source='manual_mapping')):
        assert catalog_retry.retry_name(sample(), match, Mock(), 87, crop) == match
    crop.assert_not_called()
