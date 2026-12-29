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


def test_retry_only_uncertain_band(monkeypatch):
    cell = sample()
    cell['blocks'] = [
        dict(text='Кабель', confidence=.98, model_id='v6_tiny_cyrillic_optional'),
        dict(text='rocT', confidence=.81, model_id='v5_english_mobile')]
    cell['text_selective']['lines'] = [dict(band=[0, 25], candidates=[]),
                                       dict(band=[25, 40], candidates=[])]
    read = Mock(return_value=SimpleNamespace(txts=['ГОСТ'], scores=[.96]))
    monkeypatch.setattr(engine, '_text_selective_v5', read)
    blocks = list(catalog_retry.alternate_lines(cell, IMAGE, catalog_retry._uncertain_lines(cell)))
    assert [b['text'] for b in blocks] == ['Кабель', 'ГОСТ']
    assert read.call_count == 1 and read.call_args.args[0].shape[0] == 15


def test_missing_number_warrants_retry_even_at_high_confidence():
    cell = sample()
    cell['blocks'][0].update(text='32 Jakko', confidence=.96)
    cell['text_selective']['lines'][0]['candidates'] = [dict(text='20) 32 Jakko')]
    assert catalog_retry._uncertain_lines(cell) == [0]


def test_reliable_lines_skip_crop():
    cell = sample()
    cell['blocks'][0].update(text='Кабель', confidence=.98)
    crop = Mock()
    assert catalog_retry.retry_name(cell, WEAK, Mock(), 87, crop) == WEAK
    crop.assert_not_called()


def local_case(names, readings):
    entries = [dict(name=name, normalized=catalog_retry.normalize_name(name), sources=[])
               for name in names + [f'Позиция {i}' for i in range(20)]]
    matcher = catalog_retry.CatalogMatcher(entries, knowledge=False)
    lines, blocks = [], []
    for i, variants in enumerate(readings):
        candidates = [dict(text=text, model_id=f'm{j}', confidence=.81)
                      for j, text in enumerate(variants)]
        lines.append(dict(band=[i*20, i*20+20], candidates=candidates))
        blocks.append(candidates[0].copy())
    text = ' '.join(b['text'] for b in blocks)
    cell = dict(text=text, bbox=[0, 0, 240, 40], blocks=blocks, text_selective=dict(lines=lines))
    initial = matcher.match(text)
    assert '_pool' not in initial
    assert len(matcher.retry_choices(text)) == 15
    return matcher, cell


def test_local_combination_no_ocr_or_global_search(monkeypatch):
    matcher, cell = local_case(['Кабель 4x4 ГОСТ'], [['Кабел', 'Кабель'], ['4x4 rocT', '4x4 ГОСТ']])
    fallback = Mock(return_value=[])
    monkeypatch.setattr(catalog_retry, 'alternate_lines', fallback)
    monkeypatch.setattr(matcher, 'match', Mock(side_effect=AssertionError))
    result = catalog_retry.retry_name(cell, WEAK, matcher, 87, lambda: IMAGE)
    assert result['status'] == 'exact_name'
    assert cell['text'] == 'Кабель 4x4 ГОСТ'
    assert len(cell['catalog_retry']['attempts']) == 3
    assert len(matcher.cache) == 1
    fallback.assert_not_called()
    matcher.match.assert_not_called()


def test_local_rejects_changed_size_and_article(monkeypatch):
    for original, changed in [('Кабель 4x4', 'Кабель 4x6'), ('Болт AB-12', 'Болт CD-12')]:
        matcher, cell = local_case([changed], [[original, changed]])
        fallback = Mock(return_value=[])
        monkeypatch.setattr(catalog_retry, 'alternate_lines', fallback)
        assert catalog_retry.retry_name(cell, WEAK, matcher, 87, lambda: IMAGE) == WEAK
        assert cell['text'] == original
        assert not cell['catalog_retry'].get('error')
        fallback.assert_called_once()


def test_local_limit_and_deduplication(monkeypatch):
    matcher, cell = local_case(['Кабель'], [['АБВ', 'АБВ', 'Б', 'б', 'В', 'Г', 'Д', 'Е', 'Ж']])
    monkeypatch.setattr(catalog_retry, 'alternate_lines', Mock(return_value=[]))
    catalog_retry.retry_name(cell, WEAK, matcher, 87, lambda: IMAGE)
    assert [x['text'] for x in cell['catalog_retry']['attempts']] == ['Б','В','Г','Д','Е']
