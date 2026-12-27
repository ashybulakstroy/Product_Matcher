import pytest
from App.invoicing import catalog_1c as catalog
from App.invoicing.automatic_identity import conflicting_use


def test_quantity_part_of_auto_cache_and_current_snapshot(monkeypatch):
    rows = [dict(id=str(i), name='Муфта', unit='шт', stock_quantity=q, score=100,
                 match_method='catalog_identity') for i,q in enumerate([None, '1.99', '2', '5'])]
    monkeypatch.setattr(catalog, 'catalog', lambda: {'items':rows})
    monkeypatch.setattr(catalog, 'catalog_item', lambda key: rows[int(key)])
    monkeypatch.setattr(catalog, 'invoice_catalog', lambda: [])
    monkeypatch.setattr(catalog, 'search_catalog', lambda *a, **kw: {
        'items':[dict(r, stock_quantity='999') for r in rows]})
    def pick(q):
        return catalog._suggest('Муфта', 'test-stock', (), (), required_quantity=q)
    catalog._suggest.cache_clear()
    try:
        assert pick('1,99')['id'] == '1'
        assert pick('2')['id'] == '2'
        assert pick('3')['id'] == '3'
        assert pick('6') is None
        assert pick('0') is None
        assert pick(None) is None
        assert pick('2')['id'] == '2'
    finally:
        catalog._suggest.cache_clear()


@pytest.mark.parametrize('source,target', [
    ('Пистолет для монтажной пены','Пистолет поливочный'),
    ('Костюм зимний','Костюм летний'),
    ('Хомут металлический','Хомут нейлоновый'),
    ('Лопата снеговая','Штыковая лопата'),
])
def test_stock_does_not_override_purpose(source,target):
    assert conflicting_use(source,target)
    assert not conflicting_use(source,source)
