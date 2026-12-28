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


def test_disc_alternative_requires_stock_and_enabled_analogs(monkeypatch):
    from App.invoicing import automatic_identity, product_knowledge
    source = "Диск отрезной по металлу 180х1,8"
    old = dict(id="a", name="Отрезной диск по металлу 125х1,6", stock_quantity="5", score=88)
    better = dict(id="b", name="Отрезной диск по металлу 180х1,6", stock_quantity="2",
                  score=80, semantic_type_id="disc")
    monkeypatch.setattr(catalog, "catalog", lambda: {"items": [old, better]})
    monkeypatch.setattr(catalog, "catalog_item", lambda key: old if key == "a" else better)
    monkeypatch.setattr(catalog, "invoice_catalog", lambda: [])
    monkeypatch.setattr(catalog, "search_catalog", lambda *a, **kw: {"items": [old]})
    monkeypatch.setattr(catalog, "automatic_candidates", lambda q, items: items)
    monkeypatch.setattr(automatic_identity, "compatible", lambda *args: True)
    monkeypatch.setattr(product_knowledge, "_describe", lambda *args: ("disc", "", {}))
    monkeypatch.setattr(product_knowledge, "analogs", lambda *args: [better])

    def pick(q):
        return catalog._suggest.__wrapped__(source, (), (), (), knowledge_version=1, required_quantity=q)

    monkeypatch.setenv("INVOICE_FUNCTIONAL_ANALOGS", "1")
    assert pick(2) == better
    assert pick(3) == old
    assert pick(6) is None
    monkeypatch.setenv("INVOICE_FUNCTIONAL_ANALOGS", "0")
    assert pick(2) == old


def test_documentary_draft_reserves_later_choices_and_normal_matches(monkeypatch):
    from App.invoicing import invoice_generation as gen, name_fallback
    cards = {k: dict(id=k, name=k, unit="шт", stock_quantity="3", score=35,
                     match_method="category_analog") for k in ("a", "b", "c")}
    monkeypatch.setattr(catalog, "catalog", lambda: dict(stock_source="json"))
    monkeypatch.setattr(gen, "catalog_item", cards.get)
    monkeypatch.setattr(gen, "suggest_catalog", lambda name, *a, **kw: cards.get(name))
    monkeypatch.setattr(name_fallback, "suggestions", lambda *a, eligible, **kw:
                        [x for x in cards.values() if eligible(x)])
    items = [dict(row_id=str(i), source_index=i, source_name=n, name=None, quantity="2",
                  service=False) for i, n in enumerate(("x", "y", "a", "b"))]
    items[-1].update(name="b", catalog_id="b", match_status="manual")
    gen._fill_draft(items, [{} for _ in items], {}, [])
    assert [r["name"] for r in items] == ["c", None, "a", "b"]
    assert items[0]["documentary_analog"] and items[0]["match_status"] == "suggested"
    assert items[-1]["match_status"] == "manual"
