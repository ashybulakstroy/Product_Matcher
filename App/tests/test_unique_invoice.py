from collections import Counter

import pytest

from App.invoicing import catalog_1c, invoice_generation, invoice_split, name_fallback
from App.invoicing.invoice_identity import product_keys
from App.invoicing.invoice_service import SelectionPayload


def card(key, name):
    return dict(id=key, name=name, stock_quantity="100", unit="шт", score=80,
                match_method="functional_analog", reasons=[])


def test_manual_wins_and_automatic_picks_unique_names(monkeypatch):
    cards = [card("1", "Кран 20"), card("2", " КРАН  20 "), card("3", "Кран 25")]
    lookup = {t["id"]:t for t in cards}
    monkeypatch.setattr(catalog_1c, "catalog", lambda: {"stock_source":"json","items":cards})
    monkeypatch.setattr(invoice_generation, "catalog_item", lookup.get)
    monkeypatch.setattr(invoice_generation, "suggest_catalog", lambda *args, **kw: cards[0])
    monkeypatch.setattr(name_fallback, "suggestions", lambda *args, **kw: cards)
    rows = [dict(row_id=str(i), source_index=i, source_name="Кран", quantity="1",
                 name=None, service=False) for i in range(3)]
    rows[-1].update(name="Кран 20", catalog_id="1", match_status="manual")
    invoice_generation._fill_draft(rows, [{}, {}, {}], {}, [])
    assert [x["name"] for x in rows] == ["Кран 25", None, "Кран 20"]


@pytest.mark.parametrize("other", [
    {"catalog_id":"id1","name":"Другой текст"},
    {"catalog_id":"id2","name":" КРАН   20 "},
    {"catalog_id":"id2","name":"Другой текст","code":"101"},
])
def test_duplicate_manual_selection_rejected(other):
    first = dict(name="Кран 20", catalog_id="id1", code="101", unit="шт", quantity="1")
    with pytest.raises(ValueError, match="уже выбран"):
        SelectionPayload(selections={"1":first, "2":dict(unit="шт",quantity="1",**other)})


def test_split_excludes_occupied_and_repeated_names(monkeypatch):
    options = [card("1","А"),card("2","Б"),card("3","Б"),card("4","В")]
    monkeypatch.setattr(invoice_split, "_options", lambda *args:options)
    monkeypatch.setattr(invoice_split,"catalog_item",{x["id"]:x for x in options}.get)
    plan, _ = invoice_split._plan({"quantity":"150","source_name":"А"},{},Counter(),product_keys(options[0]))
    assert [(x["name"],int(q)) for x,q in plan] == [("Б",100),("В",50)]

