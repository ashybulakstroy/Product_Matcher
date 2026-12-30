import pytest

from App.invoicing import name_fallback as fallback, hybrid_search as stock


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(fallback.knowledge, "FILE", tmp_path / "Product_Knowledge.json")
    monkeypatch.setattr(stock, "_semantic", lambda *args: {})
    monkeypatch.setattr(stock, "_neighbors", ())
    for key in ("INVOICE_FUNCTIONAL_ANALOGS", "INVOICE_NAME_FALLBACK", "INVOICE_V5_FALLBACK"):
        monkeypatch.setenv(key, "1")


def card(i, name, qty=5, **kwargs):
    return dict(id=i, name=name, stock_quantity=qty, unit="шт", **kwargs)


def find(query, cards, **kwargs):
    return fallback.suggestions(query, dict(items=cards, stock_source="json"),
                                analog_only=True, **kwargs)


def test_rechecks_live_eligibility_and_never_autoconfirms():
    name = "Угловая шлифовальная машина"
    cards = [card(0, name), card(1, name, None), card(2, name, service=True),
             card(3, name), card(4, name, 0), card(5, "Шланг для полива Волга")]
    def run():
        return find("болгарка", cards, required_quantity=2, eligible=lambda c: c["id"] != 3)
    selected, = run()
    assert selected["id"] == 0 and selected["requires_review"]
    assert selected["match_method"] == "functional_analog"
    cards[0]["stock_quantity"] = 1
    assert run() == []


def test_no_forced_match_for_missing_product():
    assert not find("Плинтус напольный белый 70мм",
                    [card(1, "Кабель-канал напольный 70х16"), card(2, "Вентилятор напольный")])


def test_pipe_tools_exclude_welding_inverters():
    options = find("Утюг для пайки пластиковых труб 1800W", [
        card(1, "Сварочный аппарат инверторный"),
        card(2, "Аппарат для сварки пластиковых труб АСПТ-600")])
    assert [c["id"] for c in options] == [2]


def test_switch_back_when_file_returns(monkeypatch):
    from App.invoicing import document_categories
    monkeypatch.setattr(fallback, "_base_suggestions", lambda *args, **kwargs: [])
    monkeypatch.setattr(document_categories, "tool_options", lambda *args: [])
    cards = [card(1, "Муфта ППР 20 мм")]
    assert find("Муфта ППР 20 мм", cards)
    fallback.knowledge.FILE.touch()
    assert not find("Муфта ППР 20 мм", cards)
    fallback.knowledge.FILE.unlink()
    monkeypatch.setenv("INVOICE_FUNCTIONAL_ANALOGS", "0")
    assert not find("Муфта ППР 20 мм", cards)
