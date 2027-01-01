from unittest.mock import Mock

import pytest

from App.invoicing import phonetic_fallback as fallback


def card(name, code="one", **values):
    return {"id":code,"name":name,"stock_quantity":2,"unit":"шт",
            "accounting_price":2500,**values}


@pytest.fixture
def stock(tmp_path,monkeypatch):
    monkeypatch.setattr(fallback,"CACHE",tmp_path)
    return dict(database_id="shop",snapshot_id="first",
                items=[card("TMPCN5468R ТОТАL Обжимник коннекторов"),
                       card("TOTAL Краскопульт","two")]+
                      [card("Труба",str(i)) for i in range(20)])


def test_stock_index_survives_restart_and_refreshes_once(stock,monkeypatch):
    build = Mock(wraps=fallback._build)
    monkeypatch.setattr(fallback,"_build",build)
    fallback.attach(stock)
    first = stock.pop("stock_terms")
    fallback.attach(stock)
    assert stock["stock_terms"]==first
    assert build.call_count==1
    stock.update(snapshot_id="second",items=[card("Рулетка")])
    fallback.attach(stock)
    fallback.attach(stock)
    assert build.call_count==2
    assert set(stock["stock_terms"]["postings"])=={"рулетка"}


@pytest.mark.parametrize("name",["Обжимник","Абжимник","Обжымник"])
def test_last_resort(stock,name):
    fallback.attach(stock)
    source = dict(name="THCT070 TOTAL Гидравлический "+name,price=25100)
    def search():
        return fallback.search(source,stock,1,lambda c: True)
    if name=="Абжимник":
        assert not search()  # Initial consonant/vowel remains significant.
        return
    result = search()
    assert [x["id"] for x in result]==["one"]
    assert result[0]["requires_review"]
    assert any("отклонение цены" in s for s in result[0]["reasons"])
    assert not fallback.search(source,stock,1,lambda c: False)
    source["unit"]="м"
    assert not search()
    source.pop("unit")
    stock["items"][0]["stock_quantity"]=0
    assert not search()


@pytest.mark.parametrize("query,target",[
    ("Ремкомплект для радиатора","Крышка радиатора"),
    ("Фумлента для использования газа","Сварочная проволока без газа"),
    ("Радиатор","Ремкомплект для радиатора"),
])
def test_purpose_is_not_a_product(stock,query,target):
    stock["items"][0] = card(target)
    fallback.attach(stock)
    assert not fallback.search(dict(name=query),stock,1,lambda c:True)


def test_price_breaks_only_relevance_ties(stock):
    from App.invoicing.invoice_assignment import maximum_assignment
    stock["items"].extend(card("Труба",str(i)) for i in range(20,50))
    stock["items"][:2] = [
        card("TOTAL Обжимник A","a",accounting_price=1200),
        card("TOTAL Обжимник B","b",accounting_price=850),
        card("TOTAL Обжимник C","c",accounting_price=None),
        card("Обжимник D","d",accounting_price=1000),
    ]
    fallback.attach(stock)
    items = fallback.search(dict(name="TOTAL Обжимник",price=1000),stock,1,lambda c:True)
    assert [item["id"] for item in items]==["b","a","c","d"]
    assert maximum_assignment([items[::-1]])[0]["id"]=="b"


def test_use_precedes_price(stock):
    stock["items"][:2] = [
        card("Обжимник для кабеля","a",accounting_price=200),
        card("Обжимник","b",accounting_price=1000),
    ]
    fallback.attach(stock)
    items = fallback.search(dict(name="Обжимник для кабеля",price=1000),stock,1,lambda c:True)
    assert items[0]["id"]=="a"


@pytest.mark.parametrize("word",["Обжимники","Обжминик","Утиплитиль"])
def test_lexical_and_phonetic_variants(stock,word):
    stock["items"][1] = card("Утеплитель","two")
    fallback.attach(stock)
    result = fallback.search(dict(name=word),stock,1,lambda c:True)
    assert [x["id"] for x in result]==(["two"] if word.startswith("У") else ["one"])


def test_parenthetical_feature_cannot_select_roller(stock):
    stock["items"][0] = card("Валик в сборе, ручка 20 мм")
    fallback.attach(stock)
    assert not fallback.search(dict(name="Кран Ø15 (д.ручка)"),stock,1,lambda c:True)


def test_cover_both_rows_without_duplicate_assignment():
    pools = [[dict(id="a",allocation_score=10),dict(id="b",allocation_score=2)],
             [dict(id="a",allocation_score=3)]]
    assert [c["id"] for c in fallback.allocate(pools)]==["b","a"]
