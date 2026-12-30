import pytest

from App.invoicing import name_fallback as fallback
from App.invoicing.invoice_service import sufficient_stock


@pytest.mark.parametrize("query,match,conflict", [
    ("Колокольчик 100/50", "Переход канализационный 100/50", "Переход канализационный 50/100"),
    ("Зонтик 10х120", "Тарельчатый дюбель 10х120", "Тарельчатый дюбель 10х100"),
    ("Бобина для триммера 2.4 мм", "Триммерная головка 2.4 мм", "Триммерная головка 2.4 см"),
    ("Держак для сварки DGM EH200", "Электрододержатель DGM EH200", "Электрододержатель DGM EH300"),
    ("Штангель 150 мм", "Штангенциркуль 150 мм", "Чехол для штангенциркуля 150 мм"),
])
def test_synonyms_and_conflicts(query, match, conflict):
    if not fallback.knowledge.FILE.exists():
        pytest.skip("Requires local V5 catalog")
    cards = [dict(id=i, name=n) for i, n in enumerate([match, conflict, match])]
    assert [c['id'] for c in fallback._semantic(query, cards)] == [0, 2]


def test_v5_runs_only_after_stock_filter(monkeypatch):
    monkeypatch.setenv("INVOICE_V5_FALLBACK", "1")
    monkeypatch.setenv("INVOICE_NAME_FALLBACK", "1")
    old = dict(id="old", stock_quantity=1)
    new = dict(id="new", stock_quantity=3)
    monkeypatch.setattr(fallback, "_legacy", lambda *args, **kwargs: [old])
    monkeypatch.setattr(fallback, "_semantic", lambda *args: [new])
    index = {"items": [old, new]}
    assert fallback.suggestions("query", index) == [old]
    def eligible(card):
        return sufficient_stock(card, 2)
    assert fallback.suggestions("query", index, eligible=eligible) == [new]
    monkeypatch.setenv("INVOICE_V5_FALLBACK", "0")
    assert fallback.suggestions("query", index, eligible=eligible) == []


@pytest.mark.skipif(not fallback.knowledge.FILE.exists(), reason="Requires local product catalog")
def test_analogs_rank_purpose_then_size(monkeypatch):
    monkeypatch.setenv("INVOICE_FUNCTIONAL_ANALOGS", "1")
    cards = [
        dict(id=i, name=name, stock_quantity=qty)
        for i, (name, qty) in enumerate([
            ("Сверло по стеклу 5 мм", 99),
            ("Сверло по дереву 10 мм", 5),
            ("Сверло по дереву 5 мм", 1),
            ("Сверло по дереву 4 мм, цилиндрический хвостовик", 3),
        ])
    ]
    result = fallback.suggestions("Сверло по дереву 5 мм", {"items":cards},
                                  analog_only=True, force=True,
                                  eligible=lambda c: sufficient_stock(c, 2))
    assert [x["id"] for x in result] == [3, 1, 0]
    assert result[0]["score"] > result[1]["score"]
    assert result[0]["requires_review"]
    assert "5 → 4" in str(result[0]["reasons"])

@pytest.mark.skipif(not fallback.knowledge.FILE.exists(), reason="Requires local product catalog")
def test_enriched_pipe_analogs():
    knowledge = fallback.knowledge
    version = knowledge.version()
    card = knowledge.source_card("Полусгон 50", version)
    assert card["GoodName"] == "Полусгон Ø50"
    assert card["search_profile"]["attributes"]["диаметр, мм"] == "50"
    names = ["Муфта кабельная 50", "Муфта ППР 25 50/10", "Муфта с наружной резьбой 50",
             "Муфта с наружной резьбой 50", "Муфта с внутренней резьбой 50", "Полусгон 50"]
    cards = [dict(name=name, id=i, stock_quantity=1 if i == 5 else 10) for i,name in enumerate(names)]
    for direct in (True, False):
        result = fallback.suggestions("Полусгон 50", {"items": cards}, analog_only=direct,
                                      force=True, eligible=lambda x: sufficient_stock(x, 2))
        assert all(x["requires_review"] for x in result)
        if direct:
            # Explicit analog search goes through the calibrated ranker and
            # rejects the unrelated PPR coupling below the probability threshold.
            assert [x["id"] for x in result] == [2, 3, 4]
            assert all("analog_probability" in x for x in result)
            assert "Резьба — внутренняя" in str(result[-1]["reasons"])
        else:
            assert [x["id"] for x in result] == [2, 3, 4, 1]
            assert "50 → 25" in str(result[-1]["reasons"])


def test_card_description_attributes_rank_new_stock(monkeypatch):
    knowledge = fallback.knowledge
    monkeypatch.setattr(knowledge, "source_card", lambda *args: {
        "GoodName": "Товар", "search_profile": {"type_id":"T123", "type":"Товар",
                                                "description_attributes":{"мощность, Вт":"450"}}})
    monkeypatch.setattr(knowledge, "_describe", lambda *args: None)
    monkeypatch.setattr(knowledge, "_relations", lambda v: ({}, {}, dict(type=1,name=1,category=1,attributes=1)))
    monkeypatch.setattr(knowledge, "_index", lambda *args: {
        "T123": [(0,"Товар",{"мощность, Вт":"100"}),(1,"Товар",{"мощность, Вт":"450"})]})
    result = knowledge.analogs("Товар", [{"name":"Новый 100"},{"name":"Новый 450"}], None)
    assert result[0]["name"] == "Новый 450"

@pytest.mark.skipif(not fallback.knowledge.FILE.exists(), reason="Requires local product catalog")
@pytest.mark.parametrize("query,other", [
    ("Болт 10х100", "Гайка М10"),
    ("Спот 15W", "Прожектор 15W"),
    ("CROWN Перфоратор CT18108 BMC 800W", "Дрель 800W"),
])
def test_document_families(query, other):
    k = fallback.knowledge
    results = k.analogs(query, [{"name": other}, {"name":"Керосин 4л"}], k.version())
    assert [r["name"] for r in results] == [other]
    assert results[0]["requires_review"]


@pytest.mark.skipif(not fallback.knowledge.FILE.exists(), reason="Requires local product catalog")
def test_category_evidence_is_not_a_confirmed_type():
    k = fallback.knowledge
    s = k.source_card("Узор Бабочка", k.version())["search_profile"]
    assert s["needs_type_review"] and s["purpose_source"] == "category_hint"
    assert s["related_type_ids"] and not s.get("type_id")

@pytest.mark.skipif(not fallback.knowledge.FILE.exists(), reason="Requires local product catalog")
def test_ring_auto_selection_and_explicit_modes(monkeypatch):
    from App.invoicing import catalog_1c
    name = "Кольцо LTM Ø25/15"
    concrete = dict(name="Кольцо бетонное круглое д.2 м")
    fitting = dict(name="Кольцо LTM Ø25/15")
    assert catalog_1c.automatic_candidates(name, [concrete, fitting]) == [fitting]
    assert catalog_1c.automatic_candidates(concrete["name"], [concrete]) == [concrete]
    monkeypatch.setattr(fallback, "_legacy", lambda *a, **kw: [])
    monkeypatch.setattr(fallback, "_semantic", lambda *a: [])
    monkeypatch.setattr(fallback.knowledge, "analogs", lambda *a: [fitting])
    index = {"items": [fitting]}
    assert fallback.suggestions(name, index, force=True, semantic_only=True) == []
    analog = fallback.suggestions(name, index, force=True, analog_only=True)
    assert [(x.get("id"), x["name"]) for x in analog] == [(fitting.get("id"), fitting["name"])]
    assert analog[0]["requires_review"] and "analog_probability" in analog[0]
    auto = fallback.suggestions(name, index, force=True)
    assert [(x.get("id"), x["name"]) for x in auto] == [(fitting.get("id"), fitting["name"])]

@pytest.mark.skipif(not fallback.knowledge.FILE.exists(), reason="Requires local product catalog")
def test_hose_fitting_not_selected_by_color():
    from App.invoicing.catalog_1c import automatic_candidates
    source = "Ёрж Ø15 папа чёрный"
    cards = [dict(name=n, match_method="default_fallback", id=i) for i, n in enumerate([
        "Агрол черный 15", "Черный пластиковый нож",
        "Штуцерный адаптер с внутренней резьбой", "Штуцерный адаптер с внешней резьбой"])]
    assert automatic_candidates(source, cards) == []
    assert automatic_candidates("Нож черный", cards) == [cards[1]]
    for query in (source, source.replace("Ёрж", "Ёрш")):
        found = fallback.knowledge.analogs(query, cards, fallback.knowledge.version())
        assert [c["id"] for c in found] == [3, 2]
        assert all(c["requires_review"] for c in found)


@pytest.mark.skipif(not fallback.knowledge.FILE.exists(), reason="Requires local product catalog")
@pytest.mark.parametrize("query,target,reason,limit", [
    ("Байкал. БК2001 миксер 900 Вт 0-900мин с регулятором скорости",
     "Миксер ЭКСПЕРТ 52160 SDS оцинкованный, хвостовик SDS+, диаметр 100мм",
     "Насадка", 15),
    ("Костюм Зимн.Люксор Хаки р 48-50", "Костюм летний Vulcan к/пк р. 48-50/3",
     "Зимний → летний", 43),
])
def test_weak_documentary_analog(query, target, reason, limit):
    k = fallback.knowledge
    result, = k.analogs(query, [dict(name=target)], k.version())
    assert result["requires_review"] and result["score"] <= limit
    assert reason in " ".join(result["reasons"])


@pytest.mark.skipif(not fallback.knowledge.FILE.exists(), reason="Requires local product catalog")
def test_measuring_square_before_tape():
    k = fallback.knowledge
    cards = [dict(name="Рулетка 5м"), dict(name="Угольник алюминиевый литой 300 мм Вихрь, шт")]
    found = k.analogs("Линейка треугольник большой", cards, k.version())
    assert [item["name"] for item in found] == [cards[1]["name"], cards[0]["name"]]
