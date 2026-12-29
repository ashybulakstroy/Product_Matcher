import pytest
from App.invoicing.product_terms import lookup_name, context_pattern, contextual_options
from App.invoicing.attribute_rank import dimensional_distance


@pytest.mark.parametrize("original,expected", [
    ("Автомат ВA47-29 (3ф) 6ЗА ЕК", "Автомат ВА47-29 (3ф) 63А ЕК"),
    ("МЕТАЛЛИСТ УШКО Праямое", "МЕТАЛЛИСТ Ушко прямое"),
    ("Кольцо LТМ 020/15", "Кольцо LTM Ø20/15"),
    ("PPR Кпипсы 232", "PPR Клипсы Ø32"),
    ("PPR Муфта 232", "PPR Муфта Ø32"),
    ("PPR 3аrпушка 040", "PPR Заглушка Ø40"),
    ("Ka6enb BBr Hr 3x6", "кабель ввг нг 3x6"),
    ("PPR OTBOA 025", "PPR отвод Ø25"),
    ("Eonrapka CROWN Ø230 CT13305S", "болгарка CROWN Ø230 CT13305S"),
    ("PPR Agantep MaMa 1/2", "PPR адаптер мама 1/2"),
    ("Кран 025 JAKKO", "Кран 025 JAKKO"),
])
def test_read_product_words_only(original, expected):
    assert lookup_name(original) == expected


@pytest.mark.parametrize("tid,query,first,second", [
    ("T0343", "Попугай (200 мм)", "Клещи переставные 250 мм", "Клещи переставные 300 мм"),
    ("T1587", "PPR Мост Ø20", "Отвод ППР 20", "Отвод ППР с фланцем 20"),
    ("T0964", "Короткая резьба Ø25", 'Ниппель 3/4"', 'Ниппель 1/2"'),
])
def test_document_alternatives(monkeypatch, tid, query, first, second):
    from App.invoicing import product_knowledge as knowledge
    rule = dict(type_id=tid, target=".", definition="", origin="catalog_18")
    monkeypatch.setattr(knowledge, "reviewed_family", lambda *_: rule)
    cards = [{"name": second}, {"name": first}]
    assert [c["name"] for c in knowledge.family_options(query, cards, None)] == [first, second]


def test_ppr_dimensions():
    from App.invoicing.product_knowledge import _ppr_dimensions
    assert _ppr_dimensions("PPR Американка Ø20/15 мама", True) == _ppr_dimensions(
        'Муфта разъемная PPR с вн. рез. 20х1/2" Jakko', True)
    assert _ppr_dimensions("PPR Муфта Переходник вн.- вн. О32/25", False) == {
        "диаметр": "32", "отвод": "25"}


def test_drill_diameter_before_length():
    assert dimensional_distance("Сверло по металлу Ø5 (15 см)", "5.0 х 86 мм, сверло по металлу") == 0


def test_thread_tool_context():
    query = 'Насадка для нарезки резьбы 3/4"'
    cards = [dict(name=x) for x in ('Сменная насадка шлифмашины', 'Клупп 1/2"', 'Клупп 3/4"')]
    assert [x['name'] for x in contextual_options(query, cards, context_pattern(query))] == [
        'Клупп 3/4"', 'Клупп 1/2"']


def test_drill_diameter_and_use():
    query = 'Сверло класс-В по металлу 17 мм'
    assert dimensional_distance(query, 'ЗУБР 16.0 х 178 мм, сверло по металлу') == 1
    assert dimensional_distance(query, 'ЗУБР 17 х 178 мм, сверло по дереву') is None


def test_reviewed_families_use_stock_names(monkeypatch):
    from App.invoicing import product_knowledge as k
    from scripts.enrich_reviewed_families import RULES
    rules = [dict(source=s, target=t, type_id=tid, definition=d) for tid,s,t,d,_ in RULES]
    monkeypatch.setattr(k, 'load', lambda snapshot: {'document_matching': {'reviewed_families': rules}})
    snapshot = ('fixture',)
    def best(query, *names):
        options = k.family_options(query, [dict(name=n) for n in names], snapshot)
        return [o['name'] for o in options]
    assert best('Радиатор алюминиевый 500', 'Крышка радиатора', 'Радиаторы алюминиевые 500') == ['Радиаторы алюминиевые 500']
    assert not best('Ключ для алюминиевых радиаторов', 'Радиаторы алюминиевые 500')
    assert best('Кран сварной Ø100', 'Шаровый кран 20мм', 'Шаровый кран 63мм')[0].endswith('63мм')
    assert best('Крепеж для монтажа штукатурных маяков СКМ-2, 25шт',
                'Крепеж для монтажа штукатурных маяков СКМ-1, 100шт',
                'Крепеж для монтажа штукатурных маяков СКМ-2, 25шт')[0].endswith('25шт')
