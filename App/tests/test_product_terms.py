import pytest
from App.invoicing.product_terms import lookup_name, context_pattern, contextual_options
from App.invoicing.attribute_rank import dimensional_distance


@pytest.mark.parametrize("original,expected", [
    ("Ka6enb BBr Hr 3x6", "кабель ввг нг 3x6"),
    ("PPR OTBOA 025", "PPR отвод Ø25"),
    ("Eonrapka CROWN Ø230 CT13305S", "болгарка CROWN Ø230 CT13305S"),
    ("PPR Agantep MaMa 1/2", "PPR адаптер мама 1/2"),
    ("Кран 025 JAKKO", "Кран 025 JAKKO"),
])
def test_read_product_words_only(original, expected):
    assert lookup_name(original) == expected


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
