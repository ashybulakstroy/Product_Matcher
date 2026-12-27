import pytest

from App.invoicing import product_knowledge as knowledge
from App.invoicing.automatic_identity import compatible

pytestmark = pytest.mark.skipif(not knowledge.FILE.exists(), reason='Local knowledge required')


@pytest.mark.parametrize('query,target', [
    ('Масляный радиатор 11 секций', 'Фильтр масляный Honda'),
    ('Поддон стальной эмалированный 800*800мм', 'Штукатурка Ротбанд 30 кг (на поддоне)'),
    ('Болгарка CROWN Ø230 CT13305S', 'Инверторный сварочный аппарат CROWN CT33100'),
    ('Раковина Ясаман 63см', 'Смеситель для раковины высокий HAIBA'),
    ('Миксер 900 Вт', 'Миксер для смесей, хвостовик SDS+'),
    ('Линейка треугольник большой', 'Пакет большой'),
    ('Tytan Professional Краска аэрозольная', 'Tytan Professional Анкер химический'),
])
def test_reject_incidental_similarity(query, target):
    assert not compatible(query, target, knowledge.version())


@pytest.mark.parametrize('query,target', [
    ('Электрод Арсенал Ø3 ( 2,5 кг ) бумажный', 'Электроды МР-3 АРС Арсенал д.3 мм (пачка 2,5 кг)'),
    ('Кабель КГ 4х4 ( PREMIUM KABLO )', 'Кабель КГ 4х4'),
    ('Краска аэрозольная TYTAN 400 мл', 'TYTAN Краска аэрозольная, черная матовая, 400 мл'),
])
def test_keep_product_type(query, target):
    assert compatible(query, target, knowledge.version())
