import pytest
from App.invoicing.attribute_rank import ranked, features, adjustment


@pytest.mark.parametrize("source,old,better", [
    ("Кабель ВВГ нг 3х6", "Кабель ВВГ 3*2,5", "Кабель ВВГ 3 x 6"),
    ("Поливной шланг Ø20 -50 м", "Шланг поливной 16мм", "Шланг поливной 20 мм"),
    ("Болт 16х80", "Болт М16*20", "Болт DIN 933 М16*60"),
    ("Розетка б/з", "Розетка с/з", "Розетка без заземления"),
    ("Хомут нейлоновый 2,5х150", "Хомут 3,6*250", "Хомут 2.5*150"),
    ("Пистолет для монтажной пены", "Пистолет поливочный", "Пистолет для пены"),
    ("Краска красная 400 мл", "Краска белая 400 мл", "Краска красная 400мл"),
])
def test_attributes_outrank_slightly_better_text(source, old, better):
    cards = [dict(name=old,score=82), dict(name=better,score=80)]
    assert ranked(source, cards) == cards[::-1]


def test_pipe_pressure_is_not_diameter():
    assert 'диаметр, мм' not in features('Труба ППР (PN 20)')
    assert 'диаметр 63 → 25 мм' in adjustment('Труба ППР (PN 20) 63','Труба ППР (PN 20) 25')[1]
    assert features('Круг шлифовальный P80,125мм,5шт')['первый размер'] == 125


def test_thread():
    assert features('Муфта с внешней резьбой 20х3/4"')['резьба'] == 'наружная'
    assert features('Муфта с вн. рез. 20х3/4"')['резьба, дюймы'] == .75


def test_grinder_diameter():
    source = 'Болгарка CROWN Ø230 CT13305S'
    other = 'Угловая шлифмашина CROWN CT13034 , 1300Вт, 180мм, 220В/50Гц'
    assert features(source)['диаметр диска, мм'] == 230
    assert features(other)['диаметр диска, мм'] == 180
    assert adjustment(source, other)[0] > adjustment(source, other.replace('180мм', '125мм'))[0]


def test_cutting_disc_size_and_use():
    from App.invoicing.attribute_rank import size_priority
    source = 'Диск отрезной по металлу 180х1,8'
    assert size_priority(source, 'Диск отрезной по металлу 180х1,6')
    assert not size_priority(source, 'Диск отрезной по камню 180х1,6')
    assert not size_priority(source, 'Диск отрезной по металлу 125х1,6')
