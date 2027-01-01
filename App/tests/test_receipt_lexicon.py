from scripts.receipt_lexicon import Lexicon,signature,codes


def test_case_and_wrap():
    name='ПНД Труба Черная Ø25'
    assert Lexicon([name]).decode('ПНд Тру- ба черная Ø25').text==name


def test_never_override_numbers_and_codes():
    lex=Lexicon(['Кран FRADOS Ø15','Диск CROWN CT15074','Труба 3,5 мм','Кран ½"'])
    for raw,alt in [('Кран FRADOS Ø25','Кран FRADOS Ø15'),
                    ('Диск CROWN ST15074','Диск CROWN CT15074'),
                    ('Труба 35 мм','Труба 3,5 мм'),('Кран ¾"','Кран ½"')]:
        for review in (True,False):
            r=lex.decode(raw,review,alt)
            assert signature(raw)==signature(r.text)
            assert codes(raw)==codes(r.text)
            assert r.text!=alt


def test_diameter_and_review():
    name='Колесо (Ø20мм)'
    lex=Lexicon([name])
    assert lex.decode('Колесо (220мм)',True,name).text!=name
    assert lex.decode(name,True).status=='Проверить цифры'


def test_no_forced_choice():
    lex=Lexicon(['Размер Ø15','Размер Ø25'])
    assert lex.decode('Размер Ø35').text=='Размер Ø35'
    assert lex.decode('Доставка Рынок').text=='Доставка Рынок'
