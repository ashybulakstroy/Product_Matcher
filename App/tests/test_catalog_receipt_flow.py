import pytest

from App.ocr.receipt_editing import initialize_row


@pytest.mark.parametrize("size,connection,handle,article", [
    ("Ø15","M/м","д.ручка","999740"),
    ("Ø15","п/М","д.ручка","999739"),
    ("Ø15","?/м","д.ручка",""),
    ("Ø15","м/п","д.ручка",""),
    ("Ø20","м/м","д.ручка",""),
    ("Ø15","м/м","бабочка",""),
])
def test_close_connection_choices(size,connection,handle,article):
    raw = f"Кран FRADOS {size} {connection} ({handle}) (kIlipfel,eIka)"
    candidates = [dict(name=f"Кран FRADOS Ø15 {pair} (д.ручка) (klipfel,elka)",
                       score=score, normalized=pair, sources=[dict(article=code)])
                  for pair,score,code in [("м/м",96.3,"999740"),("п/м",93.83,"999739")]]
    match = dict(best=candidates[0],top_matches=candidates,gap=2.47,status="review")
    cell = dict(text=raw,real40_raw=raw,real40_review=True)
    row = initialize_row(dict(kind="product",cells=dict(name=cell),match=match))
    assert row["article"]==article
    assert row["needs_name_review"]==bool(not article)
    assert cell["real40_raw"]==raw


@pytest.mark.parametrize("raw,name,status,gap,accepted", [
    ("PPR Тройник Ø32/25", "PPR Тройник Ø32/25", "exact_name", 5, True),
    ("PPR Адаптер Ø32/20 папа З/4", "PPR Адаптер Ø32/20 папа 3/4", "suggested", 6, True),
    ("Кабель 90 м", "Кабель 100 м", "exact_name", 6, False),
    ("Муфта Ø32", "Муфта Ø32", "exact_name", 0, False),
    ("Кран RC-34", "Кран RC-35", "exact_name", 7, False),
])
def test_catalog_identity_preserves_evidence(raw, name, status, gap, accepted):
    cell = dict(text=name if status=="exact_name" else raw,
                real40_review=status=="exact_name", real40_raw=raw)
    best = dict(name=name, normalized="key", score=97, sources=[dict(article="A1")])
    row = initialize_row(dict(kind="product", cells=dict(name=cell),
                              match=dict(status=status, gap=gap, best=best)))
    assert cell["real40_raw"] == raw
    assert row["needs_name_review"] is not accepted
    assert row["article"] == ("A1" if accepted else "")
    assert row["catalog_key"] == ("key" if accepted else "")
    if accepted:
        assert row["name"] == name


@pytest.mark.parametrize("separator", ["хх","xx","хx","××"," × "," X "])
def test_dimension_spelling_requires_unique_card(separator,monkeypatch):
    from App.ocr import real40
    from App.ocr.receipt_lexicon import Lexicon
    raw = f"Кабель КГ 1{separator}35 ( PREMIUM KABLO,HAS KABLO )"
    name = "Кабель КГ 1х35 ( PREMIUM KABLO,HAS KABLO )"
    monkeypatch.setattr(real40,"second_view",lambda *_:pytest.fail("Unnecessary OCR"))
    primary = dict(text=raw,real40_raw=raw,confidence=.91,real40_review=True)
    cell = real40.fast_catalog_route(primary,Lexicon([name]),object())
    for gap,articles,candidate,ok in [
        (9.8,["КГ135","КГ135"],name,True),
        (0,["КГ135"],name,False),
        (9.8,["КГ135","other"],name,False),
        (9.8,["КГ125"],name.replace("35","25"),False),
    ]:
        best = dict(name=candidate,normalized="key",score=98.7,
                    sources=[dict(article=a) for a in articles])
        row = initialize_row(dict(kind="product",cells=dict(name=cell.copy()),
                                  match=dict(status="suggested",gap=gap,best=best)))
        assert row["needs_name_review"] is not ok
        assert row["name"] == (name if ok else raw)
        assert row["article"] == ("КГ135" if ok else "")
        assert row["cells"]["name"]["real40_raw"] == raw


@pytest.mark.parametrize("word,other,accept", [
    ("SkкупVег","Фумлента Skyriver 15 м для использование газа (желтая)",True),
    ("Skyrver","Фумлента Skyriver 15 м для использование газа (желтая)",True),
    ("Skyrver","Фумлента Skyrover 15 м (белая)",False),
])
def test_full_name_tie_break(word,other,accept):
    text = f"Фумлента {word} 15 м (белая)"
    cell = dict(text=text,real40_raw=text,real40_review=True)
    best = dict(name="Фумлента Skyriver 15 м (белая)",score=89.29,
                normalized="key",sources=[dict(article="6177236")])
    match = dict(status="review",gap=3.79,best=best,
                 top_matches=[best,dict(name=other,score=85.5)])
    row = initialize_row(dict(kind="product",cells=dict(name=cell),match=match))
    assert row["article"]==("6177236" if accept else "")
    assert row["needs_name_review"] is not accept


@pytest.mark.parametrize("color,diameter,articles,second,accept", [
    ("белый",25,["БГ25"],95.56,True),
    ("белый",25,["БГ25"],99.99,True),
    ("серый",25,["БГ25"],95.56,False),
    ("белый",20,["БГ25"],95.56,False),
    ("белый",25,["БГ25","г25"],95.56,False),
    ("белый",25,["БГ25"],100,False),
])
def test_exact_name_with_close_neighbor(color,diameter,articles,second,accept):
    raw = f"Труба ППР стекловолокном {color} (PN 20) {diameter} Jакко"
    name = "Труба ППР стекловолокном  белый  (PN 20)  25 Jakko"
    cell = dict(text=name,real40_raw=raw,real40_review=True)
    best = dict(name=name,normalized="key",score=100,
                sources=[dict(article=a) for a in articles])
    match = dict(status="exact_name",gap=100-second,best=best,
                 top_matches=[best,dict(name=name.replace("белый","серый"),score=second)])
    row = initialize_row(dict(kind="product",cells=dict(name=cell),match=match))
    assert row["needs_name_review"] is not accept
    assert row["article"]==("БГ25" if accept else "")
    assert cell["real40_raw"]==raw


def test_joint_v5_confirmation_requires_trusted_math():
    from App.pipeline import _confirmed_v5
    rows = [dict(row_id=i, kind="product", cells=dict(quantity=dict(text=""),
            price=dict(text="100"))) for i in (1, 2)]
    readings = [dict(row_id=i, field="quantity", text=str(i), confidence=.99) for i in (1, 2)]
    keys = [(1, "quantity"), (2, "quantity")]
    def check(total):
        return _confirmed_v5(rows, dict(observations=readings, errors=[]), keys,
                             total, [dict(total=total, confidence=.99)], 16)
    assert check("300") == set(keys)
    assert not check("301")
    readings[0]["confidence"] = .6
    assert not check("300")
    assert rows[0]["cells"]["quantity"]["text"] == ""
