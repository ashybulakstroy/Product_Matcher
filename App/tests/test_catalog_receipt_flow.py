import pytest

from App.ocr.receipt_editing import initialize_row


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
