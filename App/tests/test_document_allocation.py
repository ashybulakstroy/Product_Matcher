import json

from App.invoicing import document_categories as categories
from App.invoicing.invoice_assignment import maximum_assignment


def test_global_optimum():
    rows = [[dict(id=k, score=v) for k, v in zip("ab", scores)]
            for scores in [(95, 90), (93, 30)]]
    assert [r["id"] for r in maximum_assignment(rows)] == ["b", "a"]


def test_chuck():
    names = ["Патрон ПТ 1", "Дрель патрон 10мм", "Дрель патрон 13мм",
             "Патрон сверлильный 13 мм"]
    result = categories.tool_options("Патрон Самозажимной 13 мм",
                                     dict(items=[dict(name=n) for n in names]), None)
    assert [c["name"] for c in result] == names[:0:-1]
    assert "в сборе" in result[1]["reasons"][0]


def test_confirmations(tmp_path, monkeypatch):
    monkeypatch.setattr(categories, "TRAINING_DIR", tmp_path)
    monkeypatch.setattr(categories, "path_for", lambda n: ("tools", "drill", n))
    model = dict(generation=dict(items=[dict(row_id=1, match_status="manual",
                                            source_name="a", name="b")]), selections={"1": {}})
    examples = categories.confirmed_examples(model)
    path = tmp_path / "case_test" / "expected.json"
    path.parent.mkdir()
    path.write_text(json.dumps(dict(database_id="db", training_ready=True,
                                    confirmation=dict(links_checked=True),
                                    confirmed_categories=examples * 2)))
    def score(db):
        return categories.rank("a", [dict(name="b", score=80)], db)[0]["allocation_score"]
    assert score("db") == score("other") + 1
    model["generation"]["items"][0]["match_status"] = "suggested"
    assert not categories.confirmed_examples(model)
