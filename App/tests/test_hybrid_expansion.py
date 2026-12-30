from App.invoicing import hybrid_search as h


def test_audit_separates_stock_shortage_from_occupied_and_predictions():
    rows = [dict(row_id=1, source_name="Кран", name="Кран шаровый", catalog_id="a"),
            dict(row_id=2, source_name="Кран 15", name=None, quantity="4"),
            dict(row_id=3, source_name="Ремкомплект для радиатора", name=None, quantity="8")]
    cards = [dict(id=k, name=name, unit="шт", stock_quantity=q)
             for k, name, q in [("a","Кран шаровый",12), ("b","Комплект радиаторный",6),
                                ("c","Комплект радиаторный",3)]]
    report = h.audit_rows(rows, cards, {}, lambda *_: "перекрытие потока")
    assert report["filled"] == 1 and report["topic"] == "Сантехника и отопление"
    tap, kit = report["diagnostics"]
    assert tap["candidates"][0]["reasons"] == ["занято строкой 1"]
    assert kit["check_combined_stock"][0]["total"] == "9"
    assert kit["status"] == "нет допустимых кандидатов"
    assert rows[2]["name"] is None


def test_topic_and_prediction_do_not_override_missing_gas_evidence():
    report = h.audit_rows([dict(row_id=1, source_name="Фумлента для газа", quantity="1")],
                          [dict(id="a", name="Лен сантехнический", unit="шт", stock_quantity=3)],
                          {}, lambda *_: "герметизация резьбы")
    assert report["diagnostics"][0]["candidates"][0]["reasons"] == ["назначение для газа не подтверждено"]


def test_unknown_type_neighbors_require_shared_word(monkeypatch):
    h_names = ("сбросник casela 25", "сбросник casela 20")
    monkeypatch.setattr(h, "_neighbors", h_names)
    index = h.tfidf_15._prepare(h_names)
    assert not h._nearby(h_names[0], None, index)
    assert h._nearby(h_names[0], None, index, expand=True)[1] > 0


def test_expansion_preserves_first_pass_and_stock(monkeypatch):
    calls = []
    def semantic(names, text):
        calls.append(text)
        return {0: .85, 1: .88}
    monkeypatch.setattr(h, "_semantic", semantic)
    monkeypatch.setattr(h, "_neighbors", ())
    monkeypatch.setattr(h.tfidf_15, "_scores", lambda *args: {0: .08, 1: .08})
    cards = [dict(id=i, name=name, stock_quantity=10, unit="шт") for i, name in
             enumerate(["Радиаторы алюминиевые 500", "Кисть радиаторная 500"])]
    def run():
        return h.search("Радиатор биметаллический 500", {"items": cards}, [], None, 8)
    result = run()
    assert len(calls) == 2
    assert [r["id"] for r in result] == [0]
    assert result[0]["requires_review"]
    cards[0]["stock_quantity"] = 1
    assert not run()
    cards[0].update(name="Радиатор биметаллический 500", stock_quantity=10)
    calls.clear()
    assert run() and len(calls) == 1


def test_cross_encoder_is_bounded_and_optional(monkeypatch):
    cards = [dict(name=n, score=50, reasons=[]) for n in ("one", "two")]
    monkeypatch.setenv("INVOICE_HYBRID_CROSS", "1")
    monkeypatch.setattr(h, "_cross_scores", lambda *args: (-12., 7.))
    h._rerank("query", cards)
    assert [c["score"] for c in cards] == [50, 53]
    monkeypatch.setenv("INVOICE_HYBRID_CROSS", "0")
    h._rerank("query", cards)
    assert [c["score"] for c in cards] == [50, 53]
