import math

import pytest

from App.invoicing import analog_features as af
from App.invoicing import analog_ranker as ranker
from App.invoicing import catalog_1c as catalog
from App.invoicing import invoice_generation
from App.invoicing import name_fallback as fallback
from App.invoicing import product_knowledge as knowledge
from App.invoicing.invoice_service import sufficient_stock


requires_catalog = pytest.mark.skipif(
    not knowledge.FILE.exists(), reason="Requires local product catalog")


@requires_catalog
def test_ranker_returns_calibrated_top3_with_contributions():
    cards = [
        dict(id=0, name="ЗУБР МП-100 черный, 1 мм перманентный маркер (06320-2)",
             stock_quantity=39, unit="шт"),
        dict(id=1, name="ЗУБР МК-400 черный, 2-4 мм маркер-краска (06325-2)",
             stock_quantity=16, unit="шт"),
        dict(id=2, name="ЗУБР МК-400 красный, 2-4 мм маркер-краска (06325-4)",
             stock_quantity=20, unit="шт"),
        dict(id=3, name="Муфта кабельная 50", stock_quantity=50, unit="шт"),
    ]
    index = {"items": cards}
    result = ranker.rerank(
        "Маркер Пермаментный Черный", index, cards, retrieve=False, limit=3,
        eligible=lambda card: sufficient_stock(card, 2))
    assert len(result) == 3
    assert result[0]["id"] == 0
    probabilities = [card["analog_probability"] for card in result]
    assert probabilities == sorted(probabilities, reverse=True)
    assert all(0.55 <= value <= 1.0 for value in probabilities)
    assert all(card["requires_review"] for card in result)
    assert all(card["ranker"] == "analog_logreg_v1" for card in result)
    assert all(card["reasons"][0].startswith("Ранжированный документальный аналог")
               for card in result)
    top = result[0]
    assert top["ranker_reasons"] and all(
        line.startswith(("За:", "Против:")) for line in top["ranker_reasons"])
    contributions = top["ranker_contributions"]
    assert contributions
    assert all({"feature", "label", "value", "value_text", "contribution"} <= set(item)
               for item in contributions)
    assert any(item["contribution"] > 0 for item in contributions)
    trained = ranker.model()
    values = af.pair_features("Маркер Пермаментный Черный", top["name"], knowledge.version())
    probability, parts = ranker.predict(values, trained)
    logit = trained["intercept"] + sum(parts)
    assert math.isclose(logit, math.log(probability / (1.0 - probability)), abs_tol=1e-9)


@requires_catalog
def test_threshold_excludes_weak_candidate_and_can_be_overridden():
    weak = dict(id=1, name="Муфта ППР 25 50/10", stock_quantity=10, unit="шт")
    index = {"items": [weak]}
    assert ranker.rerank("Полусгон 50", index, [weak], retrieve=False) == []
    low = ranker.rerank("Полусгон 50", index, [weak], retrieve=False, threshold=0.0)
    assert [card["id"] for card in low] == [1]
    assert low[0]["analog_probability"] < 0.55
    assert low[0]["requires_review"]


@requires_catalog
def test_stock_service_and_conflict_are_hard_filters():
    cards = [
        dict(id="out", name="Костюм зимний 48 р.", stock_quantity=1, unit="шт"),
        dict(id="service", name="Костюм зимний 48 р.", stock_quantity=10, unit="шт",
             service=True),
        dict(id="summer", name="Костюм летний 48 р.", stock_quantity=10, unit="шт"),
        dict(id="ok", name="Костюм зимний 48 р.", stock_quantity=10, unit="шт"),
    ]
    index = {"items": cards}
    result = ranker.rerank(
        "Костюм зимний 48 р.", index, cards, retrieve=False,
        eligible=lambda card: sufficient_stock(card, 2))
    assert [card["id"] for card in result] == ["ok"]


@requires_catalog
def test_unrelated_type_gate_and_type_conflict_penalty():
    cards = [
        dict(name="Муфта кабельная 50", id=0, stock_quantity=10, unit="шт"),
        dict(name="Муфта с наружной резьбой 50", id=1, stock_quantity=10, unit="шт"),
        dict(name="Муфта с внутренней резьбой 50", id=2, stock_quantity=10, unit="шт"),
    ]
    index = {"items": cards}
    result = ranker.rerank(
        "Полусгон 50", index, [], retrieve=True, threshold=0.0,
        eligible=lambda card: sufficient_stock(card, 2))
    assert 0 not in [card["id"] for card in result]
    oil = dict(name="Масляный фильтр", id="oil", stock_quantity=10, unit="шт")
    assert ranker.rerank(
        "PPR Фильтр Ø32", {"items": [oil]}, [oil], retrieve=True, threshold=0.0) == []
    probability, items, values = ranker.predict_pair(
        "Полусгон 50", "Муфта ППР 25 50/10", knowledge.version())
    assert values["type_conflict"] == 1.0
    assert probability < 0.55
    conflict = [item for item in items if item["feature"] == "type_conflict"]
    assert conflict and conflict[0]["contribution"] < 0


@requires_catalog
def test_feature_schema_handles_diameter_model_codes_and_compounds():
    snapshot = knowledge.version()
    q = af.product_view("Сверло по дереву 5 мм", snapshot)
    zubr = af.product_view(
        "ЗУБР  d 5 x 85/45 мм, М-образная заточка, спиральное сверло по дереву (29421-085-05)",
        snapshot)
    three = af.product_view("СВЕРЛО ПО ДЕРЕВУ, 3 ММ, ЦИЛИНДРИЧЕСКИЙ ХВОСТОВИК", snapshot)
    assert "5" in q.numbers and "5" in zubr.numbers and "3" in three.numbers
    assert ("мм", (5.0,)) in q.measures
    assert ("мм", (5.0, 45.0)) in zubr.measures
    exact = af.feature_dict(af.pair_features(
        q.raw, zubr.raw, snapshot, query_view=q, target_view=zubr))
    other = af.feature_dict(af.pair_features(
        q.raw, three.raw, snapshot, query_view=q, target_view=three))
    assert exact["measure_closeness"] == 1.0 and exact["measure_conflict"] == 0.0
    assert other["measure_conflict"] == 1.0 and other["measure_closeness"] < 1.0

    filter_view = af.product_view("PPR Фильтр Ø32", snapshot)
    assert "32" in filter_view.numbers
    assert ("мм", (32.0,)) in filter_view.measures
    assert af.product_view("Уголок 50 т 2,5 (Шымкет)", snapshot).numbers == {"2.5", "50"}

    # Pure numbers are specification values, not model/article codes.
    bite = af.product_view("Бита для шуруповерта 150 mm SNzO", snapshot)
    fan = af.product_view("Вентилятор канальный ВК-150", snapshot)
    values = af.feature_dict(af.pair_features(
        bite.raw, fan.raw, snapshot, query_view=bite, target_view=fan))
    assert values["model_token_overlap"] == 0.0


def test_automotive_and_plumbing_filters_conflict():
    from App.invoicing.automatic_identity import conflicting_use
    assert conflicting_use("PPR Фильтр Ø32", "Масляный фильтр")
    assert not conflicting_use("Масляный фильтр", "Фильтр масляный")


@requires_catalog
def test_disabled_ranker_preserves_old_graph_path(monkeypatch):
    cards = [
        dict(id=i, name=name, stock_quantity=qty, unit="шт")
        for i, (name, qty) in enumerate([
            ("Сверло по стеклу 5 мм", 99),
            ("Сверло по дереву 10 мм", 5),
            ("Сверло по дереву 5 мм", 1),
            ("Сверло по дереву 4 мм, цилиндрический хвостовик", 3),
        ])
    ]
    monkeypatch.setenv("INVOICE_ANALOG_RANKER", "0")
    old = fallback.suggestions(
        "Сверло по дереву 5 мм", {"items": cards}, analog_only=True, force=True,
        eligible=lambda card: sufficient_stock(card, 2))
    assert old
    assert all("analog_probability" not in card for card in old)


def test_corrupt_or_missing_model_falls_back_to_existing(monkeypatch, tmp_path):
    existing = [dict(id="keep", name="Товар", score=50, requires_review=True)]
    index = {"items": existing}
    for path in (tmp_path / "missing.json", tmp_path / "corrupt.json"):
        if path.name.startswith("corrupt"):
            path.write_text("{", encoding="utf-8")
        monkeypatch.setattr(ranker, "MODEL_FILE", path)
        ranker._load_model.cache_clear()
        assert ranker.model() is None
        assert ranker.rerank("Товар", index, existing) is existing


def test_fill_draft_passes_each_rows_price_and_quantity(monkeypatch):
    monkeypatch.setattr(catalog, "catalog", lambda: {"stock_source": "json", "items": []})
    monkeypatch.setattr(invoice_generation, "catalog_item", lambda key: None)
    monkeypatch.setattr(invoice_generation, "suggest_catalog", lambda *args, **kwargs: None)
    calls = []

    def fake_suggestions(query, index, **kwargs):
        calls.append((query, kwargs.get("receipt_price"), kwargs.get("required_quantity")))
        return []

    monkeypatch.setattr(fallback, "suggestions", fake_suggestions)
    items = [
        dict(row_id="1", source_index=0, source_name="Товар А", quantity="2",
             name=None, service=False),
        dict(row_id="2", source_index=1, source_name="Товар Б", quantity="5",
             name=None, service=False),
    ]
    invoice_generation._fill_draft(
        items, [dict(price="100"), dict(price="250")], {}, [])
    assert [(query, str(price), str(quantity)) for query, price, quantity in calls] == [
        ("Товар А", "100", "2"), ("Товар Б", "250", "5")]
