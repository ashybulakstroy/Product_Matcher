import json
from types import SimpleNamespace

import pytest
from App.invoicing import document_graph as graph


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for flag in ("INVOICE_DOCUMENT_GRAPH", "INVOICE_FUNCTIONAL_ANALOGS", "INVOICE_V5_FALLBACK"):
        monkeypatch.delenv(flag, raising=False)
    nodes = json.loads(graph.FILE.read_text("utf-8-sig"))["nodes"]
    known = [{"type_id": key} for key in nodes if key.startswith("T")]
    monkeypatch.setattr(graph, "knowledge", SimpleNamespace(
        version=lambda: ("test",), load=lambda _: {"types": known}, source_card=lambda *_: None))
    graph._load.cache_clear()


def catalog(*names):
    return {"items": [{"name": name, "id": i+1} for i, name in enumerate(names)]}


def test_new_stock_without_rebuilding_graph():
    old = catalog("Растворитель 646 4л")
    new = catalog("Нефрас С4-155/200 4л", "Уайт-спирит 4л", "Уайт-спирит 1л")
    assert graph.expand("Керосин 4л", old, [])[0]["id"] == 1
    results = graph.expand("Керосин 4л", new, [])
    assert [c["id"] for c in results] == [2, 1, 3]
    assert all(c["requires_review"] for c in results)
    assert graph.expand("Керосин 4л", new, [], lambda c:c["id"] != 2)[0]["id"] == 1


def test_no_transitive_match_or_services():
    index = catalog("Обезжириватель", "Керосин", "Бочка для нефраса")
    index["items"][1]["service"] = True
    assert not graph.expand("Нефрас", index, [])


def test_no_hijack_of_accessories():
    assert not graph.expand("Диск для УШМ", catalog("Болгарка"), [])


def test_preserve_old_options_and_deduplicate():
    index = catalog("Бочонок ниппель 1/2\"", "Муфта с нар. рез. 32", "Другое")
    existing = index["items"][1:]
    ranked = graph.expand("Полусгон Ø15", index, existing)
    assert [c["id"] for c in ranked] == [1, 2, 3]


def test_graph_disabled(monkeypatch):
    monkeypatch.setenv("INVOICE_DOCUMENT_GRAPH", "0")
    assert graph.expand("Полусгон Ø15", catalog("Бочонок ниппель 1/2\""), []) == []


def test_bad_edge_and_corrupt_file(monkeypatch, tmp_path):
    with pytest.raises(ValueError):
        graph.validate({"version":1, "nodes":{"x":{"pattern":"x","label":"x","links":{"bad":50}}}}, set())
    path = tmp_path / "bad.json"
    path.write_text("{")
    monkeypatch.setattr(graph, "FILE", path)
    old = [{"id":1}]
    assert graph.expand("Керосин", catalog("Нефрас"), old) is old

