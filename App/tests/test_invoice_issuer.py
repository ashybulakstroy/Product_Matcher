import pytest

from App.invoicing import invoice_generation as generation, invoice_service as service


def test_missing_issuer_only_allows_draft(tmp_path, monkeypatch):
    path = tmp_path / "invoice_issuer.json"
    monkeypatch.setattr(generation, "ISSUER_PATH", path)
    source = dict(date="30.12.2026", order_number="123")
    row = dict(row_id="1", name="Товар", unit="шт", quantity="1", price="100",
               amount="100", source_amount="100")
    result = dict(items=[row], total="100", vat_amount="0", warnings=[])
    model = dict(validation_status="match", generation=result)
    draft = generation.invoice_document(source, result)
    assert draft["issuer_missing"] and not draft["ready"]
    assert service.exchange_reasons(dict(model, document=draft))
    assert service._blocked_reasons(source, result, draft)
    path.write_text('{"name":"Supplier"}', encoding="utf8")
    restored = generation.invoice_document(source, result)
    assert restored["ready"] and restored["token"] != draft["token"]
    assert not service.exchange_reasons(dict(model, document=restored))
    path.write_text('{', encoding="utf8")
    with pytest.raises(ValueError):
        generation.invoice_document(source, result)
