"""Build an audit of the manual candidates for unanswered lines on the same stock snapshot."""
from scripts.audit_document_graph import REPORT, Counter, Decimal, read, catalog, is_service_name, json
from App.invoicing.name_fallback import suggestions

def diagnose(rows):
    used = Counter()
    for r in rows:
        if r["cid"]:
            used[r["job"], r["cid"]] += Decimal(r["q"])
    results = []
    with catalog.catalog_scope("buh_kz_01") as idx:
        for row in rows:
            assert idx["snapshot_id"] == row["snapshot"]
            if row["name"]:
                results.append(["", ""])
                continue
            q = Decimal(row["q"])
            if is_service_name(row["a"]):
                results.append(["Услуга", "Не товарная строка"])
                continue
            if q <= 0 or not row["a"].strip():
                results.append(["Данные чека", "Проверить название и количество по фото"])
                continue
            opts = suggestions(row["a"], idx, force=True, analog_only=True)
            available = []
            for t in opts:
                card = catalog.catalog_item(t.get("id"))
                if card and card.get("unit") and not card.get("service"):
                    stock = Decimal(str(card["stock_quantity"])) - used[row["job"], card["id"]]
                    available.append((stock,card))
            if not available:
                results.append(["Нет выдачи", "Проверить OCR, тип товара и наличие в каталоге"])
            else:
                enough = [a for a in available if a[0] >= q]
                stock, best = enough[0] if enough else max(available, key=lambda a:a[0])
                results.append(["Только вручную" if enough else "Остаток",
                                f'{best["name"]} · свободно {stock} {best["unit"]}. Смысл требует проверки.'])
    return results


if __name__ == "__main__":
    details = diagnose(read(REPORT / "after.json"))
    (REPORT / "diagnosis.json").write_text(json.dumps(details, ensure_ascii=False, indent=1), encoding="utf8")
    print(Counter(d[0] for d in details))

