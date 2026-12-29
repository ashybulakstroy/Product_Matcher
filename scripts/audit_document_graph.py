"""Run from repository root with python -m scripts.audit_document_graph before|after."""
from collections import Counter
from decimal import Decimal
import json
import sys
from pathlib import Path

from App.invoicing import catalog_1c as catalog, invoice_generation as generation
from App.invoicing.product_terms import is_service_name

REPORT = Path("reports/graph")


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    jobs = read(Path("reports/combined/inputs.json"))
    other = Path("reports/project17")
    data = read(other / "inputs.json")
    for photo, job in read(other / "sample.json").items():
        jobs.setdefault(photo, data[job])
    return jobs


def replay():
    rows = []
    with catalog.catalog_scope("buh_kz_01") as index:
        for photo, job in inputs().items():
            items = [dict(row_id=r["i"], source_index=i, source_name=r["a"], quantity=r["q"],
                          name=None, service=False) for i, r in enumerate(job["rows"])]
            generation._fill_draft(items, job["rows"], {}, [])
            used = Counter()
            for source, item in zip(job["rows"], items, strict=True):
                card = catalog.catalog_item(item.get("catalog_id")) or {}
                if card:
                    used[card["id"]] += Decimal(source["q"])
                    assert catalog.sufficient_stock(card, used[card["id"]])
                rows.append(dict(**source, project=job["project"], job=job["job"], photo=photo,
                                 name=item["name"] or "", method=item.get("suggestion_method"),
                                 reasons=item.get("suggestion_reasons", []), cid=card.get("id"),
                                 stock=card.get("stock_quantity"), unit=card.get("unit"),
                                 snapshot=index.get("snapshot_id"), date=index["stock_as_of"]))
    return rows


if __name__ == "__main__":
    REPORT.mkdir(exist_ok=True)
    rows = replay()
    with (REPORT / (sys.argv[1] + ".json")).open("x", encoding="utf8") as out:
        json.dump(rows, out, ensure_ascii=False, default=str, indent=1)
    print(len(rows), sum(bool(row["name"]) for row in rows))

