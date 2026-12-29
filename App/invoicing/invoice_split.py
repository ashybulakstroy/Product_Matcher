"""Allocate unfilled receipt lines to stock cards in a single unit."""
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
import re

from .name_fallback import suggestions
from .product_terms import is_service_name
from .catalog_1c import catalog_item, sufficient_stock
from .invoice_identity import product_keys

CENT = Decimal("0.01")


def _options(query, index):
    ranked = suggestions(query, index, analog_only=True)
    # Compound names such as «маркер-краска» can lack a dictionary type.
    if ranked and re.match(r"маркер\b", query, re.I):
        seen = {x["id"] for x in ranked}
        for card in index["items"]:
            if card["id"] in seen or not re.search(r"\bмаркер-краска\b", card["name"], re.I):
                continue
            black = all("черн" in s.casefold().replace("ё", "е") for s in (query, card["name"]))
            ranked.append(dict(card, score=70 if black else 45))
        ranked.sort(key=lambda x: -x["score"])
    return ranked


def _plan(row, index, used, occupied=None):
    required = Decimal(row["quantity"])
    groups = defaultdict(list)
    seen = set()
    for option in _options(row["source_name"], index):
        key = option.get("id")
        if not key or key in seen:
            continue
        seen.add(key)
        card = catalog_item(key)
        if not card or card.get("service") or not card.get("unit") or used[key]:
            continue
        if occupied and product_keys(card) & occupied:
            continue
        unit = card["unit"].strip().casefold().rstrip(".")
        if not sufficient_stock(card, used[key] + Decimal("0.001")):
            continue
        free = Decimal(str(card["stock_quantity"])) - used[key]
        if unit in {"шт", "компл", "уп", "пара", "набор"}:
            if required != int(required):
                continue
            free = Decimal(int(free))
        if free > 0:
            groups[unit].append((card, free))
    for options in groups.values():
        left, plan = required, []
        taken = set()
        for card, free in options:
            if product_keys(card) & taken:
                continue
            taken.update(product_keys(card))
            take = min(left, free)
            plan.append((card, take))
            left -= take
            if not left:
                if len(plan) > 1:
                    return plan, ""
                break
    totals = [f"{sum(q for _, q in group):f} {u}" for u, group in groups.items()]
    return [], ("Доступно отдельно " + ", ".join(totals) if totals else "Нет подходящих остатков")


def _parts(row, plan):
    total = Decimal(row["quantity"])
    amounts = {k: Decimal(row[k]) for k in ("source_amount", "amount")}
    allocated = Counter()
    cumulative = Decimal(0)
    parts = []
    for number, (card, quantity) in enumerate(plan, 1):
        cumulative += quantity
        part = dict(row, row_id=f"{row['row_id']}.{number}", split_parent=row["row_id"],
                    quantity=str(quantity), source_quantity=str(quantity), match_status="suggested",
                    documentary_analog=True, suggestion_method="split_analog",
                    catalog_id=card["id"], name=card["name"], unit=card["unit"],
                    code=card.get("code"), uuid=card.get("uuid"))
        for key, amount in amounts.items():
            running = (amount * cumulative / total).quantize(CENT, rounding=ROUND_HALF_UP)
            value = running - allocated[key]
            if value <= 0:
                return []
            part[key] = str(value)
            allocated[key] = running
        part["price"] = str((Decimal(part["amount"]) / quantity).quantize(Decimal("1e-12"), rounding=ROUND_HALF_UP))
        parts.append(part)
    return parts


def split_empty(result, index, selections, sources):
    used = Counter()
    occupied = set()
    for row in result["items"]:
        if row.get("name"):
            occupied.update(product_keys(row))
        if row.get("catalog_id") and row.get("name"):
            used[row["catalog_id"]] += Decimal(row["quantity"])
    output, notes = [], {}
    for row in result["items"]:
        key = row["row_id"]
        if (row.get("name") or key in selections or row.get("service") or is_service_name(row["source_name"])
                or sources[row["source_index"]].get("line_kind") == "service"
                or Decimal(row["quantity"]) <= 0 or index.get("stock_source") != "json"):
            output.append(row)
            continue
        plan, reason = _plan(row, index, used, occupied)
        parts = _parts(row, plan)
        if not parts:
            notes[key] = reason or "Не удалось распределить сумму"
            output.append(row)
            continue
        for card, quantity in plan:
            used[card["id"]] += quantity
            occupied.update(product_keys(card))
        output.extend(parts)
        result["warnings"].append(f"Строка {key}. Проверьте дробление на {len(parts)} позиций 1С.")
    missing = {r["source_name"] for r in output if not r.get("name")}
    resolved = {f"Выберите номенклатуру 1С: {r['source_name']}" for r in output
                if "split_parent" in r and r["source_name"] not in missing}
    result["warnings"] = [w for w in result["warnings"] if w not in resolved]
    result["items"] = output
    result["split_notes"] = notes
