"""Editable receipt values, immutable OCR evidence, and exact money arithmetic."""
from __future__ import annotations

import copy
import csv
import json
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP, localcontext

from App.ocr.receipt_math import verify_vat
from App.ocr.receipt_rounding import validate_total_rounding
from App.ocr.numeric_settings import load_numeric_settings

PAYABLE = {"product", "service", "tax"}
CENT = Decimal(".01")


def parse_number(value):
    if value is None or isinstance(value, (bool, list, dict)):
        return None
    text = re.sub(r"\s+", "", str(value)).strip()
    text = re.sub(r"(?:KZT|ТГ|ТЕНГЕ|[TТ₸])$", "", text, flags=re.IGNORECASE)
    if not text or len(text) > 40 or not re.fullmatch(r"\d+(?:[.,]\d+)*", text):
        return None
    if "." in text and "," in text:
        decimal_separator = "." if text.rfind(".") > text.rfind(",") else ","
        text = text.replace("," if decimal_separator == "." else ".", "")
    text = text.replace(",", ".")
    if text.count(".") > 1:
        return None
    try:
        result = Decimal(text)
        return result if result.is_finite() and Decimal(0) <= result < Decimal("1e15") else None
    except InvalidOperation:
        return None


def money(value):
    with localcontext() as context:
        context.prec = 60
        return format(value.quantize(CENT, rounding=ROUND_HALF_UP), ".2f")


def _catalog_confirms_reading(cell, match, articles):
    """Check the original OCR before trusting an already corrected spelling."""
    from .receipt_lexicon import shape, signature, codes
    from .real40 import numeric_confusion
    from rapidfuzz.distance import Levenshtein
    raw = cell.get("real40_raw")
    best = match["best"]
    if (not raw or len(articles) > 1
            or match.get("source") == "manual_mapping" or cell.get("real40_fallback")):
        return False
    name = best["name"]
    if (match.get("gap") or 0) < 5:
        # The displayed text may already have been corrected by Real40.
        # Only an independent literal OCR match can override a small gap.
        from .ocr_catalog_eval import normalize_name
        def agrees(text):
            return (normalize_name(text)==normalize_name(name)
                    and signature(text)==signature(name) and codes(text)==codes(name))
        return (match.get("status")=="exact_name" and best["score"]==100
                and len(articles)==1 and not best.get("missing_query_numbers")
                and not any(c["score"]==100 for c in match.get("top_matches",[])[1:])
                and agrees(raw) and agrees(cell["text"])
                and (not cell.get("real40_secondary") or agrees(cell["real40_secondary"])))
    if raw == cell["text"] and match.get("status") in ("suggested", "exact_name"):
        from .receipt_lexicon import catalog_spelling
        if catalog_spelling(raw) == catalog_spelling(name):
            return True
    if match.get("status") == "exact_name" and cell["text"] == name:
        return (signature(raw) == signature(name) and codes(raw) == codes(name)
                and Levenshtein.normalized_similarity(shape(raw), shape(name)) >= .87)
    return (match.get("status") == "suggested" and raw == cell["text"]
            and best["score"] >= 95 and numeric_confusion(raw, name)
            and Levenshtein.distance(shape(raw), shape(name)) == 1)


_CONNECTION = re.compile(r"(?<!\w)([мmп])\s*/\s*([мmп])(?!\w)", re.I)


def _connection_choice(cell, match, threshold):
    """Resolve close plumbing variants only from an explicit printed connection."""
    from .receipt_lexicon import codes, signature
    raw = cell.get("real40_raw")
    if (not raw or cell.get("real40_fallback") or match.get("source")=="manual_mapping"
            or match.get("status")!="review" or (match.get("gap") or 0)>=5):
        return None
    def connection(text):
        pairs = _CONNECTION.findall(text.casefold().replace("m","м"))
        return pairs[0] if len(pairs)==1 else None

    observed = connection(raw)
    if not observed or not re.search(r"[Øø]\s*\d",raw):
        return None
    if cell.get("real40_secondary") and connection(cell["real40_secondary"])!=observed:
        return None
    near = [c for c in match.get("top_matches",[])
            if match["best"]["score"]-c["score"]<5]
    if len(near)<2 or len(near)>=5 or any(not connection(c["name"]) for c in near):
        return None
    choices = [c for c in near if connection(c["name"])==observed]
    if len(choices)!=1:
        return None
    candidate = choices[0]
    name = candidate["name"]
    if (candidate["score"]<max(90,threshold) or candidate.get("missing_query_numbers")
            or signature(raw)!=signature(name) or codes(raw)!=codes(name)
            or len({s.get("article") for s in candidate.get("sources",[]) if s.get("article")})!=1):
        return None
    # Keep the product, brand, size and handle description. Allow spelling
    # noise in a final parenthesized list of supplier names only.
    def core(text):
        return " ".join(_CONNECTION.sub("@",text).casefold().split())
    def main_text(text):
        return re.sub(r"\s*\([^()]*,[^()]*\)\s*$","",core(text))
    if main_text(raw)==main_text(name) and all(core(c["name"])==core(name) for c in near):
        return candidate
    return None


def _full_name_choice(cell, match, threshold):
    """Resolve a partial-search tie only when the complete OCR line agrees."""
    from .receipt_lexicon import signature, codes
    from .ocr_catalog_eval import normalize_name
    from rapidfuzz.fuzz import ratio

    raw = cell.get("real40_raw")
    best = match["best"]
    candidates = match.get("top_matches") or []
    if (not raw or cell.get("real40_fallback") or match.get("source")=="manual_mapping"
            or match.get("status")!="review" or (match.get("gap") or 0)>=5
            or best["score"]<threshold or best.get("missing_query_numbers")
            or len(candidates)<2 or candidates[0]!=best):
        return None
    name = best["name"]
    if (signature(raw)!=signature(name) or codes(raw)!=codes(name)
            or len({s["article"] for s in best.get("sources",[]) if s.get("article")})!=1):
        return None
    query, target = normalize_name(raw), normalize_name(name)
    if normalize_name(cell["text"])!=query or (cell.get("real40_secondary")
            and normalize_name(cell["real40_secondary"])!=query):
        return None
    # Keep the product and descriptive words intact. Permit OCR noise in
    # one interior word, never a number or a short code.
    left, right = query.split(), target.split()
    if len(left)!=len(right) or len(left)<3 or left[0]!=right[0] or left[-1]!=right[-1]:
        return None
    changes = [(a,b) for a,b in zip(left,right) if a!=b]
    if len(changes)>1:
        return None
    if changes:
        a,b = changes[0]
        if (min(len(a),len(b))<5 or not a.isalpha() or not b.isalpha()
                or a[:2]!=b[:2] or ratio(a,b)<60):
            return None
    score = ratio(query,target)
    runner = max(ratio(query,normalize_name(c["name"])) for c in candidates[1:])
    if score>=threshold and score-runner>=5:
        return best
    return None


def initialize_row(row, threshold=87):
    row.setdefault("name", row["cells"]["name"]["text"])
    row.setdefault("name_confirmed", False)
    row.setdefault("name_origin", "ocr")
    row.setdefault("article", "")
    row.setdefault("catalog_key", "")
    row.setdefault("match_review_reason", row.get("review_reason", ""))
    best = (row.get("match") or {}).get("best")
    if row["kind"] == "product" and best and not row.get("matching_applied"):
        cell=row['cells']['name']
        choice = _connection_choice(cell,row["match"],threshold)
        decision = "connection"
        if not choice:
            choice = _full_name_choice(cell,row["match"],threshold)
            decision = "full_name"
        if choice:
            best = choice
            row["match"] = dict(row["match"],best=best,status="suggested",decision=decision)
            row.update(similarity=best["score"],match_review_reason="")
            cell.update(text=best["name"],real40_review=False,real40_confirmation=decision,
                        real40_status="По справочнику",text_review_required=False,text_review_reasons=[])
            cell.pop("real40_suggestion",None)
        articles = sorted({source["article"] for source in best.get("sources", []) if source.get("article")})
        row["articles"] = articles
        accepted = best["score"] >= threshold
        if (accepted and (cell.get("real40_review") or cell["text"] != best["name"])
                and _catalog_confirms_reading(cell, row["match"], articles)):
            cell.update(text=best["name"], real40_review=False,
                        real40_confirmation="catalog", real40_status="По справочнику",
                        text_review_required=False, text_review_reasons=[])
            cell.pop("real40_suggestion", None)
        if cell.get('real40_review'):
            accepted=False
        if cell.get('real40_raw') and accepted:
            from .receipt_lexicon import signature,codes
            if signature(best['name'])!=signature(cell['text']) or codes(best['name'])!=codes(cell['text']):
                accepted=False
                cell['real40_review']=True
        learned = (row.get("match") or {}).get("source") == "manual_mapping"
        if not learned and row["match"].get("status") == "review" and row["match"].get("gap") == 0:
            accepted = False
        if accepted:
            row.update(name=best["name"], name_origin="manual_mapping" if learned else "catalog", catalog_key=best["normalized"],
                       article=best.get("article", "") if learned else articles[0] if len(articles) == 1 else "")
        row["needs_name_review"] = not accepted or (len(articles) > 1 and not learned)
        row["matching_applied"] = True
    row.setdefault("needs_name_review", row["kind"] == "product" and not best)
    return row


def update_receipt(receipt):
    receipt.setdefault("revision", 0)
    receipt.setdefault("audit_log", [])
    receipt.setdefault("finalized", False)
    receipt.setdefault("expected_total", receipt.get("total", ""))
    receipt.setdefault("expected_total_source", "ocr")
    if parse_number(receipt["expected_total"]) is None and receipt["expected_total_source"] != "user":
        # The OCR may have placed the printed total inside the last table band.
        # Reuse that evidence for comparison; never change the raw OCR fields or
        # derive an expected total by adding product prices.
        total_row = next((row for row in reversed(receipt["rows"])
                          if row.get("kind") == "total" and parse_number(row["cells"]["price"].get("text")) is not None), None)
        if total_row:
            receipt["expected_total"] = total_row["cells"]["price"]["text"]
            receipt["expected_total_source"] = "ocr_total_row"
            receipt["expected_total_ocr_row"] = total_row["row_id"]
    threshold = receipt.get("pass_similarity", 87)
    totals = {kind:Decimal(0) for kind in PAYABLE}
    missing = []
    for row in receipt["rows"]:
        initialize_row(row, threshold)
        row["line_total"] = None
        fields = []
        if row["kind"] in PAYABLE:
            quantity, price = parse_number(row["cells"]["quantity"]["text"]), parse_number(row["cells"]["price"]["text"])
            if quantity is None:
                fields.append("quantity")
            if price is None:
                fields.append("price")
            if fields:
                missing.append(dict(row=row["row_id"], fields=fields, name=row["name"]))
            else:
                with localcontext() as context:
                    context.prec = 60
                    line_total = (quantity*price).quantize(CENT, rounding=ROUND_HALF_UP)
                    row["line_total"] = money(line_total)
                    totals[row["kind"]] += line_total
        row["invalid_fields"] = fields
        name_pending = row["kind"] == "product" and row["needs_name_review"] and not row["name_confirmed"]
        row["needs_review"] = name_pending or bool(fields)
        reasons = []
        if name_pending:
            reasons.append(row.get("match_review_reason") or "Выберите или подтвердите название товара")
        if fields:
            reasons.append("Проверьте " + ", ".join("количество" if field == "quantity" else "цену" for field in fields))
        row["review_reason"] = "; ".join(reasons)
    with localcontext() as context:
        context.prec = 60
        computed = sum(totals.values())
    expected = parse_number(receipt["expected_total"])
    # Evaluate exact result first, then only two mathematically verified
    # whole-tenge rounding methods. No arbitrary <= 1 KZT tolerance.
    rounding = validate_total_rounding(
        [(row['row_id'], row['kind'], row['line_total'])
         for row in receipt['rows'] if row['kind'] in PAYABLE and row.get('line_total') is not None],
        expected, computed, missing=bool(missing),
    )
    status = rounding['status']
    settings = load_numeric_settings()
    receipt["vat_rate_percent"] = settings["vat_rate_percent"]
    receipt["vat_rate_source"] = settings["vat_rate_source"]
    vat = verify_vat(receipt["rows"],totals["product"]+totals["service"],totals["tax"],parse_number,
                     settings["vat_rate_percent"])
    vat["rate_source"] = settings["vat_rate_source"]
    for row in receipt["rows"]:
        if row["kind"]=="tax":
            row["vat_status"] = vat["status"]
            if vat["status"] in {"mismatch","invalid_rate"}:
                row["needs_review"] = True
                row["review_reason"] = "; ".join(filter(None,[row["review_reason"],vat.get("reason", "Проверьте НДС")]))
    validation_status = status if status!="match" or vat["status"] in {"match","not_applicable"} else "vat_mismatch"
    # The primary computed_total reflects an accepted printed rounding policy,
    # while exact_computed_total preserves the independent cent-accurate sum.
    accepted_total = (parse_number(rounding['accepted_total']) if status == 'match'
                      else None)
    display_total = accepted_total if accepted_total is not None else computed
    receipt["calculation"] = dict(status=status,validation_status=validation_status,vat=vat, products_subtotal=money(totals["product"]),
        services_subtotal=money(totals["service"]), tax_subtotal=money(totals["tax"]),
        computed_total=money(display_total), exact_computed_total=money(computed),
        expected_total=money(expected) if expected is not None else None,
        difference=money(display_total-expected) if expected is not None and not missing else None,
        exact_difference=rounding['exact_difference'],
        rounding_mode=rounding['mode'], rounding_adjustment=rounding['adjustment'],
        rounding=rounding,
        missing_rows=missing, missing_original_total=expected is None,
        rule="sum(quantity × price), including separate VAT rows; verified whole-tenge rounding only")
    receipt["product_count"] = sum(row["kind"] == "product" for row in receipt["rows"])
    receipt["review_count"] = sum(row["needs_review"] for row in receipt["rows"])
    receipt["can_finalize"] = (receipt["review_count"] == 0 and validation_status == "match"
                               and receipt.get("math_match") is True and not receipt.get("ocr_user_action_required"))
    if receipt["finalized"] and validation_status!="match":
        receipt["finalized"] = False
    return receipt


def apply_edit(receipt, payload, catalog_lookup):
    result = update_receipt(copy.deepcopy(receipt))
    if payload.get("revision") != result["revision"]:
        raise RuntimeError("Чек уже изменён в другом окне. Обновите данные и повторите правку.")
    changes = []
    if "expected_total" in payload:
        value = payload["expected_total"]
        if parse_number(value) is None:
            raise ValueError("Введите итог с фотографии числом.")
        changes.append(dict(field="expected_total", before=result["expected_total"], after=str(value)))
        result["expected_total"], result["expected_total_source"] = str(value), "user"
    if "row" in payload:
        row = next((row for row in result["rows"] if row["row_id"] == payload["row"]), None)
        if row is None:
            raise ValueError("Строка чека не найдена.")
        key = payload.get("catalog_key")
        if key:
            entry = catalog_lookup(key)
            if entry is None:
                raise ValueError("Товар отсутствует в текущем справочнике.")
            articles = sorted({source["article"] for source in entry["sources"] if source["article"]})
            article = str(payload.get("article", ""))
            if len(articles) > 1 and article not in articles:
                raise ValueError("Выберите артикул: у этого названия их несколько.")
            if article and articles and article not in articles:
                raise ValueError("Артикул не относится к выбранному товару.")
            changes.append(dict(row=row["row_id"], field="name", before=row["name"], after=entry["name"]))
            row.update(name=entry["name"], catalog_key=key, article=article or (articles[0] if articles else ""), name_origin="catalog_user", name_confirmed=False)
        elif "name" in payload:
            value = str(payload["name"]).strip()
            if not value or len(value) > 1000:
                raise ValueError("Введите название товара.")
            if value != row["name"]:
                changes.append(dict(row=row["row_id"], field="name", before=row["name"], after=value))
                row.update(name=value, catalog_key="", article="", name_origin="user", needs_name_review=True, name_confirmed=False)
        for field in ("quantity", "price"):
            if field in payload:
                value = str(payload[field]).strip()
                if parse_number(value) is None:
                    raise ValueError("Количество и цена должны быть неотрицательными числами.")
                if value != row["cells"][field]["text"]:
                    changes.append(dict(row=row["row_id"], field=field, before=row["cells"][field]["text"], after=value))
                    row["cells"][field].update(text=value, user_verified=True)
        if payload.get("confirm_name"):
            row["name_confirmed"] = True
            changes.append(dict(row=row["row_id"], field="name_confirmed", after=True))
    if any(change["field"] in ("quantity","price","expected_total") for change in changes):
        from .experiment_manual import apply_user_receipt
        result["total"] = result["expected_total"]
        checked = apply_user_receipt(receipt, result)
        for original, edited in zip(checked["rows"],result["rows"]):
            edited["cells"] = original["cells"]
        checked["rows"] = result["rows"]
        checked["expected_total"] = result["expected_total"]
        checked["expected_total_source"] = result["expected_total_source"]
        result=checked
    result["finalized"] = False
    result = update_receipt(result)
    if payload.get("finalize"):
        if not result["can_finalize"]:
            raise ValueError("Проверьте отмеченные строки и добейтесь совпадения итоговой суммы.")
        result["finalized"] = True
        result["finalized_at"] = datetime.now(timezone.utc).isoformat()
        changes.append(dict(field="finalized", after=True))
    result["revision"] += 1
    result["audit_log"].append(dict(at=datetime.now(timezone.utc).isoformat(), changes=changes))
    return result


def save_receipt(directory, receipt):
    target = "receipt_edited.json" if receipt.get("revision") else "receipt.json"
    temporary = directory / (target+".tmp")
    temporary.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(directory / target)
    with (directory / "receipt.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["№", "Тип", "Название чека", "Артикул", "Количество", "Цена", "Сумма", "Проверить", "Название OCR"])
        for row in receipt["rows"]:
            if row["kind"] == "total":
                continue
            writer.writerow([row["cells"].get("number", {}).get("text",""), row["kind"], row["name"], row["article"], row["cells"]["quantity"]["text"],
                             row["cells"]["price"]["text"], row["line_total"], row["review_reason"], row["cells"]["name"]["text"]])
