"""Exact VAT verification for this receipt format, separate from OCR geometry."""
from decimal import Decimal, ROUND_HALF_UP, localcontext
import re

CENT = Decimal(".01")
# Inclusive application tolerance, applied before display rounding.
VAT_TOLERANCE = Decimal("0.99")


def amount(value):
    if value is None:
        return None
    with localcontext() as context:
        context.prec = 60
        return format(value.quantize(CENT,rounding=ROUND_HALF_UP),".2f")


def verify_vat(rows,taxable_base,actual_tax,parse_number,default_rate="16"):
    taxes = [row for row in rows if row["kind"]=="tax"]
    result = dict(status="not_applicable",taxable_base=amount(taxable_base),actual_tax=amount(actual_tax),
                  expected_tax=None,difference=None,rate_percent=None,rate_source=None,rows=[row["row_id"] for row in taxes])
    if not taxes:
        return result
    # The photographed label is OCR evidence, not configuration: the printed
    # percentage can itself be misread. Numeric recovery verifies against the
    # configured application rate instead.
    rate = parse_number(default_rate)
    if rate is None or rate > 100:
        result.update(status="invalid_rate",reason="Недействительная ставка НДС в конфигурации")
        return result
    result.update(rate_percent=format(rate,"f"),rate_source="env_file")
    if any(row.get("invalid_fields") for row in rows if row["kind"] in {"product","service","tax"}):
        result.update(status="incomplete",reason="Не все количества и цены прочитаны для проверки НДС")
        return result
    with localcontext() as context:
        context.prec = 60
        unrounded = taxable_base*rate/100
        difference = actual_tax - unrounded
        within_tolerance = abs(difference) <= VAT_TOLERANCE
    result.update(status="match" if within_tolerance else "mismatch",expected_tax=amount(unrounded),difference=amount(difference),
                  tolerance=amount(VAT_TOLERANCE),within_tolerance=within_tolerance,
                  unrounded_tax=format(unrounded,"f"),rounding_quantum=format(CENT,"f"))
    if difference:
        if within_tolerance:
            result["reason"] = (f"НДС по строкам {amount(actual_tax)}, ожидается {amount(unrounded)} "
                                f"при ставке {rate}%, разница {amount(difference)} ₸ в пределах допуска {amount(VAT_TOLERANCE)} ₸")
        else:
            result["reason"] = f"НДС по строкам {amount(actual_tax)}, ожидается {amount(unrounded)} при ставке {rate}%"
    return result
