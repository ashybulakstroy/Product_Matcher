from decimal import Decimal

import pytest

from App.ocr.receipt_math import verify_vat


@pytest.mark.parametrize("base,actual,expected,difference,status", [
    ("17360", "2777", "2777.60", "-0.60", "match"),
    ("17360", "2778", "2777.60", "0.40", "match"),
    ("100", "15.01", "16.00", "-0.99", "match"),
    ("100", "16.99", "16.00", "0.99", "match"),
    ("100", "15", "16.00", "-1.00", "mismatch"),
    ("100", "17", "16.00", "1.00", "mismatch"),
    ("100.01", "15.01", "16.00", "-0.99", "mismatch"),
])
def test_vat_before_display_rounding(base, actual, expected, difference, status):
    rows = [dict(kind="tax", row_id=6, cells={"quantity":{"text":actual}, "price":{"text":"1"}})]
    vat = verify_vat(rows, Decimal(base), Decimal(actual), Decimal)
    assert vat["status"] == status
    assert vat["within_tolerance"] == (status == "match")
    assert vat["expected_tax"] == expected
    assert vat["difference"] == difference
    assert vat["actual_tax"] == format(Decimal(actual), ".2f")
