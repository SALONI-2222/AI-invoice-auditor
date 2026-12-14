"""Business validation against the team's ERP data (VEND-xxx, SKU-xxx, PO-1xxx)."""
import httpx

from services import erp_client
from services.business_checks import run_business_checks
from services.erp_fetcher import fetch_erp_context

# PO-1001 / VEND-001 / USD: SKU-001 50 x 12, SKU-002 120 x 3, SKU-003 30 x 15, GST 10% on every SKU
HEADER = {"invoice_no": "INV-1", "vendor_id": "VEND-001", "vendor_name": "Global Logistics Ltd",
          "po_number": "PO-1001", "currency": "USD", "tax_amount": "141.00"}


def line(n, code, qty, price, total=None):
    return {"line_number": n, "item_code": code, "qty": qty, "unit_price": price, "total": total}


GOOD_LINES = [line(1, "SKU-001", "50", "12.00", "600.00"), line(2, "SKU-002", "120", "3.00", "360.00"),
              line(3, "SKU-003", "30", "15.00", "450.00")]


def check(header, lines, rules):
    return run_business_checks(header, lines, fetch_erp_context(header, lines), rules)


def codes(issues):
    return sorted(i["code"] for i in issues)


def test_invoice_matching_po_vendor_and_gst_is_clean(erp, rules):
    assert check(HEADER, GOOD_LINES, rules) == []


def test_partial_invoice_of_po_lines_is_fine(erp, rules):
    assert check({**HEADER, "tax_amount": "60.00"}, GOOD_LINES[:1], rules) == []


def test_price_within_five_percent_is_fine(erp, rules):
    lines = [line(1, "SKU-001", "50", "12.50", "625.00")]  # +4.2%
    assert check({**HEADER, "tax_amount": "62.50"}, lines, rules) == []


def test_price_and_quantity_beyond_tolerance(erp, rules):
    lines = [line(1, "SKU-001", "55", "12.00", "660.00"), line(2, "SKU-002", "120", "3.60", "432.00")]
    issues = check({**HEADER, "tax_amount": "109.20"}, lines, rules)
    assert codes(issues) == ["quantity_mismatch", "unit_price_mismatch"]
    price = next(i for i in issues if i["code"] == "unit_price_mismatch")
    assert (price["invoice_value"], price["erp_value"], price["deviation_pct"]) == ("3.60", "3.00", "20")


def test_gst_mismatch_against_sku_master(erp, rules):
    issues = check({**HEADER, "tax_amount": "253.80", "tax_rate_percent": "18"}, GOOD_LINES, rules)  # 18% not 10%
    assert codes(issues) == ["gst_mismatch"]
    assert (issues[0]["invoice_value"], issues[0]["erp_value"]) == ("253.80", "141.00")
    assert "ERP GST rate 10%" in issues[0]["message"] and "E+" not in issues[0]["message"]  # not "1E+1%"


def test_gst_within_two_percent_is_fine(erp, rules):
    assert check({**HEADER, "tax_amount": "143.00"}, GOOD_LINES, rules) == []  # 1.4% off


def test_unknown_vendor_po_and_sku(erp, rules):
    header = {**HEADER, "vendor_id": "VEND-999", "po_number": "PO-9999", "tax_amount": None}
    issues = check(header, [line(1, "SKU-999", "1", "1", "1")], rules)
    assert codes(issues) == ["po_not_found", "sku_not_found", "vendor_not_found"]


def test_item_not_on_po_and_currency(erp, rules):
    issues = check({**HEADER, "currency": "EUR", "tax_amount": None}, [line(1, "SKU-301", "1", "25", "25")], rules)
    assert codes(issues) == ["currency_mismatch", "item_not_on_po"]


def test_vendor_on_invoice_differs_from_po(erp, rules):
    header = {**HEADER, "vendor_id": "VEND-002", "vendor_name": "BlueOcean Trading"}
    assert codes(check(header, GOOD_LINES, rules)) == ["vendor_mismatch"]


def test_vendor_id_taken_from_po_when_not_printed(erp, rules):
    header = {**HEADER, "vendor_id": None}
    ctx = fetch_erp_context(header, GOOD_LINES)
    assert ctx["vendor_id_from_po"] == "VEND-001" and ctx["vendor"]["vendor_name"] == "Global Logistics Ltd"
    assert run_business_checks(header, GOOD_LINES, ctx, rules) == []


def test_vendor_name_must_match_erp(erp, rules):
    header = {**HEADER, "vendor_id": None, "vendor_name": "Shady Freight Co"}
    assert codes(check(header, GOOD_LINES, rules)) == ["vendor_name_mismatch"]


def test_loosely_printed_ids_still_match(erp, rules):
    header = {**HEADER, "po_number": "PO 1001", "vendor_id": "vend001"}
    lines = [line(1, "SKU001", "50", "12.00", "600.00")]
    assert check({**header, "tax_amount": "60.00"}, lines, rules) == []


def test_no_po_uses_vendor_currency(erp, rules):
    issues = check({**HEADER, "po_number": None, "currency": "EUR", "tax_amount": None}, GOOD_LINES, rules)
    assert codes(issues) == ["currency_mismatch", "po_missing"]


def test_erp_down_means_review_not_crash(rules):
    erp_client.set_client(httpx.Client(base_url="http://127.0.0.1:1", timeout=0.5))
    try:
        issues = check(HEADER, GOOD_LINES, rules)
    finally:
        erp_client.set_client(None)
    assert codes(issues) == ["erp_unavailable"]
