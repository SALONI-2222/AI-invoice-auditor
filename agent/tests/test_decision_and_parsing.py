from services.corrections import apply_corrections
from services.decision import decide
from services.field_mapper import normalize_extraction
from services.regex_parser import parse_with_regex


def issue(code, severity="high"):
    return {"code": code, "severity": severity, "field_name": "x"}


def test_decision_rules(rules):
    assert decide([], 1.0, rules)["recommendation"] == "approve"
    assert decide([], 0.90, rules)["recommendation"] == "review"  # below 0.95 auto-approve threshold
    assert decide([issue("unit_price_mismatch")], 1.0, rules)["recommendation"] == "review"
    assert decide([issue("missing_field", "medium")], 1.0, rules)["recommendation"] == "review"
    rejected = decide([issue("invalid_currency", "critical"), issue("missing_field")], 1.0, rules)
    assert (rejected["recommendation"], rejected["validation_status"]) == ("reject", "failed")
    assert decide([issue("vendor_not_found", "critical")], 1.0, rules)["recommendation"] == "reject"


TEXT = """ACME LTD - INVOICE
Invoice Number: INV-EN-001
Invoice Date: 15/09/2026
Vendor ID: VEND-001
PO Number: PO-1001
Currency: USD
SKU-001 Pallet wrap 10 5.00 50.00
SKU-002 | Industrial gloves | 2 | 1.200,00 | 2.400,00
Subtotal: 2,450.00
Tax 10%: 245.00
Total Amount: 2,695.00"""


def test_regex_fallback_and_mapping(rules):
    header, lines, extras = normalize_extraction(parse_with_regex(TEXT), rules)
    assert header["invoice_no"] == "INV-EN-001"
    assert header["invoice_date"] == "2026-09-15"
    assert header["currency"] == "USD"  # not "LTD" or "INV"
    assert (header["subtotal"], header["tax_amount"], header["tax_rate_percent"], header["total_amount"]) == \
        ("2450.00", "245.00", "10", "2695.00")
    assert [(l["item_code"], l["unit_price"], l["total"]) for l in lines] == \
        [("SKU-001", "5.00", "50.00"), ("SKU-002", "1200.00", "2400.00")]
    assert extras["parser"] == "regex_fallback"


def test_unknown_currency_kept_as_raw(rules):
    header, _, extras = normalize_extraction({"currency": "¥"}, rules)
    assert header["currency"] is None and extras["currency_raw"] == "¥"


def test_corrections_overlay_latest_wins(rules):
    header = {"total_amount": "319.00", "currency": "USD"}
    lines = [{"line_number": 1, "item_code": "A", "description": None, "qty": "1", "unit_price": "9", "total": "9"}]
    corrections = [
        {"field_name": "total_amount", "line_number": None, "corrected_value": "300", "corrected_by": "a"},
        {"field_name": "total_amount", "line_number": None, "corrected_value": "310,50", "corrected_by": "b"},
        {"field_name": "unit_price", "line_number": 1, "corrected_value": "10", "corrected_by": "a"},
    ]
    new_header, new_lines, applied = apply_corrections(header, lines, corrections, rules)
    assert new_header["total_amount"] == "310.50"
    assert new_lines[0]["unit_price"] == "10.00"
    assert header["total_amount"] == "319.00" and lines[0]["unit_price"] == "9"  # originals untouched
    assert len(applied) == 3
