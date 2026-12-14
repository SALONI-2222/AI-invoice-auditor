from services.data_checks import run_data_checks

GOOD_HEADER = {"invoice_no": "INV-1", "invoice_date": "2026-09-15", "vendor_id": "VEND-001", "currency": "USD",
               "subtotal": "290.00", "tax_amount": "29.00", "tax_rate_percent": "10", "total_amount": "319.00"}
GOOD_LINES = [
    {"line_number": 1, "item_code": "SKU-001", "description": "Wrap", "qty": "10", "unit_price": "5.00", "total": "50.00"},
    {"line_number": 2, "item_code": "SKU-002", "description": "Truck", "qty": "2", "unit_price": "120.00", "total": "240.00"},
]


def codes(issues):
    return sorted(i["code"] for i in issues)


def test_clean_invoice_has_no_issues(rules):
    assert run_data_checks(GOOD_HEADER, GOOD_LINES, {}, rules) == []


def test_missing_required_field(rules):
    header = {**GOOD_HEADER, "vendor_id": None}
    issues = run_data_checks(header, GOOD_LINES, {}, rules)
    assert codes(issues) == ["missing_field"]
    assert issues[0]["field_name"] == "vendor_id"


def test_line_total_mismatch(rules):
    lines = [GOOD_LINES[0], {**GOOD_LINES[1], "total": "250.00"}]
    header = {**GOOD_HEADER, "subtotal": "300.00", "tax_amount": "30.00", "total_amount": "330.00"}
    issues = run_data_checks(header, lines, {}, rules)
    assert codes(issues) == ["line_total_mismatch"]
    assert issues[0]["line_number"] == 2


def test_totals_and_tax_mismatch(rules):
    header = {**GOOD_HEADER, "tax_amount": "35.00", "total_amount": "400.00"}
    assert codes(run_data_checks(header, GOOD_LINES, {}, rules)) == ["invoice_total_mismatch", "tax_mismatch"]


def test_tax_within_two_percent_tolerance(rules):
    header = {**GOOD_HEADER, "tax_amount": "29.50", "total_amount": "319.50"}  # 1.7% off
    assert run_data_checks(header, GOOD_LINES, {}, rules) == []


def test_invalid_currency_is_critical(rules):
    issues = run_data_checks({**GOOD_HEADER, "currency": "JPY"}, GOOD_LINES, {}, rules)
    assert codes(issues) == ["invalid_currency"]
    assert issues[0]["severity"] == "critical"


def test_unrecognised_currency_symbol(rules):
    issues = run_data_checks({**GOOD_HEADER, "currency": None}, GOOD_LINES, {"currency_raw": "¥"}, rules)
    assert codes(issues) == ["invalid_currency"]


def test_invalid_types(rules):
    header = {**GOOD_HEADER, "invoice_date": "32/13/2026", "total_amount": "abc"}
    assert "invalid_type" in codes(run_data_checks(header, GOOD_LINES, {}, rules))
