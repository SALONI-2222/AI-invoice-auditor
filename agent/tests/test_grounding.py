"""Ids the model returns must be printed on the invoice (seen with qwen2.5:7b on a Mac: it copied the prompt's
example "VEND-001" for invoices that print only the vendor's name)."""
from services.business_checks import run_business_checks
from services.erp_fetcher import fetch_erp_context
from services.grounding import drop_unprinted_ids, is_printed

# INV_ES_002.docx after translation: vendor NAME only, no vendor code
ES_TEXT = """INVOICE
Invoice Number: INV-ES-002
Invoice Date: 2026-09-20
Vendor Name: Transportes Iberia SA
PO Number: PO-1003
Currency: EUR
Item  Description  Qty  Unit Price  Total
SKU-201  Cardboard boxes  100  2,50  250,00
SKU-202  Adhesive labels  300  0,30  90,00
Subtotal: 340,00   VAT 10%: 34,00   Total Amount: 374,00 EUR"""

# what the local model returned
MODEL_HEADER = {"invoice_no": "INV-ES-002", "vendor_id": "VEND-001", "vendor_name": "Transportes Iberia SA",
                "po_number": "PO-1003", "currency": "EUR", "subtotal": "340.00", "tax_amount": "34.00",
                "tax_rate_percent": "10", "total_amount": "374.00"}
MODEL_LINES = [{"line_number": 1, "item_code": "SKU-201", "description": "Cardboard boxes", "qty": "100",
                "unit_price": "2.50", "total": "250.00"},
               {"line_number": 2, "item_code": "SKU-202", "description": "Adhesive labels", "qty": "300",
                "unit_price": "0.30", "total": "90.00"}]


def vendor_codes(issues):
    return sorted(i["code"] for i in issues if i["code"].startswith("vendor"))


def test_is_printed_ignores_case_spaces_and_dashes():
    assert is_printed("VEND-004", "Lieferanten-ID: VEND 004")
    assert is_printed("po-1003", "PO Number: PO-1003")
    assert is_printed("SKU-201", None, "SKU-201 Cardboard boxes")  # second text (translation) counts too
    assert not is_printed("VEND-001", ES_TEXT)
    assert not is_printed("", ES_TEXT) and not is_printed(None, ES_TEXT)


def test_made_up_vendor_id_is_dropped_and_real_ids_are_kept():
    header, lines = dict(MODEL_HEADER), [dict(x) for x in MODEL_LINES]
    warnings = drop_unprinted_ids(header, lines, ES_TEXT)
    assert header["vendor_id"] is None
    assert (header["invoice_no"], header["po_number"]) == ("INV-ES-002", "PO-1003")
    assert [x["item_code"] for x in lines] == ["SKU-201", "SKU-202"]
    assert warnings == ["vendor_id 'VEND-001' from the model is not printed on the invoice; ignored"]


def test_made_up_item_code_is_dropped():
    lines = [dict(MODEL_LINES[0], item_code="SKU-999")]
    warnings = drop_unprinted_ids({}, lines, ES_TEXT)
    assert lines[0]["item_code"] is None and "SKU-999" in warnings[0]


def test_mac_case_vendor_comes_from_the_po_after_the_fix(erp, rules):
    # Before: the made-up VEND-001 points at Global Logistics Ltd, so the invoice is checked against the wrong vendor.
    before = run_business_checks(MODEL_HEADER, MODEL_LINES, fetch_erp_context(MODEL_HEADER, MODEL_LINES), rules)
    assert vendor_codes(before) == ["vendor_mismatch", "vendor_name_mismatch"]

    # After: the id is dropped, the vendor is taken from PO-1003 (VEND-003, Transportes Iberia SA) and matches.
    header, lines = dict(MODEL_HEADER), [dict(x) for x in MODEL_LINES]
    drop_unprinted_ids(header, lines, ES_TEXT)
    ctx = fetch_erp_context(header, lines)
    assert ctx["vendor_id"] == ctx["vendor_id_from_po"] == "VEND-003"
    assert vendor_codes(run_business_checks(header, lines, ctx, rules)) == []


def test_parse_node_drops_the_made_up_id_and_records_a_warning(monkeypatch):
    from database import audit_repo
    from nodes import parse_fields

    saved = {}
    model_output = {**MODEL_HEADER, "line_items": [
        {k: v for k, v in x.items() if k != "line_number"} for x in MODEL_LINES]}
    monkeypatch.setattr(parse_fields, "complete_json", lambda *a, **k: model_output)
    monkeypatch.setattr(audit_repo, "save_parsed_fields",
                        lambda invoice_id, header, lines, extras: saved.update(header=header, extras=extras))
    out = parse_fields.parse_fields_node({"invoice_id": "x", "file_name": "INV_ES_002.docx",
                                          "raw_text": ES_TEXT, "translated_text": ES_TEXT, "warnings": []})
    assert "error" not in out
    assert out["invoice"]["vendor_id"] is None and saved["header"]["vendor_id"] is None
    assert saved["extras"]["ids_dropped"] == ["vendor_id 'VEND-001' from the model is not printed on the invoice; ignored"]
    assert any("VEND-001" in w for w in out["warnings"])
