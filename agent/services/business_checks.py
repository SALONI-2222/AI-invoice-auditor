"""Invoice vs ERP master data. PURE comparisons: no network, no database.

The ERP records were already fetched by the fetch_erp node (services/erp_fetcher.py)
and arrive here as the `erp` context. Tolerances come from rules.yaml:
    price_difference_percent  (unit price vs PO, default 5)
    quantity_difference_percent (qty vs PO, default 0 = exact)
    tax_difference_percent    (invoice tax vs GST from the SKU master, default 2)

Checks, one discrepancy per mismatched field:
  vendor   vendor_not_found, vendor_mismatch (invoice vs PO), vendor_name_mismatch
  PO       po_missing, po_not_found, currency_mismatch
  lines    item_not_on_po, quantity_mismatch, unit_price_mismatch
  SKU      sku_not_found
  tax      gst_mismatch (invoice tax vs sum of line totals x SKU gst_rate)
  service  erp_unavailable (mock-erp down -> manual review, never a crash)
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from services.discrepancy import make_issue, severity_for_deviation
from services.erp_client import id_candidates
from services.normalize import decimal_str, deviation_pct, names_match, to_decimal

CENT = Decimal("0.01")


def canon(code: str | None, width: int = 3) -> str:
    """'sku001' and 'SKU-001' compare equal."""
    candidates = id_candidates(code or "", width)
    return candidates[-1].upper() if candidates else ""


def run_business_checks(header: dict, line_items: list[dict], erp: dict[str, Any], rules: dict) -> list[dict]:
    tol = rules.get("tolerances", {})
    price_tol = Decimal(str(tol.get("price_difference_percent", 5)))
    qty_tol = Decimal(str(tol.get("quantity_difference_percent", 0)))
    tax_tol = Decimal(str(tol.get("tax_difference_percent", 2)))
    abs_tol = Decimal(str(tol.get("arithmetic_abs_tolerance", "0.01")))
    issues: list[dict] = []

    if erp.get("unavailable"):
        issues.append(make_issue("business", "erp_unavailable", "po_number", "high",
                                 f"ERP service unavailable, business validation incomplete: {erp['unavailable']}"))

    _vendor_checks(header, erp, issues)
    _po_checks(header, line_items, erp, price_tol, qty_tol, issues)
    _sku_checks(line_items, erp, issues)
    _gst_check(header, line_items, erp, tax_tol, abs_tol, issues)
    return issues


# --------------------------------------------------------------------------- vendor
def _vendor_checks(header: dict, erp: dict, issues: list[dict]) -> None:
    vendor_id = erp.get("vendor_id")
    vendor = erp.get("vendor")
    if vendor_id and erp.get("fetched", {}).get("vendor") and vendor is None:
        issues.append(make_issue("business", "vendor_not_found", "vendor_id", "critical",
                                 f"Vendor '{vendor_id}' does not exist in the ERP vendor master",
                                 invoice_value=vendor_id))
        return
    if not vendor:
        return
    printed_name = header.get("vendor_name")
    erp_name = vendor.get("vendor_name")
    if printed_name and erp_name and not names_match(printed_name, erp_name):
        issues.append(make_issue("business", "vendor_name_mismatch", "vendor_name", "high",
                                 f"Invoice vendor name '{printed_name}' does not match ERP vendor "
                                 f"{vendor.get('vendor_id')} '{erp_name}'",
                                 invoice_value=printed_name, erp_value=erp_name))
    # Without a PO, the vendor master is the currency reference.
    currency = (header.get("currency") or "").upper()
    if not erp.get("po") and currency and vendor.get("currency") and vendor["currency"] != currency:
        issues.append(make_issue("business", "currency_mismatch", "currency", "high",
                                 f"Invoice currency {currency} differs from vendor {vendor.get('vendor_id')} "
                                 f"currency {vendor['currency']}",
                                 invoice_value=currency, erp_value=vendor["currency"]))


# --------------------------------------------------------------------------- purchase order
def _po_checks(header, line_items, erp, price_tol, qty_tol, issues) -> None:
    po_number = erp.get("po_number")
    po = erp.get("po")
    if not po_number:
        issues.append(make_issue("business", "po_missing", "po_number", "high",
                                 "Invoice has no PO number, so lines cannot be matched to an order"))
        return
    if po is None:
        if erp.get("fetched", {}).get("po"):
            issues.append(make_issue("business", "po_not_found", "po_number", "high",
                                     f"PO '{po_number}' was not found in the ERP", invoice_value=po_number))
        return

    # Vendor on the invoice vs vendor on the PO (skip when the vendor id was taken FROM the PO)
    invoice_vendor = (header.get("vendor_id") or "").strip().upper()
    if invoice_vendor and not erp.get("vendor_id_from_po") and po.get("vendor_id") \
            and canon(invoice_vendor) != canon(po["vendor_id"]):
        issues.append(make_issue("business", "vendor_mismatch", "vendor_id", "high",
                                 f"Invoice vendor {invoice_vendor} differs from {po_number} vendor {po['vendor_id']}",
                                 invoice_value=invoice_vendor, erp_value=po["vendor_id"]))

    currency = (header.get("currency") or "").upper()
    if currency and po.get("currency") and po["currency"] != currency:
        issues.append(make_issue("business", "currency_mismatch", "currency", "high",
                                 f"Invoice currency {currency} differs from {po_number} currency {po['currency']}",
                                 invoice_value=currency, erp_value=po["currency"]))

    po_lines = {canon(ln["item_code"]): ln for ln in po.get("lines", []) if ln.get("item_code")}
    for line in line_items:
        n = line.get("line_number")
        code = canon(line.get("item_code"))
        if not code:
            continue  # reported as a missing field by the data validation agent
        po_line = po_lines.get(code)
        if po_line is None:
            issues.append(make_issue("business", "item_not_on_po", "item_code", "high",
                                     f"Line {n}: item {code} is not on {po_number} "
                                     f"(PO items: {', '.join(sorted(po_lines)) or 'none'})",
                                     line_number=n, invoice_value=code))
            continue

        inv_qty, erp_qty = to_decimal(line.get("qty")), to_decimal(po_line.get("qty"))
        if inv_qty is not None and erp_qty is not None:
            dev = deviation_pct(inv_qty, erp_qty)
            if dev > qty_tol:
                issues.append(make_issue("business", "quantity_mismatch", "qty", severity_for_deviation(dev, qty_tol),
                                         f"Line {n} ({code}): invoiced qty {inv_qty} vs {po_number} qty {erp_qty}",
                                         line_number=n, invoice_value=inv_qty, erp_value=erp_qty, deviation_pct=dev))

        inv_price, erp_price = to_decimal(line.get("unit_price")), to_decimal(po_line.get("unit_price"))
        if inv_price is not None and erp_price is not None:
            dev = deviation_pct(inv_price, erp_price)
            if dev > price_tol:
                issues.append(make_issue("business", "unit_price_mismatch", "unit_price",
                                         severity_for_deviation(dev, price_tol),
                                         f"Line {n} ({code}): unit price {inv_price} vs {po_number} price {erp_price} "
                                         f"({decimal_str(dev)}% > {decimal_str(price_tol)}% tolerance)",
                                         line_number=n, invoice_value=inv_price, erp_value=erp_price,
                                         deviation_pct=dev))

        line_currency = (po_line.get("currency") or "").upper()
        if line_currency and currency and line_currency != currency and line_currency != po.get("currency"):
            issues.append(make_issue("business", "currency_mismatch", "currency", "high",
                                     f"Line {n} ({code}): PO line currency {line_currency} vs invoice {currency}",
                                     line_number=n, invoice_value=currency, erp_value=line_currency))


# --------------------------------------------------------------------------- SKU master
def _sku_checks(line_items, erp, issues) -> None:
    skus = erp.get("skus", {})
    for line in line_items:
        code = (line.get("item_code") or "").strip().upper()
        if code and code in skus and skus[code] is None:
            n = line.get("line_number")
            issues.append(make_issue("business", "sku_not_found", "item_code", "high",
                                     f"Line {n}: SKU {code} does not exist in the ERP SKU master",
                                     line_number=n, invoice_value=code))


# --------------------------------------------------------------------------- GST from the SKU master
def _gst_check(header, line_items, erp, tax_tol, abs_tol, issues) -> None:
    """Invoice tax must equal sum(line total x SKU gst_rate) within tax_difference_percent."""
    invoice_tax = to_decimal(header.get("tax_amount"))
    if invoice_tax is None or not line_items:
        return
    skus = erp.get("skus", {})
    expected, rates = Decimal("0"), set()
    for line in line_items:
        sku = skus.get((line.get("item_code") or "").strip().upper())
        rate = to_decimal(sku.get("gst_rate")) if sku else None
        total = to_decimal(line.get("total"))
        if total is None:
            qty, price = to_decimal(line.get("qty")), to_decimal(line.get("unit_price"))
            total = qty * price if qty is not None and price is not None else None
        if rate is None or total is None:
            return  # cannot compute reliably; missing data is reported elsewhere
        expected += total * rate / 100
        rates.add(rate)
    expected = expected.quantize(CENT, rounding=ROUND_HALF_UP)
    dev = deviation_pct(invoice_tax, expected)
    if dev > tax_tol and abs(invoice_tax - expected) > abs_tol:
        printed = header.get("tax_rate_percent")
        rate_text = ", ".join(f"{decimal_str(r)}%" for r in sorted(rates))  # 10 -> "10%", never "1E+1%"
        issues.append(make_issue("business", "gst_mismatch", "tax_amount", "high",
                                 f"Invoice tax {invoice_tax}{f' (printed {printed}%)' if printed else ''} vs "
                                 f"{expected} expected from ERP GST rate {rate_text} "
                                 f"({decimal_str(dev)}% > {decimal_str(tax_tol)}% tolerance)",
                                 invoice_value=invoice_tax, erp_value=expected, deviation_pct=dev))
