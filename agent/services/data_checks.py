"""Invoice-internal checks: completeness, types, currency and arithmetic.

Pure functions (no I/O) so they are easy to unit-test. Arithmetic is done
deterministically with Decimal on purpose: an LLM is used to READ the invoice,
never to add numbers up.
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from services.discrepancy import make_issue
from services.normalize import deviation_pct, to_date, to_decimal

CENT = Decimal("0.01")
NUMERIC_TYPES = {"float", "decimal", "number", "int"}


def _missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def run_data_checks(header: dict, line_items: list[dict], extras: dict, rules: dict) -> list[dict]:
    issues: list[dict] = []
    required = rules.get("required_fields", {})
    types = rules.get("data_types", {})
    accepted = {c.upper() for c in rules.get("accepted_currencies", [])}
    tolerances = rules.get("tolerances", {})
    abs_tol = Decimal(str(tolerances.get("arithmetic_abs_tolerance", "0.01")))
    tax_tol = Decimal(str(tolerances.get("tax_difference_percent", 2)))

    # 1. completeness of header fields
    for field in required.get("header", []):
        if field == "currency" and _missing(header.get("currency")) and extras.get("currency_raw"):
            continue  # present but unrecognised; reported as invalid_currency below
        if _missing(header.get(field)):
            issues.append(
                make_issue("data", "missing_field", field, "medium", f"Required field '{field}' is missing")
            )

    # 2. data types
    for field, expected in types.items():
        value = header.get(field)
        if _missing(value):
            continue
        if expected == "date" and to_date(value) is None:
            issues.append(make_issue("data", "invalid_type", field, "medium",
                                     f"'{value}' is not a valid date", invoice_value=value))
        if expected in NUMERIC_TYPES and to_decimal(value) is None:
            issues.append(make_issue("data", "invalid_type", field, "medium",
                                     f"'{value}' is not a number", invoice_value=value))

    # 3. currency
    currency = (header.get("currency") or "").upper()
    raw_currency = extras.get("currency_raw")
    if (currency and currency not in accepted) or (not currency and raw_currency):
        shown = currency or raw_currency
        issues.append(make_issue("data", "invalid_currency", "currency", "critical",
                                 f"Currency '{shown}' is not in the accepted list {sorted(accepted)}",
                                 invoice_value=shown))

    # 4. line items: completeness and qty x unit_price = line total
    if not line_items:
        issues.append(make_issue("data", "missing_field", "line_items", "medium", "No line items were found"))
    line_sum = Decimal("0")
    line_sum_complete = bool(line_items)
    for line in line_items:
        n = line.get("line_number")
        for field in required.get("line_item", []):
            if _missing(line.get(field)):
                issues.append(make_issue("data", "missing_field", field, "medium",
                                         f"Line {n}: required field '{field}' is missing", line_number=n))
        qty, price, total = (to_decimal(line.get(k)) for k in ("qty", "unit_price", "total"))
        if total is None:
            line_sum_complete = False
        else:
            line_sum += total
        if qty is not None and price is not None and total is not None:
            expected = (qty * price).quantize(CENT, rounding=ROUND_HALF_UP)
            if abs(expected - total) > abs_tol:
                issues.append(make_issue("data", "line_total_mismatch", "total", "high",
                                         f"Line {n}: {qty} x {price} = {expected}, invoice says {total}",
                                         line_number=n, invoice_value=total, erp_value=expected,
                                         deviation_pct=deviation_pct(total, expected)))

    # 5. invoice totals
    subtotal = to_decimal(header.get("subtotal"))
    tax = to_decimal(header.get("tax_amount"))
    total = to_decimal(header.get("total_amount"))
    sum_tol = abs_tol * max(1, len(line_items))
    if line_sum_complete:
        if subtotal is not None and abs(line_sum - subtotal) > sum_tol:
            issues.append(make_issue("data", "subtotal_mismatch", "subtotal", "high",
                                     f"Line totals add up to {line_sum}, subtotal says {subtotal}",
                                     invoice_value=subtotal, erp_value=line_sum,
                                     deviation_pct=deviation_pct(subtotal, line_sum)))
        elif subtotal is None and total is not None:
            expected_total = line_sum + (tax or Decimal("0"))
            if abs(expected_total - total) > sum_tol:
                issues.append(make_issue("data", "invoice_total_mismatch", "total_amount", "high",
                                         f"Lines + tax = {expected_total}, invoice total says {total}",
                                         invoice_value=total, erp_value=expected_total,
                                         deviation_pct=deviation_pct(total, expected_total)))
    if subtotal is not None and total is not None:
        expected_total = subtotal + (tax or Decimal("0"))
        if abs(expected_total - total) > abs_tol:
            issues.append(make_issue("data", "invoice_total_mismatch", "total_amount", "high",
                                     f"Subtotal + tax = {expected_total}, invoice total says {total}",
                                     invoice_value=total, erp_value=expected_total,
                                     deviation_pct=deviation_pct(total, expected_total)))

    # 6. tax calculation (only when the rate is printed)
    rate = to_decimal(header.get("tax_rate_percent"))
    base = subtotal if subtotal is not None else (line_sum if line_sum_complete else None)
    if rate is not None and tax is not None and base is not None:
        expected_tax = (base * rate / 100).quantize(CENT, rounding=ROUND_HALF_UP)
        dev = deviation_pct(tax, expected_tax)
        if dev > tax_tol and abs(tax - expected_tax) > abs_tol:
            issues.append(make_issue("data", "tax_mismatch", "tax_amount", "high",
                                     f"{rate}% of {base} = {expected_tax}, invoice tax says {tax}",
                                     invoice_value=tax, erp_value=expected_tax, deviation_pct=dev))
    return issues
