"""Small display helpers shared by the pages: plain-English labels and coloured badges."""
from __future__ import annotations

from decimal import Decimal
from typing import Any

import streamlit as st

OUTCOME = {  # internal value -> (label for auditors, badge colour)
    "approve": ("Approved", "green"),
    "review": ("Needs review", "orange"),
    "reject": ("Rejected", "red"),
    "failed": ("Processing failed", "red"),
    "processing": ("In progress", "gray"),
}
SEVERITY = {"critical": ("Critical", "red"), "high": ("High", "orange"), "medium": ("Medium", "blue"),
            "low": ("Low", "gray")}

# Fields an auditor can correct: (field name in the agent, label, applies to a line?)
CORRECTABLE_FIELDS = [
    ("invoice_no", "Invoice number", False),
    ("invoice_date", "Invoice date", False),
    ("vendor_id", "Vendor ID", False),
    ("vendor_name", "Vendor name", False),
    ("po_number", "PO number", False),
    ("currency", "Currency", False),
    ("subtotal", "Subtotal", False),
    ("tax_amount", "Tax amount", False),
    ("tax_rate_percent", "Tax rate %", False),
    ("total_amount", "Total amount", False),
    ("item_code", "Line: item code", True),
    ("description", "Line: description", True),
    ("qty", "Line: quantity", True),
    ("unit_price", "Line: unit price", True),
    ("total", "Line: line total", True),
]
HEADER_COLUMN = {"invoice_no": "invoice_number", "invoice_date": "invoice_date", "vendor_id": "vendor_id",
                 "vendor_name": "vendor_name", "po_number": "po_number", "currency": "currency",
                 "subtotal": "subtotal_amount", "tax_amount": "tax_amount", "tax_rate_percent": "tax_rate_percent",
                 "total_amount": "total_amount"}
LINE_COLUMN = {"item_code": "item_code", "description": "description", "qty": "quantity",
               "unit_price": "unit_price", "total": "line_total"}


def outcome_of(row: dict) -> str:
    if row.get("processing_status") == "failed":
        return "failed"
    return row.get("recommendation") or "processing"


def outcome_label(row: dict) -> str:
    return OUTCOME[outcome_of(row)][0]


def outcome_badge(outcome: str) -> None:
    label, color = OUTCOME.get(outcome, (outcome, "gray"))
    st.badge(label, color=color)


def text(value: Any) -> str:
    """Plain value for quantities, rates and other fields: Decimal('40.000') -> '40', None -> '—'."""
    if value is None or value == "":
        return "—"
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    return str(value)


def amount(value: Any) -> str:
    """Money without currency: 2 decimals with thousands separators ('1,848.00'), more only if needed."""
    if value is None or value == "":
        return "—"
    number = Decimal(str(value))
    if number.normalize().as_tuple().exponent < -2:
        return format(number.normalize(), "f")  # e.g. a 4-decimal unit price
    return f"{number:,.2f}"


def money(amount: Any, currency: str | None) -> str:
    if amount is None:
        return "—"
    return f"{Decimal(str(amount)):,.2f} {(currency or '').strip()}".strip()


def confidence(value: Any) -> str:
    return "—" if value is None else f"{float(value) * 100:.0f}%"
