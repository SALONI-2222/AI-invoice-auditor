"""All SQL against the erp schema. If your provided erp_schema.sql names tables or
columns differently, this is the only file to change (the response shapes stay the same).

Money and quantities are returned as strings ("12.0000" -> "12") so no precision
is lost in JSON; the agent converts them to Decimal.
"""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from app.db import fetch_all, fetch_one


def _clean(row: dict | None) -> dict[str, Any] | None:
    if row is None:
        return None
    out = {}
    for key, value in row.items():
        if isinstance(value, Decimal):
            value = format(value.normalize(), "f")
        elif isinstance(value, str):
            value = value.strip()
        elif hasattr(value, "isoformat"):
            value = value.isoformat()
        out[key] = value
    return out


def get_vendor(vendor_id: str) -> dict | None:
    return _clean(fetch_one(
        "SELECT vendor_id, vendor_name, country, currency FROM erp.vendors WHERE upper(vendor_id) = upper(%s)",
        (vendor_id,)))


def get_sku(item_code: str) -> dict | None:
    return _clean(fetch_one(
        "SELECT item_code, category, uom, gst_rate FROM erp.sku_master WHERE upper(item_code) = upper(%s)",
        (item_code,)))


def get_purchase_order(po_number: str) -> dict | None:
    header = _clean(fetch_one(
        "SELECT po_number, vendor_id, currency FROM erp.purchase_orders WHERE upper(po_number) = upper(%s)",
        (po_number,)))
    if header is None:
        return None
    lines = fetch_all(
        """SELECT line_number, item_code, description, qty, unit_price, currency
           FROM erp.po_line_items WHERE po_number = %s ORDER BY line_number""",
        (header["po_number"],))
    header["line_items"] = [_clean(line) for line in lines]
    return header


def list_purchase_orders() -> list[dict]:
    return [_clean(r) for r in fetch_all(
        """SELECT p.po_number, p.vendor_id, p.currency, count(l.id) AS line_count
           FROM erp.purchase_orders p LEFT JOIN erp.po_line_items l USING (po_number)
           GROUP BY p.po_number, p.vendor_id, p.currency ORDER BY p.po_number""")]
