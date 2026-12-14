"""Fetches every ERP record one invoice needs, in one place, before validation.

Separating "fetch" (network I/O) from "compare" (pure logic in business_checks.py)
means the comparisons are easy to unit-test, and the exact ERP data used for a
decision can be saved with the report as evidence.

Result shape (JSON-safe, stored in the graph state as `erp`):
{
  "po_number":  "PO-1001" | None,     # what the invoice printed
  "po":         {po_number, vendor_id, currency, lines:[...]} | None,
  "vendor_id":  "VEND-001" | None,    # invoice value, or taken from the PO
  "vendor_id_from_po": "VEND-001" | None,   # set only when the invoice had no vendor id
  "vendor":     {vendor_id, vendor_name, country, currency} | None,
  "skus":       {"SKU-001": {item_code, category, uom, gst_rate} | None, ...},
  "fetched":    {"po": bool, "vendor": bool, "skus": [codes looked up]},
  "unavailable": "error text" | None  # mock-erp unreachable / 5xx
}
"""
from __future__ import annotations

import logging
from typing import Any, Callable

from services import erp_client

log = logging.getLogger(__name__)


Lookup = Callable[[str, str], "dict[str, Any] | None"]   # (kind: "po" | "vendor" | "sku", id) -> record


def _direct(kind: str, record_id: str) -> dict[str, Any] | None:
    return {"po": erp_client.get_purchase_order, "vendor": erp_client.get_vendor,
            "sku": erp_client.get_sku}[kind](record_id)


def fetch_erp_context(header: dict[str, Any], line_items: list[dict[str, Any]],
                      lookup: Lookup | None = None) -> dict[str, Any]:
    """`lookup` is the ERP Lookup Tool in the pipeline (fetch_erp.py, over MCP); the HTTP client by default."""
    lookup = lookup or _direct
    po_number = (header.get("po_number") or "").strip() or None
    invoice_vendor = (header.get("vendor_id") or "").strip() or None
    ctx: dict[str, Any] = {
        "po_number": po_number,
        "po": None,
        "vendor_id": invoice_vendor,
        "vendor_id_from_po": None,
        "vendor": None,
        "skus": {},
        "fetched": {"po": False, "vendor": False, "skus": []},
        "unavailable": None,
    }
    try:
        # 1. Purchase order (header + line items)
        if po_number:
            ctx["po"] = lookup("po", po_number)
            ctx["fetched"]["po"] = True

        # 2. Vendor: the invoice's own id, or the PO's vendor when the invoice does not print one
        if not invoice_vendor and ctx["po"] and ctx["po"].get("vendor_id"):
            ctx["vendor_id"] = ctx["vendor_id_from_po"] = ctx["po"]["vendor_id"]
        if ctx["vendor_id"]:
            ctx["vendor"] = lookup("vendor", ctx["vendor_id"])
            ctx["fetched"]["vendor"] = True

        # 3. SKU master for every item code on the invoice
        for code in sorted({(ln.get("item_code") or "").strip().upper() for ln in line_items} - {""}):
            ctx["skus"][code] = lookup("sku", code)
            ctx["fetched"]["skus"].append(code)
    except erp_client.ErpUnavailable as exc:
        log.warning("mock-erp unavailable: %s", exc)
        ctx["unavailable"] = str(exc)
    return ctx
