"""HTTP client for the mock-erp service. The ONLY way the agent reads ERP data.

The agent can technically reach the `erp` schema in PostgreSQL, but the spec
assesses that it never does: querying it directly would collapse the service
boundary. Calls go to the compose service name and the CONTAINER port:

    GET http://mock-erp:8000/po/{po_number}       -> PO header and line items
    GET http://mock-erp:8000/vendor/{vendor_id}   -> vendor master record
    GET http://mock-erp:8000/sku/{sku_code}       -> SKU master record

ERP master data (from the team's ERP_mockdata JSON files):
    vendors.json     vendor_id, vendor_name, country, currency
    sku_master.json  item_code, category, uom, gst_rate
    PO Records.json  po_number, vendor_id, item_code, description, qty, unit_price, currency
                     (one row per PO line; PO-1001 has 3 rows)

mock-erp may return a PO either as {header..., "line_items": [...]} or as the
raw list of PO rows. Both are normalised here into one shape, so the rest of
the agent never cares how the mock-erp teammate shaped the JSON.
"""
from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote

import httpx

from config.settings import get_settings

log = logging.getLogger(__name__)
_client: httpx.Client | None = None


class ErpUnavailable(RuntimeError):
    """mock-erp could not be reached or returned a server error."""


def client() -> httpx.Client:
    global _client
    if _client is None:
        settings = get_settings()
        _client = httpx.Client(base_url=settings.erp_base_url, timeout=settings.erp_timeout_seconds)
    return _client


def set_client(new_client: httpx.Client | None) -> None:
    """Used by tests to inject a client pointing at a fake ERP."""
    global _client
    _client = new_client


# --------------------------------------------------------------------------- id normalisation
_ID_PATTERN = re.compile(r"^\s*([A-Za-z]+)[\s_\-.]*(\d+)\s*$")


def id_candidates(raw: str, width: int = 3) -> list[str]:
    """OCR and vendors print ids loosely: 'po 1001', 'SKU001', 'vend_1'.
    Return the id as printed first, then the canonical PREFIX-NNN form."""
    raw = (raw or "").strip()
    out = [raw] if raw else []
    match = _ID_PATTERN.match(raw)
    if match:
        prefix, digits = match.group(1).upper(), match.group(2)
        canonical = f"{prefix}-{str(int(digits)).zfill(width)}"
        if canonical not in out:
            out.append(canonical)
    upper = raw.upper()
    if upper and upper not in out:
        out.insert(1, upper)
    return out


# --------------------------------------------------------------------------- HTTP
def _get(path: str) -> Any | None:
    try:
        response = client().get(path)
    except httpx.HTTPError as exc:
        raise ErpUnavailable(f"GET {path} failed: {exc}") from exc
    if response.status_code == 404:
        return None
    if response.status_code >= 500:
        raise ErpUnavailable(f"GET {path} returned {response.status_code}")
    response.raise_for_status()
    data = response.json()
    if isinstance(data, dict) and "data" in data and len(data) <= 3:  # {"data": ..., "status": ...} wrappers
        data = data["data"]
    if data in (None, [], {}):
        return None
    return data


def _get_first(kind: str, raw_id: str, width: int = 3) -> Any | None:
    for candidate in id_candidates(raw_id, width):
        data = _get(f"/{kind}/{quote(candidate, safe='')}")
        if data is not None:
            return data
    return None


def _pick(data: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in data and data[key] not in (None, ""):
            return data[key]
    return None


def _upper(value: Any) -> str | None:
    return str(value).strip().upper() if value not in (None, "") else None


# --------------------------------------------------------------------------- normalisers (pure, unit-tested)
def normalize_po(data: Any) -> dict[str, Any] | None:
    """Accepts a header+lines object OR a list of flat PO rows."""
    if data is None:
        return None
    if isinstance(data, list):
        rows = [r for r in data if isinstance(r, dict)]
        if not rows:
            return None
        header, raw_lines = rows[0], rows
    elif isinstance(data, dict):
        header = data.get("header") if isinstance(data.get("header"), dict) else data
        raw_lines = _pick(data, "line_items", "lines", "items", "po_lines") or []
        if not raw_lines and _pick(data, "item_code", "sku_code"):  # a single flat row
            raw_lines = [data]
    else:
        return None

    lines = []
    for i, line in enumerate(raw_lines, start=1):
        lines.append({
            "line_number": _pick(line, "line_number", "line_no") or i,
            "item_code": _upper(_pick(line, "item_code", "sku_code", "sku")),
            "description": _pick(line, "description", "item_description"),
            "qty": _pick(line, "qty", "quantity", "ordered_qty"),
            "unit_price": _pick(line, "unit_price", "price"),
            "currency": _upper(_pick(line, "currency", "currency_code")),
        })
    currency = _upper(_pick(header, "currency", "currency_code")) or next(
        (ln["currency"] for ln in lines if ln["currency"]), None)
    return {
        "po_number": _upper(_pick(header, "po_number", "po_id", "number")),
        "vendor_id": _upper(_pick(header, "vendor_id", "vendor")),
        "currency": currency,
        "lines": lines,
    }


def normalize_vendor(data: Any) -> dict[str, Any] | None:
    if isinstance(data, list):
        data = data[0] if data else None
    if not isinstance(data, dict):
        return None
    return {
        "vendor_id": _upper(_pick(data, "vendor_id", "id")),
        "vendor_name": _pick(data, "vendor_name", "name"),
        "country": _pick(data, "country"),
        "currency": _upper(_pick(data, "currency", "default_currency")),
    }


def normalize_sku(data: Any) -> dict[str, Any] | None:
    if isinstance(data, list):
        data = data[0] if data else None
    if not isinstance(data, dict):
        return None
    return {
        "item_code": _upper(_pick(data, "item_code", "sku_code", "sku")),
        "category": _pick(data, "category"),
        "uom": _pick(data, "uom", "unit_of_measure"),
        "gst_rate": _pick(data, "gst_rate", "tax_rate", "gst_percent"),
    }


# --------------------------------------------------------------------------- public API
def get_purchase_order(po_number: str) -> dict[str, Any] | None:
    return normalize_po(_get_first("po", po_number, width=4))


def get_vendor(vendor_id: str) -> dict[str, Any] | None:
    return normalize_vendor(_get_first("vendor", vendor_id))


def get_sku(sku_code: str) -> dict[str, Any] | None:
    return normalize_sku(_get_first("sku", sku_code))


def ping() -> bool:
    """Any HTTP answer (even 404) means the service is up."""
    try:
        return client().get("/health").status_code < 500
    except httpx.HTTPError:
        return False
