"""Maps a raw extraction (LLM JSON or regex fallback) onto the typed invoice structure.

Output values are normalised strings ("1234.5", "2026-10-01", "EUR"). A value
that cannot be normalised is kept as printed, so the data validation agent can
report it as an invalid type instead of it silently disappearing.
"""
from __future__ import annotations

from typing import Any

from services.normalize import decimal_str, money_str, normalize_currency, to_date, to_decimal

HEADER_STRINGS = ("invoice_no", "vendor_id", "vendor_name", "po_number")
HEADER_NUMBERS = ("subtotal", "tax_amount", "tax_rate_percent", "total_amount")
LINE_NUMBERS = ("qty", "unit_price", "total")
KNOWN_KEYS = set(HEADER_STRINGS) | set(HEADER_NUMBERS) | {"invoice_date", "currency", "line_items", "extras"}


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text == "" or text.lower() in {"null", "none", "n/a"} else text


MONEY_FIELDS = {"subtotal", "tax_amount", "total_amount", "unit_price", "total"}


def _number(value: Any, field: str = "") -> str | None:
    text = _clean(value)
    if text is None:
        return None
    parsed = to_decimal(text)
    if parsed is None:
        return text  # keep as printed so validation reports it as an invalid number
    return money_str(parsed) if field in MONEY_FIELDS else decimal_str(parsed)


def normalize_extraction(data: dict[str, Any], rules: dict[str, Any]) -> tuple[dict, list[dict], dict]:
    extras: dict[str, Any] = dict(data.get("extras") or {})
    for key, value in data.items():  # keep anything unexpected rather than dropping it
        if key not in KNOWN_KEYS and value not in (None, "", [], {}):
            extras[key] = value

    header: dict[str, Any] = {key: _clean(data.get(key)) for key in HEADER_STRINGS}
    for key in HEADER_NUMBERS:
        header[key] = _number(data.get(key), key)

    raw_date = _clean(data.get("invoice_date"))
    parsed_date = to_date(raw_date)
    header["invoice_date"] = parsed_date.isoformat() if parsed_date else raw_date

    raw_currency = _clean(data.get("currency"))
    code = normalize_currency(raw_currency, rules.get("currency_symbol_map", {}))
    header["currency"] = code
    if raw_currency and code is None:
        extras["currency_raw"] = raw_currency

    line_items: list[dict] = []
    for raw in data.get("line_items") or []:
        if not isinstance(raw, dict):
            continue
        line = {
            "item_code": _clean(raw.get("item_code")),
            "description": _clean(raw.get("description")),
            **{key: _number(raw.get(key), key) for key in LINE_NUMBERS},
        }
        if not any(line.values()):
            continue
        line["line_number"] = len(line_items) + 1
        line_items.append(line)
    return header, line_items, extras
