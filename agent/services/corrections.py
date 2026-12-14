"""Applies human corrections ON TOP of the original extraction, in memory only.

The original values in invoice_audit / invoice_line_items are never updated.
Re-validation reads the original, overlays the human_feedback rows (latest
correction per field wins) and validates the result.
"""
from __future__ import annotations

import copy
from typing import Any

from services.field_mapper import HEADER_NUMBERS, LINE_NUMBERS, _number
from services.normalize import normalize_currency, to_date


def _normalise(field: str, value: Any, symbol_map: dict[str, str]) -> Any:
    if value is None:
        return None
    if field in HEADER_NUMBERS or field in LINE_NUMBERS:
        return _number(value, field)
    if field == "invoice_date":
        parsed = to_date(value)
        return parsed.isoformat() if parsed else str(value)
    if field == "currency":
        return normalize_currency(value, symbol_map) or str(value)
    return str(value).strip()


def apply_corrections(
    header: dict, line_items: list[dict], corrections: list[dict], rules: dict
) -> tuple[dict, list[dict], list[dict]]:
    symbol_map = rules.get("currency_symbol_map", {})
    header = dict(header)
    lines = copy.deepcopy(line_items)
    applied = []
    for corr in corrections:  # ordered oldest -> newest, so the newest wins
        field, value = corr["field_name"], _normalise(corr["field_name"], corr["corrected_value"], symbol_map)
        if corr.get("line_number") is None:
            header[field] = value
        else:
            match = next((ln for ln in lines if ln["line_number"] == corr["line_number"]), None)
            if match is None:  # a human may add a line the extractor missed
                match = {"line_number": corr["line_number"], "item_code": None, "description": None,
                         "qty": None, "unit_price": None, "total": None}
                lines.append(match)
                lines.sort(key=lambda ln: ln["line_number"])
            match[field] = value
        applied.append({"field_name": field, "line_number": corr.get("line_number"), "value": value,
                        "by": corr.get("corrected_by")})
    return header, lines, applied
