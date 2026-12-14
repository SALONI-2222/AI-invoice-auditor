"""Rule-based fallback parser, used only when the LLM extraction fails or the model is unreachable.

It handles common English layouts (the text is already translated) and the
'cell | cell' rows produced by the DOCX extractor. It is deliberately simple;
anything it cannot find is left None and gets flagged as missing downstream.
"""
from __future__ import annotations

import re
from typing import Any

_FLAGS = re.IGNORECASE | re.MULTILINE
_NUM = r"[-(]?\d[\d.,' ]*\d\)?|\d"

PATTERNS = {
    "invoice_no": r"invoice\s*(?:no\.?|number|num|#)\s*[:#.]?\s*([A-Z0-9][A-Z0-9\-/_.]*)",
    "invoice_date": r"(?:invoice\s*)?date\s*(?:of\s*issue)?\s*[:.]?\s*(\d{1,4}[./-]\d{1,2}[./-]\d{1,4})",
    "vendor_id": r"(?:vendor|supplier)\s*(?:id|code|no\.?|number)\s*[:#.]?\s*([A-Z0-9][A-Z0-9\-_]*)",
    "vendor_name": r"(?:vendor|supplier)\s*(?:name)?\s*:\s*([^\n|]+)",
    "po_number": r"\b(?:p\.?\s?o\.?|purchase\s*order)\s*(?:no\.?|number|num|#)?\s*[:#.]?\s*([A-Z0-9][A-Z0-9\-/_]*\d[A-Z0-9\-/_]*)",
    "subtotal": r"sub\s*-?\s*total[^\n\d]*(" + _NUM + ")",
    "total_amount": r"(?<!sub)(?<!sub )(?<!sub-)\b(?:grand\s*)?total(?:\s*amount)?(?:\s*due)?[^\n\d]*(" + _NUM + ")",
}
TAX = re.compile(r"\b(?:tax|vat|gst|iva|mwst|ust)\b\.?[^\n\d%]*(?:(\d+(?:[.,]\d+)?)\s*%)?[^\n\d]*(" + _NUM + ")", _FLAGS)
CURRENCY_LABEL = re.compile(r"currency\s*(?:code)?\s*[:=]?\s*([A-Za-z]{3}\b|[$€£₹])", re.IGNORECASE)
# Only real ISO codes: a bare [A-Z]{3} would match words like "LTD" or "INV".
ISO_CODES = ("USD|EUR|INR|GBP|CHF|JPY|AUD|CAD|CNY|SGD|AED|SEK|NOK|DKK|PLN|CZK|HUF|MXN|BRL|ZAR|HKD|NZD|KRW|RUB|TRY")
CURRENCY_CODE = re.compile(rf"\b({ISO_CODES})\b")
CURRENCY_SYMBOL = re.compile(r"([$€£₹])")
LINE_SPACED = re.compile(
    r"^\s*(?:\d{1,3}[.)]?\s+)?([A-Z]{2,}[-_]?\d[\w\-]*)\s+(.+?)\s+(" + _NUM + r")\s+(" + _NUM + r")\s+(" + _NUM + r")\s*$",
    re.MULTILINE,
)
ITEM_CODE = re.compile(r"^[A-Z]{2,}[-_]?\d[\w\-]*$")


def parse_with_regex(text: str) -> dict[str, Any]:
    result: dict[str, Any] = {key: None for key in PATTERNS}
    for key, pattern in PATTERNS.items():
        match = re.search(pattern, text, _FLAGS)
        if match:
            result[key] = match.group(1).strip()

    result["tax_rate_percent"], result["tax_amount"] = None, None
    tax = TAX.search(text)
    if tax:
        result["tax_rate_percent"], result["tax_amount"] = tax.group(1), tax.group(2)

    result["currency"] = None
    for pattern in (CURRENCY_LABEL, CURRENCY_CODE, CURRENCY_SYMBOL):  # most to least specific
        match = pattern.search(text)
        if match:
            result["currency"] = match.group(1)
            break

    result["line_items"] = _line_items(text)
    result["extras"] = {"parser": "regex_fallback"}
    return result


def _line_items(text: str) -> list[dict[str, Any]]:
    items = []
    for raw in text.splitlines():
        if "|" in raw:  # DOCX table row
            cells = [c.strip() for c in raw.split("|")]
            if len(cells) >= 5 and ITEM_CODE.match(cells[0].upper()):
                items.append({"item_code": cells[0], "description": cells[1], "qty": cells[2],
                              "unit_price": cells[3], "total": cells[4]})
            continue
        m = LINE_SPACED.match(raw)
        if m:
            items.append({"item_code": m.group(1), "description": m.group(2), "qty": m.group(3),
                          "unit_price": m.group(4), "total": m.group(5)})
    return items
