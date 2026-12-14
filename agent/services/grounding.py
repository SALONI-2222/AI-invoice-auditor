"""Keep only identifiers that are actually printed on the invoice.

An LLM, especially a small local one, can "fill in" an id it did not read: for
example it returns vendor_id "VEND-001" (copied from the prompt's example) for an
invoice that prints only the vendor's name. A wrong id is worse than no id: the
vendor would be taken from the PO if the id were empty, but with a made-up id the
invoice is checked against the wrong vendor.

So every id the model returns must appear in the invoice text. The comparison
ignores case, spaces and punctuation ("VEND 001", "vend-001" and "VEND-001" all
match). Ids that are not found are dropped and a warning says which ones.
"""
from __future__ import annotations

import re
from typing import Any

HEADER_IDS = ("invoice_no", "vendor_id", "po_number")
LINE_IDS = ("item_code",)


def _compact(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def is_printed(value: str | None, *texts: str | None) -> bool:
    key = _compact(value or "")
    return bool(key) and any(key in _compact(t) for t in texts if t)


def drop_unprinted_ids(header: dict[str, Any], line_items: list[dict[str, Any]],
                       *texts: str | None) -> list[str]:
    """Blank ids that the invoice text does not contain. Returns one warning per dropped id."""
    warnings = []
    for field in HEADER_IDS:
        value = header.get(field)
        if value and not is_printed(value, *texts):
            header[field] = None
            warnings.append(f"{field} '{value}' from the model is not printed on the invoice; ignored")
    for line in line_items:
        for field in LINE_IDS:
            value = line.get(field)
            if value and not is_printed(value, *texts):
                line[field] = None
                warnings.append(f"line {line.get('line_number')} {field} '{value}' from the model is not "
                                f"printed on the invoice; ignored")
    return warnings
