"""Pure helpers that turn printed invoice values into typed values.

Money is always Decimal (never float). Values travel through the LangGraph
state as plain strings ("1234.50", "2026-10-01") so checkpoints stay JSON-safe;
nodes convert with these helpers when they need to calculate.
"""
from __future__ import annotations

import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from dateutil import parser as date_parser

_NUMBER_CHARS = re.compile(r"[^0-9,.\-()]")


def to_decimal(value: Any) -> Decimal | None:
    """Parse '1.234,56', '1,234.56', '1 234,56', '€ 99', '(12.00)' -> Decimal. Returns None if unparseable."""
    if value is None:
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return Decimal(str(value))
    text = str(value).strip()
    if not text:
        return None
    text = _NUMBER_CHARS.sub("", text.replace(" ", "").replace("'", ""))
    negative = (text.startswith("(") and text.endswith(")")) or text.startswith("-")
    text = text.strip("()-")
    if not text or not any(ch.isdigit() for ch in text):
        return None
    if "," in text and "." in text:
        # whichever separator comes last is the decimal separator
        if text.rfind(",") > text.rfind("."):
            text = text.replace(".", "").replace(",", ".")
        else:
            text = text.replace(",", "")
    elif "," in text:
        parts = text.split(",")
        if len(parts) == 2 and len(parts[1]) != 3:
            text = text.replace(",", ".")  # decimal comma: 12,5 / 12,50
        else:
            text = text.replace(",", "")  # thousands: 1,234 / 1,234,567
    elif text.count(".") > 1:
        text = text.replace(".", "")  # 1.234.567 thousands
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    return -number if negative else number


def decimal_str(value: Decimal | None) -> str | None:
    if value is None:
        return None
    return format(value.normalize(), "f")


def money_str(value: Decimal | None) -> str | None:
    """At least 2 decimals (290 -> '290.00'), more only if printed (12.3456 stays)."""
    if value is None:
        return None
    value = value.normalize()
    if value.as_tuple().exponent > -2:
        value = value.quantize(Decimal("0.01"))
    return format(value, "f")


def to_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return date.fromisoformat(text)
        # Most non-US invoices print day first (31/01/2026, 31.01.2026)
        return date_parser.parse(text, dayfirst=True, fuzzy=True).date()
    except (ValueError, OverflowError):
        return None


def normalize_currency(raw: Any, symbol_map: dict[str, str]) -> str | None:
    """Return an upper-case 3-letter code ('EUR') or None if it cannot be determined."""
    if raw is None:
        return None
    text = str(raw).strip().upper()
    if not text:
        return None
    upper_map = {str(k).upper(): str(v).upper() for k, v in symbol_map.items()}
    if text in upper_map:
        return upper_map[text]
    if re.fullmatch(r"[A-Z]{3}", text):
        return text
    code = re.search(r"\b[A-Z]{3}\b", text)
    if code:
        return code.group(0)
    for symbol in sorted(upper_map, key=len, reverse=True):
        if symbol in text:
            return upper_map[symbol]
    return None


def deviation_pct(actual: Decimal, expected: Decimal) -> Decimal:
    """Percentage deviation of actual from expected (expected is the reference, e.g. the ERP value)."""
    if expected == 0:
        return Decimal("0") if actual == 0 else Decimal("100")
    return (abs(actual - expected) / abs(expected) * 100).quantize(Decimal("0.0001"))


_LEGAL_SUFFIXES = {"ltd", "limited", "inc", "llc", "llp", "gmbh", "ag", "sa", "sl", "srl", "spa", "bv", "nv", "co",
                   "corp", "corporation", "company", "pvt", "private", "plc", "the", "and", "kg", "ug"}


def _name_tokens(name: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", name.lower().replace("&", " and "))
    return [w for w in words if w not in _LEGAL_SUFFIXES]


def names_match(printed: str, erp: str, threshold: float = 0.85) -> bool:
    """Tolerant company-name comparison: ignores case, punctuation, spacing and legal
    suffixes, so 'Hafen Logistik GmbH' matches 'HafenLogistik' and 'Global Logistics Ltd.'
    matches 'Global Logistics Limited'. OCR slips of a character or two still match."""
    from difflib import SequenceMatcher

    a, b = _name_tokens(printed or ""), _name_tokens(erp or "")
    if not a or not b:
        return False
    if set(a) <= set(b) or set(b) <= set(a):
        return True
    compact_a, compact_b = "".join(a), "".join(b)
    if compact_a in compact_b or compact_b in compact_a:
        return True
    return SequenceMatcher(None, compact_a, compact_b).ratio() >= threshold
