"""The discrepancy record shared by both validation agents (one per mismatched field)."""
from __future__ import annotations

from decimal import Decimal
from typing import Any

from services.normalize import decimal_str, money_str

SEVERITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}
MONEY_FIELDS = {"unit_price", "total", "subtotal", "tax_amount", "total_amount"}


def make_issue(
    category: str,
    code: str,
    field_name: str,
    severity: str,
    message: str,
    *,
    line_number: int | None = None,
    invoice_value: Any = None,
    erp_value: Any = None,
    deviation_pct: Decimal | None = None,
) -> dict[str, Any]:
    """Values are stored as strings so the record is JSON-safe in graph state and checkpoints."""
    return {
        "category": category,
        "code": code,
        "field_name": field_name,
        "line_number": line_number,
        "invoice_value": _s(invoice_value, field_name in MONEY_FIELDS),
        "erp_value": _s(erp_value, field_name in MONEY_FIELDS),
        "deviation_pct": decimal_str(deviation_pct) if deviation_pct is not None else None,
        "severity": severity,
        "message": message,
    }


def severity_for_deviation(deviation: Decimal, tolerance: Decimal) -> str:
    """Beyond tolerance is at least 'medium'; far beyond (2x tolerance, min 10 points) is 'high'."""
    if deviation > max(tolerance * 2, Decimal("10")):
        return "high"
    return "medium"


def worst_severity(issues: list[dict]) -> str | None:
    if not issues:
        return None
    return max((i["severity"] for i in issues), key=lambda s: SEVERITY_ORDER[s])


def _s(value: Any, money: bool = False) -> str | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return money_str(value) if money else decimal_str(value)
    return str(value)
