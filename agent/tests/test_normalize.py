from datetime import date
from decimal import Decimal

import pytest

from services.normalize import deviation_pct, money_str, normalize_currency, to_date, to_decimal


@pytest.mark.parametrize("raw,expected", [
    ("1,234.56", "1234.56"),     # US
    ("1.234,56", "1234.56"),     # German / Spanish
    ("1 234,56", "1234.56"),     # French
    ("1'234.50", "1234.50"),     # Swiss
    ("€ 99,5", "99.5"),
    ("USD 1,234", "1234"),
    ("(12.00)", "-12.00"),
    ("1.234.567", "1234567"),
    (45, "45"),
])
def test_to_decimal(raw, expected):
    assert to_decimal(raw) == Decimal(expected)


@pytest.mark.parametrize("raw", [None, "", "abc", True])
def test_to_decimal_unparseable(raw):
    assert to_decimal(raw) is None


def test_money_is_never_float():
    assert isinstance(to_decimal("0.1"), Decimal)
    assert to_decimal("0.1") + to_decimal("0.2") == Decimal("0.3")  # float would give 0.30000000000000004


def test_money_str():
    assert money_str(Decimal("290")) == "290.00"
    assert money_str(Decimal("12.3456")) == "12.3456"


def test_to_date_day_first():
    assert to_date("2026-09-15") == date(2026, 9, 15)
    assert to_date("15/09/2026") == date(2026, 9, 15)
    assert to_date("15.09.2026") == date(2026, 9, 15)
    assert to_date("not a date") is None


def test_currency(rules):
    symbol_map = rules["currency_symbol_map"]
    assert normalize_currency("€", symbol_map) == "EUR"
    assert normalize_currency("₹", symbol_map) == "INR"
    assert normalize_currency("usd", symbol_map) == "USD"
    assert normalize_currency("Rs", symbol_map) == "INR"
    assert normalize_currency("Total in EUR", symbol_map) == "EUR"
    assert normalize_currency("??", symbol_map) is None


def test_deviation_pct():
    assert deviation_pct(Decimal("120"), Decimal("100")) == Decimal("20.0000")
    assert deviation_pct(Decimal("0"), Decimal("0")) == 0
