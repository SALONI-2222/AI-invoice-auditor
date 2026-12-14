"""mock-erp API against a real PostgreSQL whose erp schema was loaded by db/init/01_erp_schema.sql
from data/ERP_mockdata (psql -v erp_dir=/abs/path/to/data/ERP_mockdata -f db/init/01_erp_schema.sql, as a superuser).

Run (from mock_erp/):  POSTGRES_HOST=localhost POSTGRES_USER=... POSTGRES_PASSWORD=... pytest -q
Skipped automatically when no database is reachable.
"""
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("POSTGRES_HOST", "localhost")
os.environ.setdefault("POSTGRES_USER", "postgres")
os.environ.setdefault("POSTGRES_PASSWORD", "postgres")
os.environ.setdefault("STARTUP_DEPENDENCY_TIMEOUT", "3")

import psycopg  # noqa: E402

from app.config import get_settings  # noqa: E402

try:
    psycopg.connect(get_settings().conninfo, connect_timeout=2).close()
except psycopg.Error:
    pytest.skip("no PostgreSQL with the erp schema available", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_po_with_lines(client):
    po = client.get("/po/PO-1001").json()
    assert (po["po_number"], po["vendor_id"], po["currency"]) == ("PO-1001", "VEND-001", "USD")
    assert [(l["line_number"], l["item_code"], l["qty"], l["unit_price"]) for l in po["line_items"]] == \
        [(1, "SKU-001", "50", "12"), (2, "SKU-002", "120", "3"), (3, "SKU-003", "30", "15")]


def test_lookups_are_case_insensitive(client):
    assert client.get("/po/po-1003").json()["vendor_id"] == "VEND-003"
    assert client.get("/vendor/vend-004").json()["vendor_name"]
    assert client.get("/sku/sku-501").json()["gst_rate"] == "10"


def test_not_found_is_404(client):
    assert client.get("/po/PO-9999").status_code == 404
    assert client.get("/vendor/VEND-999").status_code == 404
    assert client.get("/sku/SKU-999").status_code == 404


def test_database_is_read_only(client):
    from app import db

    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        db.fetch_all("UPDATE erp.vendors SET country = 'X' RETURNING vendor_id")
