"""Read-only connection pool to the `erp` schema.

Every session is opened with default_transaction_read_only=on, so even a bug in
this service cannot change ERP master data.
"""
from __future__ import annotations

import logging
import time

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings

log = logging.getLogger(__name__)
_pool: ConnectionPool | None = None


def wait_for_database(timeout: int) -> None:
    """Fail clearly if PostgreSQL (and the loaded erp schema) is not reachable, instead of starting broken."""
    deadline, last_error = time.monotonic() + timeout, None
    while time.monotonic() < deadline:
        try:
            with psycopg.connect(get_settings().conninfo, connect_timeout=3) as conn:
                conn.execute("SELECT 1 FROM erp.vendors LIMIT 1")
            return
        except psycopg.Error as exc:
            last_error = exc
            log.info("waiting for PostgreSQL / erp schema: %s", str(exc).splitlines()[0])
            time.sleep(2)
    raise RuntimeError(f"PostgreSQL erp schema unreachable after {timeout}s: {last_error}")


def open_pool() -> None:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            conninfo=get_settings().conninfo,
            min_size=1,
            max_size=5,
            kwargs={"row_factory": dict_row,
                    "options": "-c search_path=erp -c default_transaction_read_only=on"},
            open=True,
        )
        _pool.wait(timeout=10)


def close_pool() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


def fetch_all(sql: str, params: tuple = ()) -> list[dict]:
    if _pool is None:
        open_pool()
    with _pool.connection() as conn:  # type: ignore[union-attr]
        return conn.execute(sql, params).fetchall()


def fetch_one(sql: str, params: tuple = ()) -> dict | None:
    rows = fetch_all(sql, params)
    return rows[0] if rows else None
