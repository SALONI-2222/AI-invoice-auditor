"""PostgreSQL connection pools.

Two pools against the same database:
  * app pool        - audit schema reads/writes (dict rows, normal transactions)
  * checkpoint pool - LangGraph checkpointer, autocommit, search_path=langgraph
                      so its tables land in the `langgraph` schema.
The agent never touches the `erp` schema: ERP data only comes from mock-erp over HTTP.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Iterator

from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from config.settings import get_settings

log = logging.getLogger(__name__)

_app_pool: ConnectionPool | None = None
_checkpoint_pool: ConnectionPool | None = None


def init_pools() -> None:
    global _app_pool, _checkpoint_pool
    settings = get_settings()
    if _app_pool is None:
        _app_pool = ConnectionPool(
            conninfo=settings.postgres_conninfo,
            min_size=1,
            max_size=8,
            kwargs={"row_factory": dict_row, "options": "-c search_path=audit,public"},
            open=True,
        )
        _app_pool.wait(timeout=10)
    if _checkpoint_pool is None:
        _checkpoint_pool = ConnectionPool(
            conninfo=settings.postgres_conninfo,
            min_size=1,
            max_size=4,
            kwargs={
                "autocommit": True,
                "prepare_threshold": 0,
                "row_factory": dict_row,
                "options": "-c search_path=langgraph",
            },
            open=True,
        )
        _checkpoint_pool.wait(timeout=10)
    log.info("PostgreSQL pools ready")


def close_pools() -> None:
    global _app_pool, _checkpoint_pool
    for pool in (_app_pool, _checkpoint_pool):
        if pool is not None:
            pool.close()
    _app_pool = _checkpoint_pool = None


def checkpoint_pool() -> ConnectionPool:
    if _checkpoint_pool is None:
        init_pools()
    return _checkpoint_pool  # type: ignore[return-value]


@contextmanager
def transaction() -> Iterator[Connection]:
    """Yield a connection inside a transaction; commits on success, rolls back on error."""
    if _app_pool is None:
        init_pools()
    with _app_pool.connection() as conn:  # type: ignore[union-attr]
        with conn.transaction():
            yield conn


def ping() -> bool:
    try:
        with transaction() as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:  # noqa: BLE001 - health check reports, never raises
        return False
