"""READ-ONLY access to the `audit` schema.

The UI never writes to the database: every change (corrections, re-validation,
re-indexing) goes through the agent's HTTP API. The session is opened with
default_transaction_read_only=on, so an accidental write fails loudly.
The UI never touches the erp schema either (that is mock-erp's job).
"""
from __future__ import annotations

from typing import Any

import psycopg
from psycopg.rows import dict_row

from ui.config import get_settings

_conn: psycopg.Connection | None = None


def _connection() -> psycopg.Connection:
    global _conn
    if _conn is None or _conn.closed or _conn.broken:
        _conn = psycopg.connect(get_settings().conninfo, row_factory=dict_row, autocommit=True, connect_timeout=5,
                                options="-c default_transaction_read_only=on -c search_path=audit")
    return _conn


def query(sql: str, params: tuple | dict = ()) -> list[dict[str, Any]]:
    try:
        return _connection().execute(sql, params).fetchall()
    except psycopg.OperationalError:
        # connection dropped (e.g. postgres restarted): reconnect once
        global _conn
        _conn = None
        return _connection().execute(sql, params).fetchall()


def one(sql: str, params: tuple | dict = ()) -> dict[str, Any] | None:
    rows = query(sql, params)
    return rows[0] if rows else None


# --------------------------------------------------------------------------- invoices
def outcome_counts() -> dict[str, int]:
    rows = query("""SELECT CASE WHEN processing_status = 'failed' THEN 'failed'
                                ELSE coalesce(recommendation, 'processing') END AS outcome, count(*) AS n
                    FROM audit.invoice_audit GROUP BY 1""")
    return {r["outcome"]: r["n"] for r in rows}


def list_invoices(search: str = "", outcomes: list[str] | None = None, vendor: str | None = None,
                  limit: int = 500) -> list[dict]:
    where, params = ["TRUE"], {}
    if search:
        where.append("(invoice_number ILIKE %(s)s OR vendor_id ILIKE %(s)s OR vendor_name ILIKE %(s)s "
                     "OR file_name ILIKE %(s)s OR po_number ILIKE %(s)s)")
        params["s"] = f"%{search.strip()}%"
    if outcomes:
        where.append("(CASE WHEN processing_status = 'failed' THEN 'failed' "
                     "ELSE coalesce(recommendation, 'processing') END) = ANY(%(o)s)")
        params["o"] = outcomes
    if vendor:
        where.append("vendor_id = %(v)s")
        params["v"] = vendor
    params["limit"] = limit
    return query(f"""SELECT invoice_id, invoice_number, vendor_id, vendor_name, po_number, invoice_date,
                            total_amount, currency, recommendation, processing_status, file_name,
                            source_language, translation_confidence, detected_at, processed_at
                     FROM audit.invoice_audit WHERE {' AND '.join(where)}
                     ORDER BY detected_at DESC LIMIT %(limit)s""", params)


def vendors() -> list[str]:
    return [r["vendor_id"] for r in query(
        "SELECT DISTINCT vendor_id FROM audit.invoice_audit WHERE vendor_id IS NOT NULL ORDER BY 1")]


def get_invoice(invoice_id: str) -> dict | None:
    return one("SELECT * FROM audit.invoice_audit WHERE invoice_id = %s", (invoice_id,))


def line_items(invoice_id: str) -> list[dict]:
    return query("""SELECT line_number, item_code, description, quantity, unit_price, line_total
                    FROM audit.invoice_line_items WHERE invoice_id = %s ORDER BY line_number""", (invoice_id,))


def runs(invoice_id: str) -> list[dict]:
    return query("""SELECT run_id, trigger, validation_status, recommendation, summary, thread_id,
                           report_json_path, report_html_path, started_at, completed_at,
                           (SELECT count(*) FROM audit.discrepancies d WHERE d.run_id = r.run_id) AS discrepancies
                    FROM audit.validation_runs r WHERE invoice_id = %s ORDER BY run_id DESC""", (invoice_id,))


def latest_completed_run(invoice_id: str) -> dict | None:
    return one("""SELECT * FROM audit.validation_runs WHERE invoice_id = %s AND completed_at IS NOT NULL
                  ORDER BY run_id DESC LIMIT 1""", (invoice_id,))


def discrepancies(run_id: int) -> list[dict]:
    return query("""SELECT category, code, field_name, line_number, invoice_value, erp_value, deviation_pct,
                           severity, message
                    FROM audit.discrepancies WHERE run_id = %s
                    ORDER BY CASE severity WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 ELSE 3 END,
                             id""", (run_id,))


def feedback(invoice_id: str) -> list[dict]:
    return query("""SELECT corrected_at, corrected_by, field_name, line_number, original_value, corrected_value,
                           comment, revalidated
                    FROM audit.human_feedback WHERE invoice_id = %s ORDER BY corrected_at DESC, id DESC""",
                 (invoice_id,))


def file_events(limit: int = 50) -> list[dict]:
    return query("""SELECT created_at, event, file_path, detail FROM audit.file_events
                    ORDER BY id DESC LIMIT %s""", (limit,))


def guardrail_events(limit: int = 30) -> list[dict]:
    """Responsible AI decisions. The table is created by the agent at startup, so it may be missing at first."""
    try:
        return query("""SELECT g.created_at, g.stage, g.rule, g.action, g.detail, i.invoice_number
                        FROM audit.guardrail_events g
                        LEFT JOIN audit.invoice_audit i ON i.invoice_id = g.invoice_id
                        ORDER BY g.id DESC LIMIT %s""", (limit,))
    except Exception:  # noqa: BLE001
        return []


def index_status() -> dict:
    return one("""SELECT count(*) FILTER (WHERE indexed) AS indexed,
                         count(*) FILTER (WHERE processing_status IN ('reported', 'completed')) AS processed,
                         count(*) AS total
                  FROM audit.invoice_audit""") or {"indexed": 0, "processed": 0, "total": 0}
