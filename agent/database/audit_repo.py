"""All SQL against the `audit` schema lives here (repository pattern).

Nodes call these functions; no node writes SQL itself. Field names inside the
agent follow rules.yaml (invoice_no, qty, total); this module maps them to the
column names of the audit tables (invoice_number, quantity, line_total).
"""
from __future__ import annotations

import json
from decimal import Decimal
from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb

from database.connection import transaction
from services.normalize import decimal_str, money_str, to_date, to_decimal

# agent field name -> audit.invoice_audit column
HEADER_COLUMNS = {
    "invoice_no": "invoice_number",
    "invoice_date": "invoice_date",
    "vendor_id": "vendor_id",
    "vendor_name": "vendor_name",
    "po_number": "po_number",
    "currency": "currency",
    "subtotal": "subtotal_amount",
    "tax_amount": "tax_amount",
    "tax_rate_percent": "tax_rate_percent",
    "total_amount": "total_amount",
}
# agent line field -> audit.invoice_line_items column
LINE_COLUMNS = {
    "item_code": "item_code",
    "description": "description",
    "qty": "quantity",
    "unit_price": "unit_price",
    "total": "line_total",
}
NUMERIC_HEADER = {"subtotal", "tax_amount", "tax_rate_percent", "total_amount"}
NUMERIC_LINE = {"qty", "unit_price", "total"}
MONEY_HEADER = {"subtotal", "tax_amount", "total_amount"}


def _json_default(value: Any) -> Any:
    if isinstance(value, (Decimal, UUID)):
        return str(value)
    if hasattr(value, "isoformat"):
        return value.isoformat()
    raise TypeError(f"not JSON serialisable: {type(value)}")


def jsonb(value: Any) -> Jsonb:
    return Jsonb(value, dumps=lambda v: json.dumps(v, default=_json_default, ensure_ascii=False))


# --------------------------------------------------------------------------- monitor
def find_by_checksum(checksum: str) -> dict | None:
    with transaction() as conn:
        return conn.execute(
            "SELECT invoice_id, file_path, processing_status, thread_id FROM audit.invoice_audit WHERE file_checksum = %s",
            (checksum,),
        ).fetchone()


def list_unfinished() -> list[dict]:
    """Invoices whose processing run stopped before the end (agent crashed or was restarted mid-run)."""
    with transaction() as conn:
        return conn.execute(
            """SELECT invoice_id, file_path, file_name, thread_id, processing_status FROM audit.invoice_audit
               WHERE processing_status NOT IN ('completed', 'failed') AND thread_id IS NOT NULL
               ORDER BY detected_at"""
        ).fetchall()


def list_unfinished_revalidations() -> list[dict]:
    """Re-validation runs that started but never completed."""
    with transaction() as conn:
        return conn.execute(
            """SELECT DISTINCT thread_id FROM audit.validation_runs
               WHERE trigger = 'revalidation' AND completed_at IS NULL AND thread_id IS NOT NULL"""
        ).fetchall()


def thread_ids_for_invoice(invoice_id: str) -> list[str]:
    """Every LangGraph thread that worked on this invoice: the processing run, then each re-validation."""
    with transaction() as conn:
        row = conn.execute("SELECT thread_id FROM audit.invoice_audit WHERE invoice_id = %s", (invoice_id,)).fetchone()
        runs = conn.execute(
            """SELECT thread_id FROM audit.validation_runs
               WHERE invoice_id = %s AND thread_id IS NOT NULL ORDER BY run_id""", (invoice_id,)
        ).fetchall()
    ids = [row["thread_id"]] if row and row["thread_id"] else []
    for r in runs:
        if r["thread_id"] not in ids:
            ids.append(r["thread_id"])
    return ids


def file_event_exists(file_path: str, checksum: str | None, event: str) -> bool:
    with transaction() as conn:
        row = conn.execute(
            """SELECT 1 FROM audit.file_events
               WHERE file_path = %s AND file_checksum IS NOT DISTINCT FROM %s AND event = %s LIMIT 1""",
            (file_path, checksum, event),
        ).fetchone()
    return row is not None


def record_file_event(
    file_path: str, checksum: str | None, event: str, detail: str | None = None, invoice_id: str | None = None
) -> None:
    with transaction() as conn:
        conn.execute(
            """INSERT INTO audit.file_events (file_path, file_checksum, invoice_id, event, detail)
               VALUES (%s, %s, %s, %s, %s)""",
            (file_path, checksum, invoice_id, event, detail),
        )


def create_invoice(
    invoice_id: str, file_path: str, file_name: str, file_type: str, checksum: str, thread_id: str
) -> None:
    with transaction() as conn:
        conn.execute(
            """INSERT INTO audit.invoice_audit
                   (invoice_id, file_path, file_name, file_type, file_checksum, thread_id)
               VALUES (%s, %s, %s, %s, %s, %s)""",
            (invoice_id, file_path, file_name, file_type, checksum, thread_id),
        )
        conn.execute(
            """INSERT INTO audit.file_events (file_path, file_checksum, invoice_id, event)
               VALUES (%s, %s, %s, 'detected')""",
            (file_path, checksum, invoice_id),
        )


# --------------------------------------------------------------------------- pipeline writes
def set_status(invoice_id: str, status: str) -> None:
    with transaction() as conn:
        conn.execute(
            "UPDATE audit.invoice_audit SET processing_status = %s WHERE invoice_id = %s",
            (status, invoice_id),
        )


def mark_failed(invoice_id: str, step: str, error: str) -> None:
    with transaction() as conn:
        row = conn.execute(
            """UPDATE audit.invoice_audit
               SET processing_status = 'failed', failed_step = %s, error_message = %s, processed_at = now()
               WHERE invoice_id = %s
               RETURNING file_path, file_checksum""",
            (step, error[:4000], invoice_id),
        ).fetchone()
        if row:
            conn.execute(
                """INSERT INTO audit.file_events (file_path, file_checksum, invoice_id, event, detail)
                   VALUES (%s, %s, %s, 'failed', %s)""",
                (row["file_path"], row["file_checksum"], invoice_id, f"{step}: {error[:1000]}"),
            )


def save_extraction(invoice_id: str, method: str, raw_text: str) -> None:
    with transaction() as conn:
        conn.execute(
            """UPDATE audit.invoice_audit
               SET extraction_method = %s, raw_extracted_text = %s, processing_status = 'extracted'
               WHERE invoice_id = %s""",
            (method, raw_text, invoice_id),
        )


def save_translation(invoice_id: str, translated_text: str, language: str, confidence: float) -> None:
    with transaction() as conn:
        conn.execute(
            """UPDATE audit.invoice_audit
               SET translated_text = %s, source_language = %s, translation_confidence = %s,
                   processing_status = 'translated'
               WHERE invoice_id = %s""",
            (translated_text, language[:8], round(Decimal(str(confidence)), 3), invoice_id),
        )


def save_derived_vendor(invoice_id: str, vendor_id: str, extras: dict) -> None:
    """The invoice printed no vendor id; store the one taken from the PO, and record that in extracted_raw."""
    with transaction() as conn:
        conn.execute(
            "UPDATE audit.invoice_audit SET vendor_id = %s, extracted_raw = %s WHERE invoice_id = %s",
            (vendor_id[:64], jsonb(extras), invoice_id),
        )


def save_parsed_fields(invoice_id: str, header: dict, line_items: list[dict], extras: dict) -> None:
    """Writes the structured extraction: typed header columns, one row per line item, JSONB extras."""
    values = {}
    for field, column in HEADER_COLUMNS.items():
        raw = header.get(field)
        if field in NUMERIC_HEADER:
            values[column] = to_decimal(raw)
        elif field == "invoice_date":
            values[column] = to_date(raw)
        elif field == "currency":
            values[column] = raw if raw and len(raw) == 3 else None
        else:
            limit = 255 if column == "vendor_name" else 64
            values[column] = (str(raw)[:limit] if raw is not None else None)
    sets = ", ".join(f"{col} = %({col})s" for col in values)
    with transaction() as conn:
        conn.execute(
            f"""UPDATE audit.invoice_audit
                SET {sets}, extracted_raw = %(extras)s, processing_status = 'parsed'
                WHERE invoice_id = %(invoice_id)s""",
            {**values, "extras": jsonb(extras), "invoice_id": invoice_id},
        )
        # Idempotent if the node is retried: this is the machine extraction, not a human correction.
        conn.execute("DELETE FROM audit.invoice_line_items WHERE invoice_id = %s", (invoice_id,))
        for line in line_items:
            conn.execute(
                """INSERT INTO audit.invoice_line_items
                       (invoice_id, line_number, item_code, description, quantity, unit_price, line_total)
                   VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                (
                    invoice_id,
                    line["line_number"],
                    (str(line["item_code"])[:64] if line.get("item_code") else None),
                    line.get("description"),
                    to_decimal(line.get("qty")),
                    to_decimal(line.get("unit_price")),
                    to_decimal(line.get("total")),
                ),
            )


def start_run(invoice_id: str, trigger: str, thread_id: str | None) -> int:
    with transaction() as conn:
        row = conn.execute(
            """INSERT INTO audit.validation_runs (invoice_id, trigger, thread_id)
               VALUES (%s, %s, %s) RETURNING run_id""",
            (invoice_id, trigger, thread_id),
        ).fetchone()
    return int(row["run_id"])


def save_discrepancies(invoice_id: str, run_id: int, issues: list[dict]) -> None:
    if not issues:
        return
    with transaction() as conn:
        for issue in issues:
            conn.execute(
                """INSERT INTO audit.discrepancies
                       (invoice_id, run_id, category, code, field_name, line_number,
                        invoice_value, erp_value, deviation_pct, severity, message)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    invoice_id,
                    run_id,
                    issue["category"],
                    issue["code"],
                    issue["field_name"],
                    issue.get("line_number"),
                    _text(issue.get("invoice_value")),
                    _text(issue.get("erp_value")),
                    to_decimal(issue.get("deviation_pct")),
                    issue["severity"],
                    issue.get("message"),
                ),
            )


def complete_run(
    invoice_id: str,
    run_id: int,
    validation_status: str,
    recommendation: str,
    summary: str,
    report: dict,
    json_path: str | None,
    html_path: str | None,
) -> None:
    with transaction() as conn:
        conn.execute(
            """UPDATE audit.validation_runs
               SET validation_status = %s, recommendation = %s, summary = %s, report_json = %s,
                   report_json_path = %s, report_html_path = %s, completed_at = now()
               WHERE run_id = %s""",
            (validation_status, recommendation, summary, jsonb(report), json_path, html_path, run_id),
        )
        conn.execute(
            """UPDATE audit.invoice_audit
               SET validation_status = %s, recommendation = %s, processing_status = 'reported', processed_at = now()
               WHERE invoice_id = %s""",
            (validation_status, recommendation, invoice_id),
        )


def mark_indexed(invoice_id: str, indexed: bool) -> None:
    with transaction() as conn:
        row = conn.execute(
            """UPDATE audit.invoice_audit SET indexed = %s, processing_status = 'completed'
               WHERE invoice_id = %s RETURNING file_path, file_checksum""",
            (indexed, invoice_id),
        ).fetchone()
        if row:
            conn.execute(
                """INSERT INTO audit.file_events (file_path, file_checksum, invoice_id, event, detail)
                   VALUES (%s, %s, %s, 'completed', %s)""",
                (row["file_path"], row["file_checksum"], invoice_id, "indexed" if indexed else "not indexed"),
            )


def set_indexed_flag(invoice_id: str, indexed: bool) -> None:
    with transaction() as conn:
        conn.execute("UPDATE audit.invoice_audit SET indexed = %s WHERE invoice_id = %s", (indexed, invoice_id))


# --------------------------------------------------------------------------- reads
def load_invoice(invoice_id: str) -> dict | None:
    """Returns the ORIGINAL extraction: header (agent field names, as strings) + line items."""
    with transaction() as conn:
        row = conn.execute("SELECT * FROM audit.invoice_audit WHERE invoice_id = %s", (invoice_id,)).fetchone()
        if not row:
            return None
        lines = conn.execute(
            """SELECT line_number, item_code, description, quantity, unit_price, line_total
               FROM audit.invoice_line_items WHERE invoice_id = %s ORDER BY line_number""",
            (invoice_id,),
        ).fetchall()
    header = {field: (money_str(row[column]) if field in MONEY_HEADER else _text(row[column]))
              for field, column in HEADER_COLUMNS.items()}
    if row["currency"]:
        header["currency"] = row["currency"].strip()
    line_items = [
        {
            "line_number": ln["line_number"],
            "item_code": ln["item_code"],
            "description": ln["description"],
            "qty": decimal_str(ln["quantity"]),
            "unit_price": money_str(ln["unit_price"]),
            "total": money_str(ln["line_total"]),
        }
        for ln in lines
    ]
    return {"row": row, "header": header, "line_items": line_items}


def load_corrections(invoice_id: str) -> list[dict]:
    with transaction() as conn:
        return conn.execute(
            """SELECT id, field_name, line_number, corrected_value, corrected_by, corrected_at
               FROM audit.human_feedback WHERE invoice_id = %s ORDER BY corrected_at, id""",
            (invoice_id,),
        ).fetchall()


def insert_feedback(
    invoice_id: str,
    field_name: str,
    corrected_value: str | None,
    corrected_by: str,
    line_number: int | None = None,
    comment: str | None = None,
) -> dict:
    """A human correction is always an INSERT. The original extracted value is copied, never changed."""
    loaded = load_invoice(invoice_id)
    if loaded is None:
        raise KeyError(f"invoice {invoice_id} not found")
    if line_number is None:
        if field_name not in HEADER_COLUMNS:
            raise ValueError(f"unknown header field '{field_name}'")
        original = loaded["header"].get(field_name)
    else:
        if field_name not in LINE_COLUMNS:
            raise ValueError(f"unknown line field '{field_name}'")
        match = [ln for ln in loaded["line_items"] if ln["line_number"] == line_number]
        original = match[0].get(field_name) if match else None
    with transaction() as conn:
        return conn.execute(
            """INSERT INTO audit.human_feedback
                   (invoice_id, field_name, line_number, original_value, corrected_value, comment, corrected_by)
               VALUES (%s, %s, %s, %s, %s, %s, %s)
               RETURNING id, invoice_id, field_name, line_number, original_value, corrected_value, corrected_at""",
            (invoice_id, field_name, line_number, original, corrected_value, comment, corrected_by),
        ).fetchone()


def mark_feedback_revalidated(invoice_id: str) -> None:
    with transaction() as conn:
        conn.execute(
            "UPDATE audit.human_feedback SET revalidated = TRUE WHERE invoice_id = %s AND revalidated = FALSE",
            (invoice_id,),
        )


def latest_run_with_discrepancies(invoice_id: str) -> tuple[dict | None, list[dict]]:
    with transaction() as conn:
        run = conn.execute(
            """SELECT * FROM audit.validation_runs
               WHERE invoice_id = %s AND completed_at IS NOT NULL ORDER BY run_id DESC LIMIT 1""",
            (invoice_id,),
        ).fetchone()
        if not run:
            return None, []
        issues = conn.execute(
            "SELECT * FROM audit.discrepancies WHERE run_id = %s ORDER BY id", (run["run_id"],)
        ).fetchall()
    return run, issues


def invoice_ids_for_index() -> list[str]:
    with transaction() as conn:
        rows = conn.execute(
            """SELECT invoice_id FROM audit.invoice_audit
               WHERE processing_status IN ('reported', 'completed') ORDER BY detected_at"""
        ).fetchall()
    return [str(r["invoice_id"]) for r in rows]


def find_same_invoice_number(invoice_id: str, invoice_no: str, vendor_id: str | None) -> list[dict]:
    """Other files carrying the same invoice number from the same vendor (possible double billing)."""
    with transaction() as conn:
        return conn.execute(
            """SELECT invoice_id, file_name FROM audit.invoice_audit
               WHERE invoice_id <> %s AND upper(invoice_number) = upper(%s)
                 AND vendor_id IS NOT DISTINCT FROM %s AND processing_status <> 'failed'""",
            (invoice_id, invoice_no.strip(), vendor_id),
        ).fetchall()


def resolve_invoice_number(invoice_no: str) -> str | None:
    with transaction() as conn:
        row = conn.execute(
            """SELECT invoice_id FROM audit.invoice_audit
               WHERE upper(invoice_number) = upper(%s) ORDER BY detected_at DESC LIMIT 1""",
            (invoice_no.strip(),),
        ).fetchone()
    return str(row["invoice_id"]) if row else None


# --------------------------------------------------------------------------- structured queries (RAG sql route)
def query_invoices_by_vendor(vendor_id: str, limit: int = 50) -> list[dict]:
    with transaction() as conn:
        return conn.execute(
            """SELECT invoice_number, vendor_id, invoice_date, currency, total_amount, recommendation
               FROM audit.invoice_audit WHERE upper(vendor_id) = upper(%s)
               ORDER BY invoice_date DESC NULLS LAST LIMIT %s""",
            (vendor_id, limit),
        ).fetchall()


def query_invoices_by_recommendation(recommendation: str, limit: int = 50) -> list[dict]:
    with transaction() as conn:
        return conn.execute(
            """SELECT invoice_number, vendor_id, invoice_date, currency, total_amount, recommendation
               FROM audit.invoice_audit WHERE recommendation = %s
               ORDER BY processed_at DESC NULLS LAST LIMIT %s""",
            (recommendation, limit),
        ).fetchall()


def query_counts_by_recommendation() -> list[dict]:
    with transaction() as conn:
        return conn.execute(
            """SELECT coalesce(recommendation, processing_status) AS outcome, count(*) AS invoices
               FROM audit.invoice_audit GROUP BY 1 ORDER BY 2 DESC"""
        ).fetchall()


def query_invoice_status(invoice_no: str) -> dict | None:
    with transaction() as conn:
        return conn.execute(
            """SELECT i.invoice_number, i.vendor_id, i.total_amount, i.currency, i.recommendation,
                      i.validation_status, i.processing_status,
                      (SELECT count(*) FROM audit.discrepancies d
                        WHERE d.run_id = (SELECT max(run_id) FROM audit.validation_runs r
                                          WHERE r.invoice_id = i.invoice_id)) AS discrepancy_count
               FROM audit.invoice_audit i WHERE upper(i.invoice_number) = upper(%s)
               ORDER BY i.detected_at DESC LIMIT 1""",
            (invoice_no.strip(),),
        ).fetchone()


# --------------------------------------------------------------------------- RAI guardrail audit trail
def record_guardrail_event(stage: str, rule: str, action: str, detail: str | None = None,
                           invoice_id: str | None = None) -> None:
    """One row per guardrail decision (blocked question, flagged invoice text, masked value...)."""
    with transaction() as conn:
        conn.execute(
            """INSERT INTO audit.guardrail_events (invoice_id, stage, rule, action, detail)
               VALUES (%s, %s, %s, %s, %s)""",
            (invoice_id, stage, rule, action, detail),
        )


# --------------------------------------------------------------------------- read-only lookups for MCP tools
def vendor_history(vendor_id: str, exclude_invoice_id: str | None = None) -> dict:
    """A vendor's audit track record: outcomes of its other invoices and, per discrepancy code, on how many of
    them it appeared in their latest completed run."""
    with transaction() as conn:
        outcomes = conn.execute(
            """SELECT coalesce(recommendation, processing_status) AS outcome, count(*) AS invoices
               FROM audit.invoice_audit
               WHERE upper(vendor_id) = upper(%s) AND invoice_id IS DISTINCT FROM %s::uuid
               GROUP BY 1 ORDER BY 2 DESC""",
            (vendor_id, exclude_invoice_id),
        ).fetchall()
        codes = conn.execute(
            """SELECT d.code, count(DISTINCT i.invoice_id) AS times
               FROM audit.discrepancies d
               JOIN audit.invoice_audit i ON i.invoice_id = d.invoice_id
               WHERE upper(i.vendor_id) = upper(%s) AND i.invoice_id IS DISTINCT FROM %s::uuid
                 AND d.run_id = (SELECT max(r.run_id) FROM audit.validation_runs r
                                 WHERE r.invoice_id = i.invoice_id AND r.completed_at IS NOT NULL)
               GROUP BY d.code ORDER BY 2 DESC, 1 LIMIT 5""",
            (vendor_id, exclude_invoice_id),
        ).fetchall()
    return {"vendor_id": vendor_id.upper(), "other_invoices": sum(int(o["invoices"]) for o in outcomes),
            "outcomes": {o["outcome"]: int(o["invoices"]) for o in outcomes},
            "frequent_discrepancies": {c["code"]: int(c["times"]) for c in codes}}


def latest_report_by_invoice_no(invoice_no: str) -> dict | None:
    """The latest completed audit of an invoice number: outcome, summary and discrepancies."""
    invoice_id = resolve_invoice_number(invoice_no)
    if invoice_id is None:
        return None
    run, issues = latest_run_with_discrepancies(invoice_id)
    loaded = load_invoice(invoice_id) or {}
    row = loaded.get("row", {})
    header = loaded.get("header", {})
    return {
        "invoice_no": row.get("invoice_number"), "vendor_id": row.get("vendor_id"),
        "vendor_name": row.get("vendor_name"), "total_amount": _text(row.get("total_amount")),
        "currency": row.get("currency"), "processing_status": row.get("processing_status"),
        "translation_confidence": _text(row.get("translation_confidence")),
        "recommendation": run.get("recommendation") if run else None,
        "validation_status": run.get("validation_status") if run else None,
        "summary": run.get("summary") if run else None,
        "discrepancies": [{"code": d["code"], "field": d["field_name"], "line": d["line_number"],
                           "invoice_value": d["invoice_value"], "erp_value": d["erp_value"],
                           "severity": d["severity"], "message": d.get("message")} for d in issues],
        # header and lines as extracted, for the ADK Invoice Assistant's questions
        "po_number": header.get("po_number"), "invoice_date": header.get("invoice_date"),
        "subtotal": header.get("subtotal"), "tax_amount": header.get("tax_amount"),
        "tax_rate_percent": header.get("tax_rate_percent"),
        "line_items": loaded.get("line_items", []),
    }


def _text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)
