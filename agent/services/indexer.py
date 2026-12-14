"""Builds the RAG index FROM PostgreSQL.

Both the pipeline's index node and the /admin/reindex endpoint use this module,
and both read their input from PostgreSQL, never from files or graph state.
That is what makes Qdrant a derived store: delete its volume and
`rebuild_all()` re-chunks, re-embeds and repopulates without any OCR or
re-reading a single invoice.
"""
from __future__ import annotations

import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import get_settings
from database import audit_repo
from services import vector_store
from services.embeddings import embed_texts

log = logging.getLogger(__name__)


def _splitter() -> RecursiveCharacterTextSplitter:
    settings = get_settings()
    return RecursiveCharacterTextSplitter(
        chunk_size=settings.rag_chunk_chars, chunk_overlap=settings.rag_chunk_overlap
    )


def build_report_text(row: dict, run: dict | None, issues: list[dict]) -> str:
    """Plain-English version of the latest audit outcome, used as the 'report' source for RAG."""
    lines = [
        f"Audit report for invoice {row.get('invoice_number') or 'UNKNOWN'} "
        f"from vendor {row.get('vendor_id') or 'UNKNOWN'} ({row.get('vendor_name') or 'name unknown'}), "
        f"PO {row.get('po_number') or 'none'}, dated {row.get('invoice_date') or 'unknown'}, "
        f"total {row.get('total_amount')} {row.get('currency') or ''}.",
    ]
    if run:
        lines.append(
            f"Recommendation: {run.get('recommendation')}. Validation status: {run.get('validation_status')}. "
            f"Run type: {run.get('trigger')}."
        )
        if run.get("summary"):
            lines.append(f"Summary: {run['summary']}")
    if row.get("translation_confidence") is not None:
        lines.append(
            f"Source language {row.get('source_language')}, translation confidence {row['translation_confidence']}."
        )
    if issues:
        lines.append(f"{len(issues)} discrepancies were found:")
        for issue in issues:
            where = f" on line {issue['line_number']}" if issue.get("line_number") else ""
            lines.append(
                f"- {issue['code']} ({issue['severity']}) for {issue['field_name']}{where}: "
                f"invoice value {issue.get('invoice_value')}, ERP value {issue.get('erp_value')}, "
                f"deviation {issue.get('deviation_pct')}%. {issue.get('message') or ''}".strip()
            )
    else:
        lines.append("No discrepancies were found.")
    return "\n".join(lines)


def index_invoice(invoice_id: str, sources: tuple[str, ...] = ("invoice", "report")) -> int:
    """(Re)index one invoice. Returns the number of chunks written."""
    loaded = audit_repo.load_invoice(invoice_id)
    if loaded is None:
        raise KeyError(f"invoice {invoice_id} not found")
    row = loaded["row"]
    run, issues = audit_repo.latest_run_with_discrepancies(invoice_id)

    texts: dict[str, str] = {}
    if "invoice" in sources:
        texts["invoice"] = row.get("translated_text") or row.get("raw_extracted_text") or ""
    if "report" in sources:
        texts["report"] = build_report_text(row, run, issues)

    vendor = row.get("vendor_id") or ""
    language = row.get("source_language") or ""
    label = f"[invoice {row.get('invoice_number') or row['file_name']} | vendor {vendor or 'unknown'}]"
    vector_store.ensure_collection()
    written = 0
    for source_type, text in texts.items():
        if not text.strip():
            continue
        chunks = [f"{label} {chunk}" for chunk in _splitter().split_text(text)]
        vectors = embed_texts(chunks)
        vector_store.delete_points(invoice_id, source_type)  # drop stale chunks (e.g. old report)
        vector_store.upsert(
            [
                (
                    vector_store.point_id(invoice_id, source_type, i),
                    vec,
                    {
                        "invoice_id": invoice_id,
                        "invoice_no": row.get("invoice_number"),
                        "chunk_text": chunk,
                        "source_type": source_type,
                        "vendor": vendor,
                        "language": language,
                        "chunk_index": i,
                    },
                )
                for i, (chunk, vec) in enumerate(zip(chunks, vectors))
            ]
        )
        written += len(chunks)
    return written


def rebuild_all() -> dict[str, int]:
    """Rebuild the whole Qdrant collection from PostgreSQL (used after losing the Qdrant volume)."""
    vector_store.ensure_collection()
    invoices, chunks, failed = 0, 0, 0
    for invoice_id in audit_repo.invoice_ids_for_index():
        try:
            chunks += index_invoice(invoice_id)
            audit_repo.set_indexed_flag(invoice_id, True)
            invoices += 1
        except Exception:  # keep going; one bad invoice must not stop the rebuild
            log.exception("re-index failed for %s", invoice_id)
            failed += 1
    return {"invoices": invoices, "chunks": chunks, "failed": failed}
