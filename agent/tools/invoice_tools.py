"""Tools of the invoice-processing agents (names and roles from the spec). All are served by the MCP
server and every agent calls them over MCP (tools/call); see tools/registry.py.

  Tool                     Used by (agent, over MCP)            Read-only  What it does
  Invoice-Watcher Tool     Invoice-Monitor agent (monitor.py)   yes   file fingerprint and type
  Data Harvester Tool      Extractor agent (extract_*.py)       yes   text from PDF / Word / scan (+ vision fallback)
  Lang-Bridge Tool         Translation agent (translate.py)     yes   language detection + translation to English
  Data Validation Tool     Invoice Data Validation agent        yes   completeness, types, currency, arithmetic
  ERP Lookup Tool          ERP fetch step (fetch_erp.py) for    yes   one PO / vendor / SKU record from mock-erp
                           Business Validation, ADK agents
  Business Validation Tool Business Validation agent            yes   invoice vs PO, vendor and SKU master
  Insight Reporter Tool    Reporting agent (report.py)          yes   decision, reasons, data gaps for the report
  Vendor History Tool      ADK Insight Reporter, ADK Invoice    yes   a vendor's past outcomes and frequent issues
                           Assistant
  Invoice Report Tool      ADK Insight Reporter, ADK Invoice    yes   the latest stored audit of an invoice number,
                           Assistant                                  with its header and line items

The functions under the tools are unchanged services (services/*.py); the tools give each agent a
named, discoverable, traced and guard-railed interface to them.
"""
from __future__ import annotations

import re
import uuid
from typing import Any

from config.rules import get_rules
from config.settings import get_settings
from database import audit_repo
from services import erp_client
from services.business_checks import run_business_checks
from services.data_checks import run_data_checks
from services.decision import decide
from services.docx_extractor import extract_docx
from services.file_service import detect_file_type, sha256_file
from services.ocr import ocr_image
from services.pdf_extractor import extract_pdf
from services.translation import to_english
from services.vision import transcribe_image
from tools.registry import ToolGuardrailError, agent_tool, require_incoming_path

ID_PATTERN = re.compile(r"^[A-Za-z]{2,10}[\s_\-.]*\d{1,8}$")
INVOICE_NO_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9\-_/.]{1,40}$")


@agent_tool("invoice_watcher", "Invoice-Watcher Tool",
            "Fingerprints an invoice file in the incoming folder: file name, sha256 content checksum and file "
            "type (pdf, docx, image or unsupported). The checksum is how already-audited invoices are skipped.",
            agent="Invoice-Monitor agent")
def invoice_watcher(file_path: str) -> dict[str, Any]:
    path = require_incoming_path(file_path)
    return {"file_name": path.name, "checksum": sha256_file(path), "file_type": detect_file_type(path)}


@agent_tool("data_harvester", "Data Harvester Tool",
            "Extracts the full text of an invoice from a PDF (text layer, OCR for scans), a Word file "
            "(paragraphs and tables) or a scanned image (Tesseract OCR in English, Spanish and German, with a "
            "vision-model fallback when OCR finds almost nothing).",
            agent="Extractor agent", uses_llm=True)
def data_harvester(file_path: str, file_type: str) -> dict[str, str]:
    path = str(require_incoming_path(file_path))
    if file_type == "pdf":
        text, method = extract_pdf(path)
    elif file_type == "docx":
        text, method = extract_docx(path)
    elif file_type == "image":
        text, method = ocr_image(path), "tesseract"
        if len(text.strip()) < get_settings().vision_min_ocr_chars:
            vision_text = transcribe_image(path)
            if len(vision_text.strip()) > len(text.strip()):
                text, method = vision_text, "vision-llm"
    else:
        raise ToolGuardrailError(f"unsupported file type {file_type!r}")
    return {"text": text, "method": method}


@agent_tool("lang_bridge", "Lang-Bridge Tool",
            "Detects the language of extracted invoice text and translates it into English (numbers, codes and "
            "dates kept exactly), returning the English text and a translation confidence between 0 and 1.",
            agent="Translation agent", uses_llm=True)
def lang_bridge(text: str, label: str = "") -> dict[str, Any]:
    return to_english(text, label)


@agent_tool("data_validator", "Data Validation Tool",
            "Validates extracted invoice data against the dynamic rules in rules.yaml: required fields, data "
            "types, accepted currency, and the invoice's own arithmetic (line totals, subtotal, tax, total). "
            "Returns one discrepancy per problem.",
            agent="Invoice Data Validation agent")
def data_validator(invoice: dict[str, Any], line_items: list[dict[str, Any]],
                   extras: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    return run_data_checks(invoice, line_items, extras or {}, get_rules())


@agent_tool("erp_lookup", "ERP Lookup Tool",
            "Looks up one record in the enterprise system through the mock-erp HTTP API: kind 'po' (purchase "
            "order with its line items), 'vendor' (vendor master) or 'sku' (SKU master with GST rate). Returns "
            "null when the record does not exist.",
            agent="Business Validation agent / ADK Insight Reporter / ADK Invoice Assistant")
def erp_lookup(kind: str, record_id: str) -> dict[str, Any] | None:
    record_id = (record_id or "").strip()
    if not ID_PATTERN.match(record_id):
        raise ToolGuardrailError(f"{record_id!r} does not look like an ERP id")
    lookups = {"po": erp_client.get_purchase_order, "vendor": erp_client.get_vendor, "sku": erp_client.get_sku}
    if kind not in lookups:
        raise ToolGuardrailError("kind must be 'po', 'vendor' or 'sku'")
    return lookups[kind](record_id)


@agent_tool("business_validator", "Business Validation Tool",
            "Cross-verifies invoice data against enterprise records (purchase order lines, vendor master, SKU "
            "master): vendor, currency, item on the PO, unit price, quantity and GST within the tolerances in "
            "rules.yaml. Returns one discrepancy per mismatched field with both values and the deviation.",
            agent="Business Validation agent")
def business_validator(invoice: dict[str, Any], line_items: list[dict[str, Any]],
                       erp: dict[str, Any]) -> list[dict[str, Any]]:
    return run_business_checks(invoice, line_items, erp, get_rules())


@agent_tool("insight_reporter", "Insight Reporter Tool",
            "Turns the discrepancies of an audit into the report's findings: the recommendation (approve, review "
            "or reject) from the rules, the reasons, the missing fields (data gaps) and the translation "
            "confidence check.",
            agent="Reporting agent")
def insight_reporter(discrepancies: list[dict[str, Any]],
                     translation_confidence: float | None = None) -> dict[str, Any]:
    decision = decide(discrepancies, translation_confidence, get_rules())
    return {
        **decision,
        "missing_fields": sorted({i["field_name"] for i in discrepancies if i.get("code") == "missing_field"}),
        "discrepancy_count": len(discrepancies),
        "by_severity": {s: sum(1 for i in discrepancies if i.get("severity") == s)
                        for s in ("critical", "high", "medium", "low")},
        "translation_confidence": translation_confidence,
    }


@agent_tool("vendor_history", "Vendor History Tool",
            "A vendor's audit track record from the audit trail: outcomes of its other invoices and its most "
            "frequent discrepancy types. Use it to say whether a problem is recurring.",
            agent="ADK Insight Reporter / ADK Invoice Assistant", framework="Google ADK (via MCP)")
def vendor_history(vendor_id: str, exclude_invoice_id: str | None = None) -> dict[str, Any]:
    vendor_id = (vendor_id or "").strip()
    if not ID_PATTERN.match(vendor_id):
        raise ToolGuardrailError(f"{vendor_id!r} does not look like a vendor id")
    try:  # models sometimes pass the invoice NUMBER here; anything that is not an invoice id is ignored
        exclude = str(uuid.UUID(str(exclude_invoice_id))) if exclude_invoice_id else None
    except ValueError:
        exclude = None
    return audit_repo.vendor_history(vendor_id, exclude)


@agent_tool("invoice_report", "Invoice Report Tool",
            "The latest stored audit of an invoice number: recommendation, summary, translation confidence, "
            "header (PO number, date, amounts), line items and discrepancies. Returns null if the invoice number "
            "is unknown.",
            agent="ADK Insight Reporter / ADK Invoice Assistant", framework="Google ADK (via MCP)")
def invoice_report(invoice_no: str) -> dict[str, Any] | None:
    invoice_no = (invoice_no or "").strip()
    if not INVOICE_NO_PATTERN.match(invoice_no):
        raise ToolGuardrailError(f"{invoice_no!r} does not look like an invoice number")
    return audit_repo.latest_report_by_invoice_no(invoice_no)

