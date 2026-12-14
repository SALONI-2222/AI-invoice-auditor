"""Reporting agent (LangGraph). Tools: Insight Reporter Tool; summary from the Google ADK agent over A2A.

1. The recommendation is rule-based (Insight Reporter Tool -> services/decision.py), so it is
   explainable and no model can change it.
2. The human-readable summary is written by the Google ADK Insight Reporter, reached over the
   Agent-to-Agent protocol (services/a2a_client.py). If A2A is off or fails, LLM_MODEL writes it
   directly; if that fails too, a template is used.
3. RAI guardrail: whichever summary comes back must state the rule-based recommendation and must not
   claim a different one (services/guardrails.check_summary); otherwise the next writer is used.
4. Writes the outcome to PostgreSQL (system of record) and the JSON, HTML and CSV report files to the
   reports volume.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from config.rules import build_messages, get_rules
from config.settings import get_settings
from database import audit_repo
from nodes.common import guarded
from services import a2a_client, guardrails
from services.llm import LLMError, complete
from services.report_writer import write_reports
from state import InvoiceState
from tools.invoice_tools import insight_reporter

log = logging.getLogger(__name__)
FACT_KEYS = ("invoice", "discrepancies", "missing_fields", "recommendation", "reasons", "translation_confidence")


def fallback_summary(recommendation: str, issues: list[dict]) -> str:
    if not issues:
        return f"No discrepancies were found. Recommendation: {recommendation}."
    top = "; ".join(i["message"] for i in issues[:3])
    return f"{len(issues)} discrepancy(ies) found. Recommendation: {recommendation}. Main issues: {top}."


def _facts(report: dict[str, Any]) -> dict[str, Any]:
    facts = {k: report[k] for k in FACT_KEYS}
    facts["invoice_id"] = report["invoice_id"]
    facts["source_language"] = report.get("source_language")
    return facts


def _llm_summary(facts: dict[str, Any]) -> str:
    try:
        audit_json = json.dumps({k: facts[k] for k in ("invoice", "discrepancies", "recommendation", "reasons",
                                                       "translation_confidence")}, ensure_ascii=False, default=str)
        return complete(get_settings().reasoning_model, build_messages("report_summary", audit_json=audit_json),
                        max_tokens=400)
    except LLMError as exc:
        log.warning("summary LLM failed, using template: %s", exc)
        return ""


def write_summary(report: dict[str, Any], invoice_id: str) -> tuple[str, str]:
    """Returns (summary, who wrote it): 'adk-a2a', 'llm' or 'template'."""
    facts = _facts(report)
    writers = (("adk-a2a", lambda: a2a_client.request_summary(facts)), ("llm", lambda: _llm_summary(facts)))
    for source, write in writers:
        text = (write() or "").strip()
        if not text:
            continue
        verdict = guardrails.check_summary(text, report["recommendation"])
        if verdict.allowed:
            if verdict.flags:
                guardrails.record("summary", verdict.flags, invoice_id=invoice_id)
            log.info("summary written by %s", source)
            return verdict.text or text, source
        guardrails.record("summary", verdict, invoice_id=invoice_id, action="flagged")
        log.warning("%s summary rejected by guardrail: %s", source, verdict.message)
    log.info("summary written by template")
    return fallback_summary(report["recommendation"], report["discrepancies"]), "template"


@guarded("report")
def report_node(state: InvoiceState) -> dict[str, Any]:
    rules = get_rules()
    invoice_id, run_id = state["invoice_id"], state["run_id"]
    issues = list(state.get("data_issues", [])) + list(state.get("business_issues", []))
    confidence = state.get("translation_confidence")
    insight = insight_reporter(issues, confidence)

    report: dict[str, Any] = {
        "invoice_id": invoice_id,
        "run_id": run_id,
        "trigger": state.get("trigger", "initial"),
        "file_name": state.get("file_name"),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "invoice": state.get("invoice", {}),
        "line_items": state.get("line_items", []),
        "source_language": state.get("source_language"),
        "translation_confidence": confidence if rules.get("reporting", {}).get(
            "include_translation_confidence", True) else None,
        "discrepancies": issues,
        "missing_fields": insight["missing_fields"],
        "recommendation": insight["recommendation"],
        "validation_status": insight["validation_status"],
        "reasons": insight["reasons"],
        "warnings": state.get("warnings", []),
        "erp_snapshot": state.get("erp"),  # the exact ERP records this decision was based on
    }
    report["summary"], report["summary_source"] = write_summary(report, invoice_id)

    paths = write_reports(report)
    report["report_files"] = paths
    audit_repo.complete_run(invoice_id, run_id, insight["validation_status"], insight["recommendation"],
                            report["summary"], report, paths["json"], paths["html"])
    if state.get("trigger") == "revalidation":
        audit_repo.mark_feedback_revalidated(invoice_id)
    return {
        "validation_status": insight["validation_status"],
        "recommendation": insight["recommendation"],
        "reasons": insight["reasons"],
        "summary": report["summary"],
        "report_paths": paths,
    }
