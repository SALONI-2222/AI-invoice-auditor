"""The LangGraph invoice processing workflow: wiring + the functions that run it.

    START --(mode)--> monitor --(file_type)--> extract_pdf | extract_docx | extract_image
                         |                          |
                         +--(duplicate/unsupported)-> END
                                                    v
          translate -> parse_fields -> fetch_erp -> data_validation -> business_validation -> report -> index -> END
    START --(mode=revalidate)--> load_for_revalidation --^
    any node error --> fail -> END

Compiled with the PostgreSQL checkpointer (database/checkpointer.py): a checkpoint of the state is
saved in the `langgraph` schema after every step, committed before the next step starts.
"""
from __future__ import annotations

import logging
import uuid
from typing import Any, Callable

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from database.checkpointer import durability_for
from services import observability
from nodes.business_validation import business_validation_node
from nodes.data_validation import data_validation_node
from nodes.extract_docx import extract_docx_node
from nodes.extract_image import extract_image_node
from nodes.extract_pdf import extract_pdf_node
from nodes.fail import fail_node
from nodes.fetch_erp import fetch_erp_node
from nodes.index import index_node
from nodes.load_for_revalidation import load_for_revalidation_node
from nodes.monitor import monitor_node
from nodes.parse_fields import parse_fields_node
from nodes.report import report_node
from nodes.translate import translate_node
from state import InvoiceState

EXTRACTOR_FOR_TYPE = {"pdf": "extract_pdf", "docx": "extract_docx", "image": "extract_image"}


def route_entry(state: InvoiceState) -> str:
    return "load_for_revalidation" if state.get("mode") == "revalidate" else "monitor"


def route_after_monitor(state: InvoiceState) -> str:
    if state.get("error"):
        return "fail"
    if state.get("skip_reason"):
        return "skip"
    return EXTRACTOR_FOR_TYPE.get(state["file_type"], "skip")  # unknown type: skip, never crash the watcher


def ok_or_fail(next_node: str) -> Callable[[InvoiceState], str]:
    def route(state: InvoiceState) -> str:
        return "fail" if state.get("error") else next_node

    return route


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    g = StateGraph(InvoiceState)
    g.add_node("monitor", monitor_node)
    g.add_node("extract_pdf", extract_pdf_node)
    g.add_node("extract_docx", extract_docx_node)
    g.add_node("extract_image", extract_image_node)
    g.add_node("translate", translate_node)
    g.add_node("parse_fields", parse_fields_node)
    g.add_node("fetch_erp", fetch_erp_node)
    g.add_node("load_for_revalidation", load_for_revalidation_node)
    g.add_node("data_validation", data_validation_node)
    g.add_node("business_validation", business_validation_node)
    g.add_node("report", report_node)
    g.add_node("index", index_node)
    g.add_node("fail", fail_node)

    g.add_conditional_edges(START, route_entry, ["monitor", "load_for_revalidation"])
    g.add_conditional_edges(
        "monitor",
        route_after_monitor,
        {"extract_pdf": "extract_pdf", "extract_docx": "extract_docx", "extract_image": "extract_image",
         "skip": END, "fail": "fail"},
    )
    chain = [
        ("extract_pdf", "translate"),
        ("extract_docx", "translate"),
        ("extract_image", "translate"),
        ("translate", "parse_fields"),
        ("parse_fields", "fetch_erp"),
        ("load_for_revalidation", "fetch_erp"),
        ("fetch_erp", "data_validation"),
        ("data_validation", "business_validation"),
        ("business_validation", "report"),
        ("report", "index"),
    ]
    for source, target in chain:
        g.add_conditional_edges(source, ok_or_fail(target), [target, "fail"])
    g.add_edge("index", END)
    g.add_edge("fail", END)
    return g.compile(checkpointer=checkpointer)




# --------------------------------------------------------------------------- running the graph
log = logging.getLogger(__name__)
RESULT_KEYS = ("invoice_id", "file_name", "skip_reason", "recommendation", "validation_status", "summary",
               "indexed", "error", "failed_step", "report_paths", "warnings", "run_id")





def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _summary(state: dict[str, Any]) -> dict[str, Any]:
    return {k: state.get(k) for k in RESULT_KEYS if state.get(k) is not None}


def process_file(graph, file_path: str) -> dict[str, Any]:
    """Run one new file through the whole pipeline (monitor -> ... -> index), checkpointing every step."""
    thread_id = f"process-{uuid.uuid4()}"
    with observability.observe("invoice.process", as_type="agent", input={"file": file_path},
                               metadata={"thread_id": thread_id}) as trace:
        state = graph.invoke(
            {"mode": "process", "file_path": file_path, "thread_id": thread_id, "warnings": []},
            config=_config(thread_id), **durability_for(graph),
        )
        result = {**_summary(state), "thread_id": thread_id}
        observability.update(trace, output=observability._summarise(result))
    observability.flush()
    log.info("processed %s -> %s", file_path, result.get("recommendation") or result.get("skip_reason")
             or result.get("error"))
    return result


def revalidate(graph, invoice_id: str) -> dict[str, Any]:
    """Re-run validation for a stored invoice with the auditor's corrections applied."""
    thread_id = f"revalidate-{invoice_id}-{uuid.uuid4().hex[:8]}"
    with observability.observe("invoice.revalidate", as_type="agent", input={"invoice_id": invoice_id},
                               metadata={"thread_id": thread_id}) as trace:
        state = graph.invoke(
            {"mode": "revalidate", "invoice_id": invoice_id, "thread_id": thread_id, "warnings": []},
            config=_config(thread_id), **durability_for(graph),
        )
        result = {**_summary(state), "thread_id": thread_id}
        observability.update(trace, output=observability._summarise(result))
    observability.flush()
    return result


def resume_unfinished(graph) -> list[dict[str, Any]]:
    """Finish runs that were interrupted (agent crashed or the container restarted mid-invoice).

    Each run continues from its LAST CHECKPOINT in PostgreSQL, so finished steps (OCR, translation,
    ...) are not repeated. Called once at startup, before the folder watcher starts.
    """
    from database import audit_repo  # local import keeps workflow.py importable without a database

    jobs: list[tuple[str, dict[str, Any] | None]] = []
    for row in audit_repo.list_unfinished():
        start = {"mode": "process", "file_path": row["file_path"], "thread_id": row["thread_id"], "warnings": []}
        jobs.append((row["thread_id"], start))
    for row in audit_repo.list_unfinished_revalidations():
        jobs.append((row["thread_id"], None))

    results = []
    for thread_id, start in jobs:
        config = _config(thread_id)
        snapshot = graph.get_state(config)
        try:
            if snapshot.next:
                log.info("resuming %s from its last checkpoint (next: %s)", thread_id, ", ".join(snapshot.next))
                state = graph.invoke(None, config=config, **durability_for(graph))
            elif not snapshot.values and start is not None:
                log.info("no checkpoint for %s; starting it again", thread_id)
                state = graph.invoke(start, config=config, **durability_for(graph))
            else:
                continue  # this thread already reached the end
            results.append({**_summary(state), "thread_id": thread_id, "resumed": True})
        except Exception:  # one broken run must not stop the others
            log.exception("could not resume %s", thread_id)
    return results


def checkpoint_history(graph, thread_id: str) -> list[dict[str, Any]]:
    """Every checkpoint LangGraph saved in PostgreSQL for one thread, oldest first."""
    snapshots = list(graph.get_state_history(_config(thread_id)))[::-1]
    history, previous_next = [], ()
    for snap in snapshots:
        step = snap.metadata.get("step", -1)
        history.append({
            "step": step,
            "completed": list(previous_next) if step >= 0 else [],
            "next": list(snap.next),
            "checkpoint_id": snap.config["configurable"]["checkpoint_id"],
            "created_at": snap.created_at,
        })
        previous_next = snap.next
    return history
