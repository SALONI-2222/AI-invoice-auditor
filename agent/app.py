"""FastAPI server for the agent container (long-running process on container port 8000).

Run:  uvicorn app:app --host 0.0.0.0 --port 8000

Startup order: logging -> rules -> dependency gate (+ Ollama models when LLM_PROVIDER=ollama) -> DB pools
-> schema upgrades -> checkpointer -> workflow + RAG graph -> Qdrant collection (auto re-index for a new
embedding model) -> MCP server (:8003) + A2A Insight Reporter (:8002) + A2A Invoice Assistant (:8004)
-> folder watcher (+ mail watcher).

Endpoints
  GET  /health                              liveness + dependency status
  POST /upload?file_name=…                  save an uploaded invoice in the incoming folder
  POST /process                             process one file already in the incoming folder
  POST /ask                                 natural-language question (SQL or RAG route, LLM_MODEL)
  POST /invoices/{invoice_id}/corrections   auditor corrections (INSERT into human_feedback) + re-validate
  POST /invoices/{invoice_id}/revalidate    re-run validation with existing corrections
  POST /invoices/{invoice_id}/assistant     question about one invoice for the Google ADK Invoice Assistant (A2A)
  POST /admin/reindex                       rebuild Qdrant from PostgreSQL
  POST /admin/resume                        finish interrupted runs from their last checkpoint
  GET  /invoices/{invoice_id}/checkpoints   every LangGraph checkpoint saved for this invoice
  GET  /checkpoints/{thread_id}             checkpoints of any run (process-, revalidate-, ask- threads)
  GET  /integrations                        A2A agent card, MCP tools and call counts, Langfuse, guardrails, models
  GET  /tools                               every agent tool, which agent uses it, and whether it is on MCP

The same container also runs three internal servers (services/sidecars.py, not published on the host):
  :8002  A2A server for the Google ADK Insight Reporter (agent card at /.well-known/agent-card.json)
  :8003  MCP server (/mcp) serving all 14 agent tools; every agent calls its tools through it
  :8004  A2A server for the Google ADK Invoice Assistant (agent card at /.well-known/agent-card.json)

Both graphs use LangGraph's PostgresSaver (tables in the `langgraph` schema) with durability="sync":
the checkpoint of every step is committed to PostgreSQL before the next step starts.
streamlit-ui calls these at http://agent:8000; it never writes to the database itself.
"""
from __future__ import annotations

import logging
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from config.logging_setup import setup_logging
from config.rules import get_prompts, get_rules
from config.settings import get_settings
from database import audit_repo, connection, migrations
from rag.graph import answer_question, build_rag_graph
from schemas.api import AskRequest, AssistantRequest, CorrectionsRequest, ProcessRequest
from services import (a2a_client, dependencies, guardrails, indexer, mcp_client, observability, sidecars,
                      vector_store)
from services.file_service import FILE_TYPES
from services.folder_watcher import FolderWatcher
from services.mail_watcher import MailWatcher, safe_filename
from tools import registry
from tools.mcp_server import published_tools
from database.checkpointer import build_postgres_checkpointer
from workflow import build_graph, checkpoint_history, process_file, resume_unfinished, revalidate

log = logging.getLogger("agent")
STATE: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    try:
        get_rules(), get_prompts()
        dependencies.wait_for_dependencies(settings.startup_dependency_timeout)
        connection.init_pools()
        migrations.apply()  # tables added after the first release, on an existing volume
        checkpointer = build_postgres_checkpointer()
        STATE["graph"] = build_graph(checkpointer)
        STATE["rag_graph"] = build_rag_graph(checkpointer)
        if vector_store.ensure_collection() and audit_repo.invoice_ids_for_index():
            # New embedding model (e.g. switched Bedrock <-> Ollama): fill its collection from PostgreSQL.
            log.info("new search index for %s: rebuilding it from PostgreSQL in the background",
                     settings.embedding_model)
            threading.Thread(target=indexer.rebuild_all, name="reindex", daemon=True).start()
    except Exception:
        log.exception("startup failed, exiting")
        sys.exit(1)  # fail clearly instead of serving in a broken state
    registry.load_all()
    STATE["sidecars"] = sidecars.start_configured()  # optional: the pipeline works without them
    if settings.mail_enabled:
        if settings.mail_imap_host and settings.mail_username and settings.mail_password:
            STATE["mail"] = MailWatcher()
            STATE["mail"].start()
        else:
            log.warning("MAIL_ENABLED=true but MAIL_IMAP_HOST / MAIL_USERNAME / MAIL_PASSWORD are not all set")
    if settings.enable_watcher:
        watcher = FolderWatcher(lambda path: process_file(STATE["graph"], path), settings.incoming_dir,
                                settings.poll_interval_seconds, settings.file_settle_seconds,
                                on_start=lambda: resume_unfinished(STATE["graph"]))
        watcher.start()
        STATE["watcher"] = watcher
    log.info("agent ready")
    yield
    if "watcher" in STATE:
        STATE["watcher"].stop()
    if "mail" in STATE:
        STATE["mail"].stop()
    sidecars.stop_all()
    observability.flush()
    connection.close_pools()


app = FastAPI(title="AI Invoice Auditor - agent", version="1.0", lifespan=lifespan)


@app.get("/health")
def health() -> JSONResponse:
    checks = dependencies.check_all()
    core_ok = checks["postgres"] and checks["qdrant"]  # redis is a cache: degraded, not down
    settings = get_settings()
    return JSONResponse(status_code=200 if core_ok else 503,
                        content={"status": "ok" if core_ok else "degraded", "dependencies": checks,
                                 "llm": {"provider": settings.llm_provider, "model": settings.llm_model,
                                         "embedding_model": settings.embedding_model}})


@app.post("/process")
def process(req: ProcessRequest) -> dict[str, Any]:
    incoming = Path(get_settings().incoming_dir).resolve()
    path = (incoming / req.file_name).resolve()
    if incoming not in path.parents or not path.is_file():
        raise HTTPException(404, "file not found in the incoming folder")
    return process_file(STATE["graph"], str(path))


@app.post("/upload")
async def upload(file_name: str, request: Request) -> dict[str, Any]:
    """Save an invoice uploaded in the UI into the incoming folder; the folder watcher audits it within seconds.
    The request body is the file itself (raw bytes)."""
    settings = get_settings()
    name = safe_filename(file_name)
    if Path(name).suffix.lower() not in FILE_TYPES:
        raise HTTPException(415, f"unsupported file type; use one of {', '.join(sorted(FILE_TYPES))}")
    data = await request.body()
    if not data:
        raise HTTPException(400, "the file is empty")
    if len(data) > settings.mail_max_attachment_mb * 1024 * 1024:
        raise HTTPException(413, f"the file is larger than {settings.mail_max_attachment_mb:g} MB")
    folder = Path(settings.incoming_dir)
    target = folder / name
    if target.exists():  # never overwrite a file already in the folder
        target = folder / f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}_{name}"
    temp = folder / f".{target.name}.part"  # hidden: the watcher ignores it until the rename
    try:
        temp.write_bytes(data)
        temp.replace(target)
    except OSError as exc:  # usually the bind-mounted folder is not writable by the container user
        log.error("upload of %s failed: %s", name, exc)
        raise HTTPException(500, f"cannot save the file in the incoming folder ({exc.strerror or exc}). On the host, "
                                 "in the project folder, run: sudo chmod -R a+rwX data/incoming data/reports") from exc
    log.info("uploaded from the UI: %s (%d bytes)", target.name, len(data))
    return {"saved": target.name}


@app.post("/ask")
def ask(req: AskRequest) -> dict[str, Any]:
    """Answer a question about processed invoices. Returns the answer, its sources, the RAG triad score,
    how many attempts it took, and low_confidence=true if no attempt scored above the threshold."""
    return answer_question(STATE["rag_graph"], req.question, req.invoice_id, req.invoice_no)


@app.post("/invoices/{invoice_id}/corrections")
def add_corrections(invoice_id: UUID, req: CorrectionsRequest) -> dict[str, Any]:
    invoice_id = str(invoice_id)
    saved = []
    try:
        for c in req.corrections:
            saved.append(audit_repo.insert_feedback(invoice_id, c.field_name, c.corrected_value, req.corrected_by,
                                                    c.line_number, c.comment))
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    result: dict[str, Any] = {"saved": len(saved)}
    if req.revalidate:
        result["revalidation"] = revalidate(STATE["graph"], invoice_id)
    return result


@app.post("/invoices/{invoice_id}/revalidate")
def revalidate_invoice(invoice_id: UUID) -> dict[str, Any]:
    invoice_id = str(invoice_id)
    if audit_repo.load_invoice(invoice_id) is None:
        raise HTTPException(404, "invoice not found")
    return revalidate(STATE["graph"], invoice_id)


@app.post("/invoices/{invoice_id}/assistant")
def ask_assistant(invoice_id: UUID, req: AssistantRequest) -> dict[str, Any]:
    """Question about one invoice for the Google ADK Invoice Assistant. The question is checked first
    (a blocked question never reaches a model), then sent over A2A; the agent looks the answer up with
    MCP tools. Returns the answer, the MCP tools it used and how long it took."""
    invoice_id = str(invoice_id)
    loaded = audit_repo.load_invoice(invoice_id)
    if loaded is None:
        raise HTTPException(404, "invoice not found")
    agent = {"name": "invoice_assistant", "framework": "Google ADK", "protocol": "A2A",
             "url": get_settings().a2a_assistant_url}
    check = guardrails.check_question(req.question)
    if not check.allowed:
        guardrails.record("question", check, invoice_id=invoice_id)
        return {"answer": None, "blocked": True, "guardrail": check.as_dict(), "tools": [], "agent": agent}
    header = loaded["header"]
    result = a2a_client.ask_assistant({
        "invoice_id": invoice_id, "invoice_no": header.get("invoice_no"), "vendor_id": header.get("vendor_id"),
        "po_number": header.get("po_number"), "question": check.text})
    if result is None:
        raise HTTPException(503, "The Google ADK Invoice Assistant did not answer over A2A. "
                                 "See: docker compose logs agent | grep -i assistant")
    run, _ = audit_repo.latest_run_with_discrepancies(invoice_id)
    verdict = guardrails.check_assistant_answer(result["answer"], (run or {}).get("recommendation"))
    if not verdict.allowed:
        guardrails.record("answer", verdict, invoice_id=invoice_id)
        return {"answer": None, "blocked": True, "guardrail": verdict.as_dict(), "tools": result["tools"],
                "seconds": result["seconds"], "agent": agent}
    if verdict.flags:
        guardrails.record("answer", verdict.flags, invoice_id=invoice_id)
    return {"answer": verdict.text, "blocked": False, "guardrail": verdict.as_dict(), "tools": result["tools"],
            "seconds": result["seconds"], "agent": agent}


@app.post("/admin/reindex")
def reindex() -> dict[str, int]:
    return indexer.rebuild_all()


@app.post("/admin/resume")
def resume() -> dict[str, Any]:
    """Finish any interrupted processing / re-validation runs from their last saved checkpoint."""
    results = resume_unfinished(STATE["graph"])
    return {"resumed": len(results), "runs": results}


@app.get("/invoices/{invoice_id}/checkpoints")
def invoice_checkpoints(invoice_id: UUID) -> dict[str, Any]:
    """The processing run and every re-validation of one invoice, step by step, as saved in PostgreSQL."""
    threads = audit_repo.thread_ids_for_invoice(str(invoice_id))
    if not threads:
        raise HTTPException(404, "invoice not found")
    return {"invoice_id": str(invoice_id),
            "threads": {t: checkpoint_history(STATE["graph"], t) for t in threads}}


@app.get("/checkpoints/{thread_id}")
def thread_checkpoints(thread_id: str) -> dict[str, Any]:
    graph = STATE["rag_graph"] if thread_id.startswith("ask-") else STATE["graph"]
    history = checkpoint_history(graph, thread_id)
    if not history:
        raise HTTPException(404, "no checkpoints for this thread")
    return {"thread_id": thread_id, "checkpoints": history}


@app.get("/tools")
def tools() -> dict[str, Any]:
    """Every agent tool (spec names), which agent uses it, and whether it is published on the MCP server."""
    return {"tools": registry.catalog()}


def _card_summary(card: dict[str, Any] | None) -> dict[str, Any] | None:
    if card is None:
        return None
    interfaces = card.get("supportedInterfaces", [])
    return {"name": card.get("name"), "description": card.get("description"),
            "url": card.get("url") or next((i.get("url") for i in interfaces), None),
            "protocol": next((f"A2A {i.get('protocolVersion')} {i.get('protocolBinding')}" for i in interfaces), None),
            "version": card.get("version"),
            "skills": [s.get("name") or s.get("id") for s in card.get("skills", [])]}


@app.get("/integrations")
def integrations() -> dict[str, Any]:
    """Live status of the agentic integrations, for the System page and the demo."""
    settings = get_settings()
    running = sidecars.running()
    card = a2a_client.agent_card() if settings.a2a_enabled else None
    assistant_on = settings.a2a_enabled and settings.a2a_assistant_enabled
    assistant_card = a2a_client.agent_card(settings.a2a_assistant_url) if assistant_on else None
    return {
        "a2a": {"enabled": settings.a2a_enabled, "running": running.get("a2a", False),
                "url": settings.a2a_reporter_url, "agent_card": _card_summary(card),
                "assistant": {"enabled": assistant_on, "running": running.get("a2a-assistant", False),
                              "url": settings.a2a_assistant_url, "agent_card": _card_summary(assistant_card)}},
        "mcp": {"enabled": settings.mcp_enabled, "running": running.get("mcp", False), "url": settings.mcp_url,
                "tools": published_tools(), "tools_via_mcp": settings.tools_via_mcp,
                "client": mcp_client.stats()},
        "langfuse": {"enabled": settings.langfuse_enabled, "host": settings.langfuse_host if
                     settings.langfuse_enabled else None},
        "guardrails": {"enabled": guardrails.enabled()},
        "models": {"llm": settings.llm_model, "reasoning": settings.reasoning_model,
                   "translation": settings.translation_model, "rag": settings.rag_model,
                   "vision": settings.vision_model, "embedding": settings.embedding_model},
        "mail_intake": {"enabled": settings.mail_enabled, "running": "mail" in STATE},
    }

