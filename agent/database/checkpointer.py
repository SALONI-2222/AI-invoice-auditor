"""LangGraph checkpoints in PostgreSQL.

Both graphs (invoice processing and RAG questions) are compiled with one
PostgresSaver. It stores a checkpoint of the full graph state after EVERY
step, in the `langgraph` schema (tables checkpoints, checkpoint_blobs,
checkpoint_writes, checkpoint_migrations), keyed by thread_id:

    process-<uuid>                 one invoice's processing run (also in audit.invoice_audit.thread_id)
    revalidate-<invoice>-<hex>     one re-validation (also in audit.validation_runs.thread_id)
    ask-<uuid>                     one question to /ask

With durability="sync" each checkpoint is committed BEFORE the next step
starts, so after a crash a run continues from its last finished step
(workflow.resume_unfinished) instead of redoing OCR, translation and so on.
Checkpoints are the graph's working memory; the business record of every
decision is the `audit` schema.
"""
from __future__ import annotations

from typing import Any

DURABILITY = "sync"


def build_postgres_checkpointer():
    """Create the saver on the dedicated pool (autocommit, search_path=langgraph); setup() creates its tables."""
    from langgraph.checkpoint.postgres import PostgresSaver

    from database.connection import checkpoint_pool

    saver = PostgresSaver(checkpoint_pool())
    saver.setup()
    return saver


def durability_for(graph) -> dict[str, Any]:
    """invoke() kwargs: durability only applies when the graph has a checkpointer (LangGraph rejects it otherwise)."""
    return {"durability": DURABILITY} if getattr(graph, "checkpointer", None) else {}
