"""Helpers shared by the nodes."""
from __future__ import annotations

import functools
import logging
import os
from typing import Any, Callable

from services import observability
from state import InvoiceState

log = logging.getLogger("nodes")

NodeFn = Callable[[InvoiceState], dict[str, Any]]


def guarded(step: str) -> Callable[[NodeFn], NodeFn]:
    """Catch any exception in a node and turn it into state {'error', 'failed_step'}.

    The graph then routes to the `fail` node, which records the failure in the
    audit trail, instead of the whole run crashing with nothing recorded.
    Each call is also one "agent" observation in the Langfuse trace (when tracing is on).
    """

    def decorator(fn: NodeFn) -> NodeFn:
        @functools.wraps(fn)
        def wrapper(state: InvoiceState) -> dict[str, Any]:
            label = (state.get("file_name") or os.path.basename(state.get("file_path") or "")
                     or state.get("invoice_id") or "?")
            log.info("[%s] %s", step, label)
            try:
                with observability.observe(step, as_type="agent", metadata={"file": label}) as obs:
                    result = fn(state)
                    observability.update(obs, output=observability._summarise(result))
                    return result
            except Exception as exc:  # noqa: BLE001 - every failure must be recorded
                log.exception("[%s] failed for %s", step, label)
                return {"error": f"{type(exc).__name__}: {exc}", "failed_step": step}

        return wrapper

    return decorator
