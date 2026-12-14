"""Observability with Langfuse: traces of every agent step, tool call, model call and guardrail.

Tracing is switched on only when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set in .env
(Langfuse Cloud, or a self-hosted Langfuse at LANGFUSE_HOST). Without keys every helper here is
a no-op, and no network call is made.

What a trace looks like in Langfuse
  invoice.process  (agent)                      one per invoice run (workflow.process_file / revalidate)
    monitor, extract_pdf, translate, ...          one span per LangGraph agent (nodes/common.py)
      mcp: tools/call data_harvester, ...         one span per MCP tool call (the calling agent's side)
        tool: data_harvester                      the tool running in the MCP server, same trace
        llm: bedrock/amazon.nova-lite-v1:0        one generation per model call, with token usage
    guardrail: summary                            guardrail decisions
  rag.ask  (agent)                              one per question, with the RAG triad as scores

Rules that keep it safe
  - Everything sent is masked first (services/guardrails.mask_sensitive): no keys, card numbers,
    bank accounts, e-mail addresses or phone numbers leave the container.
  - Large inputs (invoice text) are truncated.
  - A Langfuse error is logged and ignored: observability can never break an audit.
"""
from __future__ import annotations

import contextlib
import functools
import logging
from typing import Any, Callable, Iterator

from config.settings import get_settings

log = logging.getLogger(__name__)
MAX_CHARS = 2000
_client: Any = None
_init_done = False


class _NoOp:
    """Stands in for a Langfuse observation when tracing is off (or failed)."""

    def update(self, **_: Any) -> "_NoOp":
        return self

    def end(self, **_: Any) -> None:
        return None

    def score(self, **_: Any) -> None:
        return None


NOOP = _NoOp()


def _mask(data: Any = None, **_: Any) -> Any:
    """Langfuse mask hook: applied to every input/output/metadata before export."""
    from services.guardrails import mask_sensitive

    if isinstance(data, str):
        return mask_sensitive(shorten(data), contact_details=True)[0]
    if isinstance(data, dict):
        return {k: _mask(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [_mask(v) for v in data]
    return data


def shorten(text: Any, limit: int = MAX_CHARS) -> Any:
    if isinstance(text, str) and len(text) > limit:
        return text[:limit] + f"… [{len(text) - limit} more characters]"
    return text


def client() -> Any:
    """The Langfuse client, created on first use; None when tracing is off."""
    global _client, _init_done
    if _init_done:
        return _client
    _init_done = True
    settings = get_settings()
    if not settings.langfuse_enabled:
        return None
    try:
        from langfuse import Langfuse

        _client = Langfuse(public_key=settings.langfuse_public_key, secret_key=settings.langfuse_secret_key,
                           host=settings.langfuse_host, environment=settings.langfuse_environment,
                           release="invoice-auditor-1.1", mask=_mask)
        log.info("Langfuse tracing enabled (%s)", settings.langfuse_host)
    except Exception as exc:  # noqa: BLE001
        log.warning("Langfuse tracing disabled: %s", exc)
        _client = None
    return _client


def enabled() -> bool:
    return client() is not None


def set_client(new_client: Any) -> None:
    """Tests: inject a fake client (or None to switch tracing off)."""
    global _client, _init_done
    _client, _init_done = new_client, True


@contextlib.contextmanager
def observe(name: str, as_type: str = "span", **fields: Any) -> Iterator[Any]:
    """Context manager for one observation (span, agent, tool, generation, guardrail, evaluator...).

    Yields an object with .update(...). Exceptions from the wrapped code propagate unchanged;
    exceptions from Langfuse itself are swallowed.
    """
    lf = client()
    if lf is None:
        yield NOOP
        return
    try:
        manager = lf.start_as_current_observation(name=name, as_type=as_type,
                                                  **{k: shorten(v) for k, v in fields.items() if v is not None})
        obs = manager.__enter__()
    except Exception as exc:  # noqa: BLE001
        log.debug("langfuse observation %s not started: %s", name, exc)
        yield NOOP
        return
    try:
        yield obs
    except BaseException as exc:
        try:
            obs.update(level="ERROR", status_message=f"{type(exc).__name__}: {exc}"[:500])
        except Exception:  # noqa: BLE001
            pass
        _exit(manager, type(exc), exc, exc.__traceback__)
        raise
    _exit(manager, None, None, None)


def trace_headers() -> dict[str, str]:
    """W3C trace context (traceparent) of the current span, sent with an MCP tool call so the tool's own
    span in the MCP server joins the calling agent's trace. Empty when tracing is off."""
    if client() is None:
        return {}
    try:
        from opentelemetry.propagate import inject

        carrier: dict[str, str] = {}
        inject(carrier)
        return carrier
    except Exception as exc:  # noqa: BLE001
        log.debug("trace context not injected: %s", exc)
        return {}


@contextlib.contextmanager
def attached_trace(headers: Any) -> Iterator[None]:
    """MCP server side: continue the caller's trace for the duration of one tool call."""
    token = None
    if client() is not None and headers:
        try:
            from opentelemetry import context as otel_context
            from opentelemetry.propagate import extract

            carrier = {k.lower(): v for k, v in dict(headers).items() if k.lower() in ("traceparent", "tracestate")}
            if carrier:
                token = otel_context.attach(extract(carrier))
        except Exception as exc:  # noqa: BLE001
            log.debug("trace context not attached: %s", exc)
    try:
        yield
    finally:
        if token is not None:
            try:
                from opentelemetry import context as otel_context

                otel_context.detach(token)
            except Exception:  # noqa: BLE001
                pass


def _exit(manager: Any, *exc_info: Any) -> None:
    try:
        manager.__exit__(*exc_info)
    except Exception as exc:  # noqa: BLE001
        log.debug("langfuse observation not closed: %s", exc)


def update(obs: Any, **fields: Any) -> None:
    try:
        obs.update(**{k: shorten(v) for k, v in fields.items()})
    except Exception as exc:  # noqa: BLE001
        log.debug("langfuse update failed: %s", exc)


def score(name: str, value: float | str, comment: str | None = None) -> None:
    """Attach a score (e.g. RAG triad answer_relevance) to the current trace."""
    lf = client()
    if lf is None or value is None:
        return
    try:
        lf.score_current_trace(name=name, value=value, comment=comment)
    except Exception as exc:  # noqa: BLE001
        log.debug("langfuse score failed: %s", exc)


def flush() -> None:
    lf = client()
    if lf is not None:
        try:
            lf.flush()
        except Exception as exc:  # noqa: BLE001
            log.debug("langfuse flush failed: %s", exc)


def _summarise(value: Any) -> Any:
    """A compact, JSON-friendly view of graph state for a span (long text cut short)."""
    if isinstance(value, dict):
        return {k: _summarise(v) for k, v in value.items() if k not in ("erp_snapshot",)}
    if isinstance(value, list):
        return [_summarise(v) for v in value[:20]]
    if isinstance(value, str):
        return shorten(value, 400)
    return value if isinstance(value, (int, float, bool)) or value is None else str(value)


def traced(name: str, as_type: str = "agent", input_keys: tuple[str, ...] = ()) -> Callable:
    """Decorator for a LangGraph node: one Langfuse observation per call, input = selected state keys,
    output = the keys the node returned."""

    def decorator(fn: Callable[[dict], dict]) -> Callable[[dict], dict]:
        @functools.wraps(fn)
        def wrapper(state: dict) -> dict:
            if client() is None:
                return fn(state)
            with observe(name, as_type=as_type, input=_summarise({k: state.get(k) for k in input_keys})) as obs:
                result = fn(state)
                update(obs, output=_summarise(result))
                return result

        return wrapper

    return decorator
