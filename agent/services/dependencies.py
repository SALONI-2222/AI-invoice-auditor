"""Startup dependency gate.

Reliability rule: a service that cannot reach its dependencies must fail
clearly and immediately, not start in a broken state. Compose's
`depends_on: condition: service_healthy` handles ordering; this is the second
line of defence (and gives a readable error in `docker compose logs agent`).
"""
from __future__ import annotations

import logging
import time

import psycopg

from config.settings import get_settings
from services import cache, erp_client, ollama_check, vector_store

log = logging.getLogger(__name__)


def _postgres_ok() -> bool:
    try:
        with psycopg.connect(get_settings().postgres_conninfo, connect_timeout=3) as conn:
            conn.execute("SELECT 1 FROM information_schema.schemata WHERE schema_name = 'audit'").fetchone()
        return True
    except psycopg.Error as exc:
        log.debug("postgres not ready: %s", exc)
        return False


CHECKS = {
    "postgres": _postgres_ok,
    "qdrant": vector_store.ping,
    "redis": cache.ping,
    "mock-erp": erp_client.ping,
}


def active_checks() -> dict:
    """The four services always; the local Ollama server too when LLM_PROVIDER=ollama.

    (AWS Bedrock is not checked here: it is a cloud API, not part of the stack.)
    """
    if get_settings().llm_provider == "ollama":
        return {**CHECKS, "ollama": ollama_check.ping}
    return CHECKS


def check_all() -> dict[str, bool]:
    return {name: fn() for name, fn in active_checks().items()}


HINTS = {
    "ollama": "is Ollama running on the host? Start the Ollama app (or `ollama serve`) and check OLLAMA_BASE_URL",
}


def wait_for_dependencies(timeout_seconds: int) -> None:
    deadline = time.monotonic() + timeout_seconds
    status: dict[str, bool] = {}
    while time.monotonic() < deadline:
        status = check_all()
        if all(status.values()):
            log.info("all dependencies reachable: %s", ", ".join(status))
            if "ollama" in status:
                ollama_check.check_models_pulled()
            return
        log.info("waiting for: %s", ", ".join(k for k, ok in status.items() if not ok))
        time.sleep(2)
    missing = [k for k, ok in status.items() if not ok]
    hints = "".join(f" ({k}: {HINTS[k]})" for k in missing if k in HINTS)
    raise RuntimeError(f"dependencies unreachable after {timeout_seconds}s: {', '.join(missing)}{hints}")
