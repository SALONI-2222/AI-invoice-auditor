"""Idempotent schema upgrades the agent applies at startup.

db/init/*.sql only runs on an EMPTY database volume. A team that already has data (and did not run
`docker compose down -v`) still gets the tables added in this version, because the agent, the only
writer of the audit schema, creates them here with IF NOT EXISTS. Running it twice changes nothing.
"""
from __future__ import annotations

import logging

from database.connection import transaction

log = logging.getLogger(__name__)

UPGRADES = [
    # v1.1: Responsible AI guardrail decisions (also in db/init/02_audit_schema.sql for new volumes)
    """CREATE TABLE IF NOT EXISTS audit.guardrail_events (
           id          BIGSERIAL PRIMARY KEY,
           invoice_id  UUID REFERENCES audit.invoice_audit(invoice_id) ON DELETE CASCADE,
           stage       VARCHAR(16) NOT NULL,   -- question | document | answer | summary | tool | adk
           rule        VARCHAR(48) NOT NULL,   -- prompt_injection | secret_request | masked | ...
           action      VARCHAR(16) NOT NULL,   -- blocked | flagged | redacted
           detail      TEXT,
           created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
       )""",
    "CREATE INDEX IF NOT EXISTS ix_guardrail_events_created ON audit.guardrail_events (created_at DESC)",
]


def apply() -> None:
    with transaction() as conn:
        for statement in UPGRADES:
            conn.execute(statement)
    log.info("audit schema up to date")
