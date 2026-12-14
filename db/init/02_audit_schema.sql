-- =============================================================
-- Audit schema (owner: agent writes, streamlit-ui reads)
-- Loaded automatically by postgres from /docker-entrypoint-initdb.d
-- after 01_erp_schema.sql (files run in alphabetical order).
-- =============================================================

-- The LangGraph PostgreSQL checkpointer creates its own tables
-- (checkpoints, checkpoint_blobs, checkpoint_writes, ...) inside this schema.
CREATE SCHEMA IF NOT EXISTS langgraph;
CREATE SCHEMA IF NOT EXISTS audit;

-- One row per unique invoice file (by content checksum).
CREATE TABLE IF NOT EXISTS audit.invoice_audit (
    invoice_id             UUID PRIMARY KEY,
    file_path              VARCHAR(512) NOT NULL,          -- reference, never the file itself
    file_name              VARCHAR(255) NOT NULL,
    file_type              VARCHAR(16)  NOT NULL,          -- pdf | docx | image
    file_checksum          VARCHAR(64)  NOT NULL UNIQUE,   -- sha256, detects reprocessing
    processing_status      VARCHAR(32)  NOT NULL DEFAULT 'detected',
                           -- detected | extracted | translated | parsed | validated | reported | completed | failed
    failed_step            VARCHAR(64),
    error_message          TEXT,
    extraction_method      VARCHAR(32),                    -- pdfplumber | docx | tesseract
    raw_extracted_text     TEXT,                           -- full text, pre-translation
    translated_text        TEXT,
    source_language        VARCHAR(8),
    translation_confidence NUMERIC(4,3),
    invoice_number         VARCHAR(64),
    vendor_id              VARCHAR(64),
    vendor_name            VARCHAR(255),
    po_number              VARCHAR(64),
    invoice_date           DATE,
    currency               CHAR(3),
    subtotal_amount        NUMERIC(14,2),
    tax_amount             NUMERIC(14,2),
    tax_rate_percent       NUMERIC(6,3),
    total_amount           NUMERIC(14,2),
    validation_status      VARCHAR(32)
                           CHECK (validation_status IN ('passed','failed','partial')),
    recommendation         VARCHAR(32)
                           CHECK (recommendation IN ('approve','review','reject')),
    extracted_raw          JSONB NOT NULL DEFAULT '{}'::jsonb,  -- variable leftovers
    thread_id              VARCHAR(128),                   -- links to langgraph state
    indexed                BOOLEAN NOT NULL DEFAULT FALSE,
    detected_at            TIMESTAMPTZ NOT NULL DEFAULT now(),
    processed_at           TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS ix_invoice_vendor         ON audit.invoice_audit (vendor_id);
CREATE INDEX IF NOT EXISTS ix_invoice_recommendation ON audit.invoice_audit (recommendation);
CREATE INDEX IF NOT EXISTS ix_invoice_processed_at   ON audit.invoice_audit (processed_at);
CREATE INDEX IF NOT EXISTS ix_invoice_number         ON audit.invoice_audit (invoice_number);

-- Line items are rows, never an array inside the invoice row.
CREATE TABLE IF NOT EXISTS audit.invoice_line_items (
    id          BIGSERIAL PRIMARY KEY,
    invoice_id  UUID NOT NULL REFERENCES audit.invoice_audit(invoice_id) ON DELETE CASCADE,
    line_number INTEGER NOT NULL,
    item_code   VARCHAR(64),
    description TEXT,
    quantity    NUMERIC(12,3),
    unit_price  NUMERIC(14,4),
    line_total  NUMERIC(14,2),
    UNIQUE (invoice_id, line_number)
);
CREATE INDEX IF NOT EXISTS ix_lines_invoice ON audit.invoice_line_items (invoice_id);

-- Every detected file is recorded, including duplicates, unsupported types and failures.
CREATE TABLE IF NOT EXISTS audit.file_events (
    id            BIGSERIAL PRIMARY KEY,
    file_path     VARCHAR(512) NOT NULL,
    file_checksum VARCHAR(64),
    invoice_id    UUID REFERENCES audit.invoice_audit(invoice_id),
    event         VARCHAR(32) NOT NULL,   -- detected | duplicate | unsupported | failed | completed
    detail        TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_file_events_path ON audit.file_events (file_path, file_checksum);

-- One row per validation run (initial processing, and every re-validation after a human correction).
CREATE TABLE IF NOT EXISTS audit.validation_runs (
    run_id            BIGSERIAL PRIMARY KEY,
    invoice_id        UUID NOT NULL REFERENCES audit.invoice_audit(invoice_id),
    trigger           VARCHAR(16) NOT NULL CHECK (trigger IN ('initial','revalidation')),
    thread_id         VARCHAR(128),
    validation_status VARCHAR(32) CHECK (validation_status IN ('passed','failed','partial')),
    recommendation    VARCHAR(32) CHECK (recommendation IN ('approve','review','reject')),
    summary           TEXT,
    report_json       JSONB,
    report_json_path  VARCHAR(512),
    report_html_path  VARCHAR(512),
    started_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    completed_at      TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS ix_runs_invoice ON audit.validation_runs (invoice_id, run_id DESC);

-- One row per mismatched field, with both values and the deviation.
CREATE TABLE IF NOT EXISTS audit.discrepancies (
    id            BIGSERIAL PRIMARY KEY,
    invoice_id    UUID NOT NULL REFERENCES audit.invoice_audit(invoice_id),
    run_id        BIGINT NOT NULL REFERENCES audit.validation_runs(run_id),
    category      VARCHAR(16) NOT NULL CHECK (category IN ('data','business')),
    code          VARCHAR(48) NOT NULL,    -- e.g. unit_price_mismatch, missing_field
    field_name    VARCHAR(64) NOT NULL,
    line_number   INTEGER,
    invoice_value TEXT,
    erp_value     TEXT,
    deviation_pct NUMERIC,
    severity      VARCHAR(16) NOT NULL CHECK (severity IN ('low','medium','high','critical')),
    message       TEXT,
    detected_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_discrepancies_invoice ON audit.discrepancies (invoice_id, run_id);

-- Human corrections are INSERTs here; the original extraction is never overwritten.
CREATE TABLE IF NOT EXISTS audit.human_feedback (
    id             BIGSERIAL PRIMARY KEY,
    invoice_id     UUID NOT NULL REFERENCES audit.invoice_audit(invoice_id),
    field_name     VARCHAR(64) NOT NULL,   -- header field (e.g. total_amount) or line field (e.g. unit_price)
    line_number    INTEGER,                -- NULL for header fields
    original_value TEXT,
    corrected_value TEXT,
    comment        TEXT,
    corrected_by   VARCHAR(128) NOT NULL,
    corrected_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    revalidated    BOOLEAN NOT NULL DEFAULT FALSE
);
CREATE INDEX IF NOT EXISTS ix_feedback_invoice ON audit.human_feedback (invoice_id, corrected_at);

-- ---------------------------------------------------------------------------
-- Responsible AI guardrail decisions: every blocked question, flagged invoice
-- text, rejected summary or masked value. Written by the agent only.
-- (The agent also creates this table at startup on an existing volume:
--  agent/database/migrations.py.)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS audit.guardrail_events (
    id          BIGSERIAL PRIMARY KEY,
    invoice_id  UUID REFERENCES audit.invoice_audit(invoice_id) ON DELETE CASCADE,
    stage       VARCHAR(16) NOT NULL,   -- question | document | answer | summary | tool | adk
    rule        VARCHAR(48) NOT NULL,   -- prompt_injection | secret_request | masked | ...
    action      VARCHAR(16) NOT NULL,   -- blocked | flagged | redacted
    detail      TEXT,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_guardrail_events_created ON audit.guardrail_events (created_at DESC);
