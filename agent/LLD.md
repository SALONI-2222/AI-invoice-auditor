# Agent service: low-level design

The `agent` container runs the invoice **processing graph** behind a FastAPI server on container port 8000. It turns an invoice file into a validated, reported, indexed audit record stored in PostgreSQL.

A second LangGraph workflow, the **question graph** (`rag/`), answers auditor questions from the Qdrant index that the pipeline's `index` node writes (section 1b).

It is the **only service that writes application data**. It reads ERP data only through `mock-erp` over HTTP.

The container also runs three internal servers (section 14): the **A2A** servers of the two Google ADK agents, the Insight Reporter (port 8002) and the Invoice Assistant (port 8004), and the **MCP** server that serves all 14 agent tools (port 8003). Every tool call of every agent goes through the MCP server.

**Model provider.** Every LLM call goes through LiteLLM to `LLM_MODEL`. With `LLM_PROVIDER=bedrock` (default) that is Amazon Nova Lite, with Titan embeddings. With `LLM_PROVIDER=ollama` it is a local model served by Ollama on the host, e.g. a Mac: `qwen2.5:7b` with `bge-m3` embeddings. Where the diagrams below say *Nova Lite*, read *`LLM_MODEL`*.

---

## 1. Processing workflow

```mermaid
flowchart TD
    S((START)) -->|mode=process| M[monitor<br/>checksum + dedupe + route]
    S -->|mode=revalidate| L[load_for_revalidation<br/>stored values + human corrections]
    M -->|pdf| EP[extract_pdf<br/>pdfplumber, OCR fallback]
    M -->|docx| ED[extract_docx]
    M -->|png/jpg/tif| EI[extract_image<br/>Tesseract]
    M -->|duplicate / already processed / unsupported| E((END))
    EP --> T[translate<br/>langdetect + Nova Lite]
    ED --> T
    EI --> T
    T --> P[parse_fields<br/>Nova Lite JSON, regex fallback]
    P --> FE[fetch_erp<br/>mock-erp HTTP: PO, vendor, SKU]
    L --> FE
    FE --> DV[data_validation<br/>completeness, types, maths]
    DV --> BV[business_validation<br/>invoice vs ERP, tolerances]
    BV --> R[report<br/>decision + summary + files]
    R --> I[index<br/>chunk, embed, Qdrant]
    I --> E
    EP & ED & EI & T & P & FE & DV & BV & R & L -. error .-> F[fail<br/>record step + error]
    F --> E
```

Every node is wrapped by `@guarded(step)`. Any exception becomes `{"error", "failed_step"}` in state, and the graph routes to `fail`, which records the failure in `audit.invoice_audit` and `audit.file_events`. A failure is never silent.

## 1b. Question workflow (RAG, `rag/`)

```mermaid
flowchart TD
    S((START)) --> RT[router<br/>Nova Lite: sql or rag + filter]
    RT -->|sql| SQ[sql_answer<br/>fixed parameterised queries] --> E((END))
    RT -->|rag| RV[retrieve<br/>Titan embedding, Qdrant search<br/>filter: invoice or vendor]
    RV --> AU[augment<br/>re-rank, top_k chunks as context]
    AU --> G[generate<br/>Nova Lite, cites 1, 2]
    G --> RF[reflect<br/>Nova Lite judge: RAG triad]
    RF -->|avg > 0.7| E
    RF -->|avg <= 0.7, retries left, new chunks| RW[rewrite<br/>new query, top_k + 4] --> RV
    RF -->|3 retries used, or same chunks again| E
```

- **RAG triad** = mean of `answer_relevance`, `groundedness`, `context_relevance` (0-1). Above 0.7 the answer is shown.
- Otherwise up to 3 retries (4 generations in total), each with a rewritten query and 4 more chunks of context.
  If a retry retrieves exactly the same chunks, the loop stops early: with cached, temperature-0 calls the answer cannot change.
- No attempt passes: the best answer is returned with `low_confidence: true` so the dashboard can warn the auditor.
- **Filter to a specific invoice**: `invoice_id` or `invoice_no` in the request, or an invoice number / vendor id in the question.
- **Structured questions** ("how many were rejected", "list invoices from VEND-001") go to fixed SQL queries on the
  `audit` schema, never free-form text-to-SQL.
- **Same question again**: every LLM call is cached in Redis by prompt hash and the query embedding is cached too;
  chunk ties are ordered deterministically so an identical question builds an identical prompt. Result: 0 Bedrock calls.

## 2. File map

Paths are relative to `agent/`. Run with `uvicorn app:app`.


| File | Responsibility |
|---|---|
| `app.py` | FastAPI app, startup sequence, HTTP endpoints |
| `workflow.py` | Builds the processing graph; `process_file()`, `revalidate()`, `resume_unfinished()`, `checkpoint_history()` |
| `state.py` | `InvoiceState`, the contract between nodes |
| `config/settings.py` | Settings from environment variables (no secret defaults) |
| `config/rules.py` | Loads `rules.yaml` / `prompts.yaml`, renders prompt templates |
| `config/rules.yaml`, `config/prompts.yaml` | Tolerances, policies, prompts, personas |
| `config/logging_setup.py` | Logs to stdout only |
| `../db/init/02_audit_schema.sql` | Creates the `audit` tables and the `langgraph` schema (run by postgres on first start) |
| `database/connection.py` | Two psycopg pools (audit, checkpointer) |
| `database/checkpointer.py` | LangGraph PostgresSaver + durability="sync" for both graphs |
| `database/audit_repo.py` | **All** SQL against the `audit` schema |
| `schemas/api.py` | Pydantic request bodies for the HTTP API |
| `nodes/common.py` | `@guarded` decorator (errors go to the `fail` node) |
| `nodes/monitor.py` | Checksum, dedupe, record file, set `file_type` |
| `nodes/extract_pdf.py`, `extract_docx.py`, `extract_image.py` | One extractor node per file type |
| `nodes/translate.py` | Language detection + translation (cached) |
| `nodes/parse_fields.py` | Text to typed fields and line items |
| `nodes/load_for_revalidation.py` | Re-validation entry: DB values + corrections overlay |
| `nodes/fetch_erp.py` | Fetch ERP details: PO, vendor, SKUs (vendor id from PO if not printed) |
| `nodes/data_validation.py` | Invoice Data Validation Agent |
| `nodes/business_validation.py` | Business Validation Agent (+ duplicate invoice number check) |
| `nodes/report.py` | Reporting Agent |
| `nodes/index.py` | Indexing Agent |
| `nodes/fail.py` | Records failures |
| `rag/graph.py` | Question graph + `answer_question()` |
| `rag/state.py` | `RagState` |
| `rag/nodes/router.py` | SQL vs RAG, invoice/vendor filter |
| `rag/nodes/sql_answer.py` | Fixed SQL answers (counts, lists, status) |
| `rag/nodes/retrieve.py` | Retrieval Agent (Qdrant, filtered) |
| `rag/nodes/augment.py` | Augmentation Agent (re-rank, context) |
| `rag/nodes/generate.py` | Generation Agent (Nova Lite) |
| `rag/nodes/reflect.py` | Reflection Agent (RAG triad, retry decision) |
| `rag/nodes/rewrite.py` | Rewrites the query for a retry |
| `services/file_service.py` | sha256 checksum + file type detection |
| `services/folder_watcher.py` | Polls the incoming folder; hands new files to the workflow |
| `services/pdf_extractor.py`, `docx_extractor.py`, `ocr.py` | pdfplumber, python-docx, Tesseract |
| `services/language.py` | Language detection (langdetect) |
| `services/erp_client.py` | **All** ERP access (HTTP only); normalises PO/vendor/SKU JSON, loose ids |
| `services/erp_fetcher.py` | Fetches every ERP record one invoice needs, in one place |
| `services/llm.py` | All LLM calls (LiteLLM to Bedrock or Ollama) + Redis cache; Ollama gets JSON mode, `num_ctx`, `keep_alive` |
| `services/cache.py` | Redis get/set that never raises |
| `services/embeddings.py` | Embeddings via LiteLLM (Titan on Bedrock, bge-m3 on Ollama), cached in Redis |
| `services/vector_store.py` | Qdrant collection (one per embedding model), upsert, search, delete |
| `services/indexer.py` | Builds the index **from PostgreSQL**; `rebuild_all()` |
| `services/data_checks.py` | Pure arithmetic/completeness checks |
| `services/business_checks.py` | Pure invoice-vs-ERP comparisons (no network) |
| `services/discrepancy.py` | The discrepancy record + severity rules |
| `services/decision.py` | Rules to recommendation (approve / review / reject) |
| `services/field_mapper.py`, `normalize.py` | Printed values to Decimal / date / ISO currency |
| `services/regex_parser.py` | Fallback parser when the LLM is unavailable |
| `services/corrections.py` | Overlays human corrections in memory |
| `services/report_writer.py` + `templates/report.html.j2` | JSON + HTML report files |
| `services/dependencies.py` | Startup gate + health checks (adds Ollama when `LLM_PROVIDER=ollama`) |
| `services/grounding.py` | Drops ids (vendor, PO, invoice no, item code) the model returned but the invoice does not print |
| `services/ollama_check.py` | Ollama reachable? required models pulled? (error names the `ollama pull` command) |

---

## 3. State contract (`InvoiceState`)

Values are JSON-safe so the checkpointer can store them. Money travels as strings (`"1234.50"`) and becomes `Decimal` inside calculations.

| Key | Written by | Example |
|---|---|---|
| `mode`, `file_path`, `thread_id` | workflow.py | `"process"`, `/app/data/incoming/a.pdf` |
| `file_name`, `checksum`, `file_type`, `invoice_id`, `skip_reason` | monitor | `"pdf"`, `"duplicate"` |
| `raw_text`, `extraction_method` | extract_* | `"pdfplumber"` / `"tesseract"` / `"docx"` |
| `source_language`, `translated_text`, `translation_confidence` | translate | `"es"`, `0.97` |
| `invoice`, `line_items`, `extras` | parse_fields / load_for_revalidation | see below |
| `erp` | fetch_erp | `{po, vendor, skus, vendor_id_from_po, unavailable}` |
| `trigger`, `run_id`, `data_issues` | data_validation | `"initial"`, `12` |
| `business_issues` | business_validation | |
| `recommendation`, `validation_status`, `reasons`, `summary`, `report_paths` | report | `"review"`, `"partial"` |
| `indexed`, `indexed_chunks` | index | `true`, `4` |
| `warnings` | any | `"LLM field parsing failed; regex fallback used"` |
| `error`, `failed_step` | `@guarded` | |

`invoice` keys follow `rules.yaml`: `invoice_no, invoice_date, vendor_id, vendor_name, po_number, currency, subtotal, tax_amount, tax_rate_percent, total_amount`.

`line_items[]` keys: `line_number, item_code, description, qty, unit_price, total`.

**Discrepancy record** (one per mismatched field, used by both validation agents):

```json
{"category": "business", "code": "unit_price_mismatch", "field_name": "unit_price", "line_number": 2,
 "invoice_value": "120.00", "erp_value": "100.00", "deviation_pct": "20", "severity": "high",
 "message": "Line 2: unit price 120.00 vs PO price 100.00 (20% > 5% tolerance)"}
```

For data checks, `erp_value` holds the **expected/computed** value (for example qty × price).

---

## 4. Node specifications

| Node | LLM | Reads | Writes | On failure |
|---|---|---|---|---|
| monitor | No | file bytes, `invoice_audit` by checksum | new `invoice_audit` row + `file_events` (detected / duplicate / unsupported) | fail |
| extract_pdf | No | file | `raw_extracted_text`, `extraction_method` | fail |
| extract_docx | No | file | same | fail |
| extract_image | No | file | same | fail |
| translate | Yes (Nova Lite) | raw text | `translated_text`, `source_language`, `translation_confidence` | Keeps original text, confidence 0.0, so the invoice goes to review |
| parse_fields | Yes (Nova Lite) | translated text | typed header columns, `invoice_line_items` rows, `extracted_raw` JSONB | Uses the regex fallback + a warning |
| fetch_erp | No | mock-erp HTTP: `/po`, `/vendor`, `/sku` | state `erp`; if the invoice has no vendor id, `invoice_audit.vendor_id` from the PO + note in `extracted_raw.derived_fields` | ERP down: `erp.unavailable` set, pipeline continues |
| data_validation | No (deterministic Decimal) | state, `rules.yaml` | new `validation_runs` row, `discrepancies` (category data) | fail |
| business_validation | No | state `erp` (no network), `invoice_audit` (duplicate number) | `discrepancies` (category business) | ERP down: `erp_unavailable` issue, so the invoice goes to review |
| report | Yes (Nova Lite, summary only) | issues, `rules.yaml` | completes `validation_runs` (`report_json`), updates `invoice_audit.recommendation`; JSON + HTML files | Template summary if the LLM fails |
| index | Embeddings | PostgreSQL (via indexer) | Qdrant points; `invoice_audit.indexed` | `indexed=false` + warning (audit still complete) |
| load_for_revalidation | No | `invoice_audit`, `invoice_line_items`, `human_feedback` | nothing | fail |
| fail | No | state | `processing_status='failed'`, `failed_step`, `error_message`, `file_events` | — |

### Why the LLM never does arithmetic

The LLM only reads values off the page. Totals, tax and tolerances are checked with `Decimal` in `data_checks.py` / `business_checks.py`, because LLMs make arithmetic mistakes and the result must be reproducible in an audit.

---

## 5. Decision rules (`services/decision.py` + `rules.yaml`)

| Discrepancy code | Severity | Policy key | Outcome |
|---|---|---|---|
| invalid_currency | critical | `invalid_currency_action: reject` | reject |
| vendor_not_found | critical | `unknown_vendor_action: reject` | reject |
| missing_field, invalid_type | medium | `missing_field_action: flag` | review |
| line_total_mismatch, subtotal_mismatch, invoice_total_mismatch, tax_mismatch, gst_mismatch | high | `total_mismatch_action: manual_review` | review |
| unit_price_mismatch, quantity_mismatch, currency_mismatch, po_not_found, po_missing, item_not_on_po, sku_not_found, vendor_mismatch, vendor_name_mismatch, duplicate_invoice_number, erp_unavailable | medium/high | (none) | review |

How the final outcome is decided:

- **Approve** only if there are no discrepancies **and** `translation_confidence >= 0.95`.
- The worst outcome across all discrepancies wins.
- `validation_status` is `passed` (no issues), `failed` (reject) or `partial` (review).

Tolerances: unit price ±5% (vs PO), quantity exact (0%, vs PO), tax ±2% (vs SKU GST rate), arithmetic rounding ±0.01.

Severity for price and quantity:

- **medium**: beyond tolerance.
- **high**: beyond max(2 × tolerance, 10 percentage points).

---

## 6. ERP data and API contract (for the mock-erp owner)

ERP master data comes from the team's `ERP_mockdata` files in `data/ERP_mockdata/`. On the database's first start, `db/init/01_erp_schema.sql` reads them straight into the `erp` schema (no manual INSERTs; `docker compose down -v` reloads them):

| File | Fields |
|---|---|
| `vendors.json` | vendor_id (`VEND-001`), vendor_name, country, currency |
| `sku_master.json` | item_code (`SKU-001`), category, uom, gst_rate |
| `PO Records.json` | po_number (`PO-1001`), vendor_id, item_code, description, qty, unit_price, currency — **one row per PO line** |

The agent calls `http://mock-erp:8000` (container port; 8001 is only the host port). A **404 means "not found"**; **5xx or a connection error means "ERP unavailable"** (invoice goes to review).

```
GET /po/{po_number}    either of these shapes is accepted:
   { "po_number": "PO-1001", "vendor_id": "VEND-001", "currency": "USD",
     "line_items": [ {"item_code": "SKU-001", "description": "...", "qty": 50, "unit_price": 12, "currency": "USD"}, ... ] }
   [ {"po_number": "PO-1001", "vendor_id": "VEND-001", "item_code": "SKU-001", "qty": 50, "unit_price": 12, "currency": "USD"}, ... ]
        also accepted: lines/items/po_lines, a nested "header", sku_code, quantity, price, {"data": ...} wrappers
GET /vendor/{vendor_id}   { "vendor_id": "VEND-001", "vendor_name": "...", "country": "UK", "currency": "USD" }
GET /sku/{sku_code}       { "item_code": "SKU-001", "category": "Packaging", "uom": "roll", "gst_rate": 10 }
GET /health               any 2xx/4xx answer (used by the startup gate)
```

Ids printed loosely on invoices are retried in canonical form: `PO 1001` → `PO-1001`, `SKU001` → `SKU-001`, `vend_1` → `VEND-001`.

What business validation compares:

| Invoice | ERP source | Check |
|---|---|---|
| vendor id (or the PO's vendor if none printed) | vendor master | exists, else `vendor_not_found` (reject) |
| vendor name | vendor master | tolerant name match, else `vendor_name_mismatch` |
| vendor id | PO | same vendor, else `vendor_mismatch` |
| currency | PO (vendor master if no PO) | equal, else `currency_mismatch` |
| each line's item code | PO lines | on the PO, else `item_not_on_po` |
| qty, unit price | matching PO line | within tolerance, else `quantity_mismatch` / `unit_price_mismatch` |
| item code | SKU master | exists, else `sku_not_found` |
| tax amount | Σ line total × SKU gst_rate | within ±2%, else `gst_mismatch` |

`tests/fake_erp.py` serves these endpoints from `tests/erp_data/*.json` (or your real folder via `ERP_DATA_DIR`).
The exact ERP records used are saved with each run as `report_json.erp_snapshot` and shown in the HTML report.

---

## 7. Agent HTTP API (for the streamlit-ui owner)

Streamlit reads the `audit` schema directly for display, but **every change goes through these endpoints**, because the agent is the only writer.

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/health` | | `{"status": "ok", "dependencies": {"postgres": true, ...}}` (503 if Postgres or Qdrant is down) |
| POST | `/ask` | `{"question": "Why was INV-DE-003 flagged?", "invoice_id": null, "invoice_no": null}` | `{"answer", "route": "rag"/"sql", "filter", "sources", "score", "scores", "attempts", "low_confidence"}` |
| POST | `/invoices/{invoice_id}/corrections` | `{"corrected_by": "anita", "corrections": [{"field_name": "unit_price", "line_number": 2, "corrected_value": "100.00", "comment": "PO price"}], "revalidate": true}` | `{"saved": 1, "revalidation": {"recommendation": "approve", ...}}` |
| POST | `/invoices/{invoice_id}/revalidate` | | revalidation result |
| POST | `/invoices/{invoice_id}/assistant` | `{"question": "Why does this invoice need review?"}` | `{"answer", "blocked", "guardrail", "tools": ["invoice_report", ...], "seconds", "agent"}` (404 unknown invoice, 503 assistant down) |
| POST | `/process` | `{"file_name": "inv.pdf"}` | processing result (manual trigger) |
| POST | `/admin/resume` | | `{"resumed", "runs"}` (finish interrupted runs from their last checkpoint) |
| GET | `/invoices/{invoice_id}/checkpoints` | | every checkpoint of the processing run and each re-validation |
| GET | `/checkpoints/{thread_id}` | | checkpoints of any `process-`, `revalidate-` or `ask-` thread |
| POST | `/admin/reindex` | | `{"invoices", "chunks", "failed"}` (rebuild Qdrant from Postgres) |
| GET | `/integrations` | | A2A agent cards (`a2a`, `a2a.assistant`), MCP tools, Langfuse, guardrails, models, mail intake |
| GET | `/tools` | | every agent tool: name, spec title, agent, on MCP, read-only, uses a model |

`/ask` also returns `"guardrail": {"allowed", "rule", "message", "flags"}` and `"blocked"`. A blocked question returns `route = "blocked"`, the guardrail's message as the answer and no sources.

Correctable fields:

- **Header:** `invoice_no, invoice_date, vendor_id, vendor_name, po_number, currency, subtotal, tax_amount, tax_rate_percent, total_amount`
- **Line** (needs `line_number`): `item_code, description, qty, unit_price, total`

---

## 8. Persistence and idempotency

- **Checksum (sha256 of content)** is `UNIQUE` in `invoice_audit`. The same content under a new name is recorded as a `duplicate` event and skipped. The same path after a restart is `already_processed`, so it is skipped without a new event.
- **Raw text is stored before translation.** Re-validation and re-indexing never repeat OCR.
- **Human corrections are INSERTs** into `human_feedback`. Re-validation overlays them in memory, and the original columns are never updated. Each run is a new `validation_runs` row, and its discrepancies keep their `run_id`, giving the full history.
- **Qdrant is derived.**
  - Point ids are `uuid5(invoice_id:source_type:index)`, so re-indexing overwrites instead of duplicating.
  - `POST /admin/reindex` rebuilds everything from PostgreSQL.
  - The collection is named after the embedding model (`invoice_chunks__bge-m3`, `invoice_chunks__amazon.titan-embed-text-v2-0`), so switching between Bedrock and Ollama never mixes vectors from two models. A newly created collection is filled from PostgreSQL in the background at startup.
- **Redis** holds only `llm:{sha256(model+messages+temperature)}` and `emb:{sha256(model+text)}` with a TTL. Every Redis error is swallowed, so flushing Redis makes the system slower, never broken.
- **Checkpoints**: both graphs are compiled with LangGraph's `PostgresSaver` (`database/checkpointer.py`), tables in the
  `langgraph` schema. A checkpoint of the whole state is saved after **every** step, with `durability="sync"`: it is
  committed before the next step starts. Threads: `process-<uuid>` (also in `invoice_audit.thread_id`),
  `revalidate-<invoice>-<hex>` (also in `validation_runs.thread_id`), `ask-<uuid>` (returned by `/ask`).
  One invoice run = 11 checkpoints (input, start, 9 nodes).
- **Crash recovery**: at startup (and on `POST /admin/resume`) every invoice not `completed`/`failed`, and every
  re-validation without `completed_at`, is continued from its **last checkpoint**, so finished steps (OCR,
  translation, ...) are not repeated. The monitor recognises its own thread and carries on instead of skipping.

## 9. Startup and reliability

1. Load `rules.yaml` and `prompts.yaml`. Startup fails if a required section is missing.
2. Wait up to `STARTUP_DEPENDENCY_TIMEOUT` (60 s) for postgres, qdrant, redis and mock-erp, and for Ollama on the host when `LLM_PROVIDER=ollama`. If any is still unreachable, exit with code 1 and print a clear log line naming it. With Ollama, also exit if a required model is not pulled; the log line gives the `ollama pull` command.
3. Open the pools and create the checkpointer tables.
4. Create the Qdrant collection for the current embedding model, with payload indexes on `invoice_id`, `source_type`, `vendor` and `language`. If it is new and PostgreSQL already has processed invoices, re-index them in the background.
5. Start the folder watcher (polling, because inotify does not cross Docker Desktop bind mounts). Before its first
   scan it resumes interrupted runs from their last checkpoint.

## 10. Scaling notes (be ready to explain)

- **agent:** not horizontally scalable as written. The folder watcher must run once, or two replicas would race for the same file (the `UNIQUE` checksum would reject the second, but work is wasted). To scale it, move intake to a queue or object-storage events and run many workers that consume it. The HTTP endpoints themselves are stateless.
- **mock-erp, streamlit-ui:** stateless, so they scale horizontally behind a load balancer.
- **postgres:** single primary, scaled with read replicas. **qdrant:** supports clustering and sharding. **redis:** can be replaced or flushed at any time.
- **Why a folder and not object storage:** the folder is a development convenience. In production, invoices land in S3, an event triggers processing, and the database keeps the S3 key instead of a file path.

## 11. Configuration (environment variables)

| Variable | Default | Notes |
|---|---|---|
| `POSTGRES_HOST/PORT/DB/USER/PASSWORD` | `postgres`/5432/`invoice_auditor`/—/— | user and password are required, with no default |
| `REDIS_URL` | `redis://redis:6379/0` | |
| `QDRANT_URL`, `QDRANT_COLLECTION` | `http://qdrant:6333`, `invoice_chunks` | `:memory:` for tests; the embedding model name is appended (`invoice_chunks__bge-m3`) |
| `ERP_BASE_URL` | `http://mock-erp:8000` | |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION_NAME` | — | read by LiteLLM/boto3 at run time |
| `LLM_PROVIDER` | `bedrock` | `bedrock` (AWS) or `ollama` (local model, e.g. on a Mac; see `.env.mac.example`) |
| `LLM_MODEL` | `amazon.nova-lite-v1:0` / `qwen2.5:7b` | the one LLM for translation, parsing and summaries; some Bedrock regions need the profile id `us.amazon.nova-lite-v1:0` / `apac.amazon.nova-lite-v1:0` |
| `REASONING_MODEL`, `TRANSLATION_MODEL`, `RAG_MODEL` | (unset = `LLM_MODEL`) | optional per-task overrides |
| `RAG_TOP_K`, `RAG_SCORE_THRESHOLD`, `RAG_MAX_RETRIES` | 6, 0.7, 3 | |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | `amazon.titan-embed-text-v2:0` / `bge-m3`, 1024 | must match |
| `LLM_TIMEOUT_SECONDS` | 90 / 300 | per LLM call (Bedrock / Ollama) |
| `OLLAMA_BASE_URL` | `http://host.docker.internal:11434` | Ollama on the host, as seen from the container |
| `OLLAMA_NUM_CTX`, `OLLAMA_KEEP_ALIVE` | 8192, `30m` | context window per call; how long Ollama keeps the model loaded |
| `OCR_LANGUAGES` | `eng+spa+deu` | must match the `OCR_LANG_PACKS` build arg |
| `INCOMING_DIR`, `REPORTS_DIR`, `RULES_PATH`, `PROMPTS_PATH` | `/app/data/...`, `/app/config/...` | |

## 12. Tests

From `agent/`, run `pip install -r requirements.txt pytest`, then `pytest -q`. The 168 unit tests cover:

- number, date and currency parsing (European formats included)
- every data and business check against the fake ERP (team data: VEND/SKU/PO ids, GST)
- both PO response shapes and loose id formats
- the decision rules
- regex fallback parsing
- the correction overlay
- graph routing
- translation with Nova-style replies, caching and failure
- RAG: every step checkpointed, pass first time, retry then pass, 3-retry cap, early stop, judge failure, invoice/vendor filters, SQL route, repeated question served from Redis
- Ollama (`test_ollama.py`):
  - provider defaults;
  - the real LiteLLM requests to a stand-in Ollama server: `/api/chat` with JSON mode, `num_ctx` and `keep_alive`, and `/api/embed`;
  - `<think>` blocks stripped;
  - the missing-model and Ollama-down startup errors;
  - one collection per embedding model.

- id grounding (`test_grounding.py`): an id the model returns but the invoice does not print (e.g. a prompt example copied by a small local model) is dropped, so the vendor comes from the PO; the router drops filters the question does not mention
- guardrails (`test_guardrails.py`): blocked questions never reach a model, hidden instructions in an invoice force review, masking without false positives on invoice numbers, summaries checked against the decision
- tools and protocols (`test_agents_protocols.py`): every spec tool registered, every tool published on MCP and only the indexer writing, file-path confinement, a real MCP server listing and running tools, and the full LangGraph → A2A → Google ADK → MCP chain with a fake model, plus the summary fallbacks and the self-check's MCP, A2A and guardrail lines
- MCP routing (`test_mcp_routing.py`): with routing on and a real MCP server, discovery of all 14 tools, pipeline, file, ERP and RAG tools called over MCP with the same results as in-process, the call counts, `ToolGuardrailError`, `LLMError` and `ErpUnavailable` crossing MCP with their types, and the in-process fallback when the server is down
- the second ADK agent (`test_adk_assistant.py`): the Invoice Assistant's agent card, a question answered over A2A with MCP tools (the tools used come back with the answer), semantic search kept to the invoice asked about, hidden instructions in a tool result neutralised and recorded once, the tool allow-list, the endpoint (question guardrail, answer guardrail, 404, 503) and the self-check lines
- wire level (`test_wire_protocols.py`): the real ADK agent and LiteLLM against a Bedrock stand-in speaking the Converse API (tool call over MCP, then the summary, all SigV4-signed), the Cohere 403 fallback on the wire, the real Langfuse SDK exporting masked spans over OpenTelemetry, and a tool called over MCP staying in its agent's trace (question → agent → `mcp: tools/call` → `tool:` → model call)
- additions (`test_additions.py`): per-task model fallback, CSV report, email attachments, vision fallback for unreadable scans, Langfuse spans and masking, Langfuse failures ignored

They need no Docker, Postgres, AWS or Ollama.

## 13. Assumptions to confirm with the team

1. **mock-erp response shape.** Both shapes in section 6 work. If the mock-erp owner uses other key names, add them to the `_pick(...)` lists in `services/erp_client.py`.
2. **Vendor id on invoices.** The spec only promises a vendor name. When no vendor id is printed, it is taken from the PO and the printed name is checked against the ERP name.
3. **OCR language packs.** The defaults are eng, spa and deu. Check `lang.txt` or the dataset and change `OCR_LANG_PACKS` and `OCR_LANGUAGES` together.
4. **Logging to a file.** `rules.yaml` originally had `log_file: ./logs/...`. It was removed because containers must log to stdout/stderr only.
5. **Report format.** `rules.yaml` said `report_format: HTML`; both JSON and HTML are produced because the spec requires both.

---

## 14. Enhancements: tools, Google ADK, A2A, MCP, RAI, Langfuse

### 14.1 Tools (`tools/`)

`tools/registry.py` holds `@agent_tool(name, title, description, agent=..., read_only=..., uses_llm=...)`. The decorator registers the function as `ToolSpec.fn` (the tool itself, with a Langfuse `tool` observation and argument limits: what the MCP server runs) and returns a **proxy**. With `TOOLS_VIA_MCP=true` the proxy binds the arguments, sends `tools/call` through `services/mcp_client.py` inside an `mcp: tools/call <tool>` span with a `traceparent` header, and returns the result. A tool error (`McpToolError` carrying the server-side type) is raised again as `ToolGuardrailError`, `LLMError`, `ErpUnavailable`, `ValueError`, and so on. If MCP is unreachable and `MCP_LOCAL_FALLBACK=true`, the proxy runs `ToolSpec.fn` in-process and counts it in `mcp_client.FALLBACKS`. Inside the MCP server a context variable (`server_side()`) makes nested tool calls run in-process. `tool.run_here` is the in-process tool, used by tests. `require_incoming_path()` confines file tools to `INCOMING_DIR`; a refusal raises `ToolGuardrailError`, which the node's `@guarded` turns into a recorded failure.

| Module | Tools |
|---|---|
| `tools/invoice_tools.py` | `invoice_watcher`, `data_harvester`, `lang_bridge`, `data_validator`, `erp_lookup`, `business_validator`, `insight_reporter`, `vendor_history`, `invoice_report` |
| `tools/rag_tools.py` | `vector_indexer`, `semantic_retriever`, `chunk_ranker`, `response_synthesizer`, `rag_evaluator` |

The nodes call these tools (each call is an MCP `tools/call`); the tools call the unchanged services (`services/*.py`). `nodes/fetch_erp.py` reads the PO, vendor and SKUs through the ERP Lookup Tool (`fetch_erp_context(..., lookup=...)`); an id the tool's guardrail refuses counts as not found. Moved for this: `translate_text` → `services/translation.py` (re-exported by `nodes/translate.py`), `rerank` → `services/ranking.py` (re-exported by `rag/nodes/augment.py`).

### 14.2 MCP server (`tools/mcp_server.py`)

`MCPServer` (mcp 2.x, formerly FastMCP) with all 14 tools, streamable HTTP at `MCP_HOST:8003/mcp` (`127.0.0.1` by default), stateless, JSON responses, DNS-rebinding protection allowing `localhost`, `127.0.0.1` and `agent`. Each tool is registered through `_published(spec)`: the tool's own parameters plus an injected `Context`.
- The `traceparent` header is attached with `observability.attached_trace()`.
- The tool runs under `server_side()` in the server's worker thread.
- The result is converted to plain JSON (Decimal → string).
- Any exception becomes `ToolError("[ErrorType] message")`, which reaches the client as `isError`.

Annotations: `readOnlyHint` (false only for `vector_indexer`), `destructiveHint` false, `idempotentHint` true, `openWorldHint` = calls a model.

`services/mcp_client.py`: a synchronous JSON-RPC client over httpx (one connection pool). `discover()` sends `initialize` (latest protocol version), then `notifications/initialized`, then pages through `tools/list`, cached and listed again when a tool is missing. `call_tool()` sends `tools/call` and unwraps `structuredContent` (`{"result": ...}` when the output schema wraps it). It counts calls and errors per tool and logs one line per call (`MCP_LOG_CALLS`); `stats()` is exposed in `GET /integrations` → `mcp.client`.

### 14.3 Google ADK Insight Reporter + A2A

- `adk_agents/reporter.py`: `LlmAgent("insight_reporter")`, model `LiteLlm(REASONING_MODEL)`, instruction = `personas.reporter` + `adk_insight_reporter.instruction` from `prompts.yaml`, tools = `McpToolset(MCP_URL, tool_filter=[vendor_history, invoice_report, erp_lookup])`, temperature 0. Callbacks: `before_model` (neutralise injection phrases), `before_tool` (allow-list, argument size, logs `ADK insight_reporter -> MCP tools/call <tool> {args}`), `after_model` (mask sensitive values, Langfuse generation).
- Served with ADK's `to_a2a()` on `:8002`; the card advertises `http://A2A_PUBLIC_HOST:A2A_PORT` (`http://agent:8002`).
- `services/a2a_client.py`: `request_summary(facts)` → `a2a.client.create_client(A2A_REPORTER_URL)` → `send_message`; text from the final artifact. Runs in its own event loop (`run_sync`), so it works from the watcher thread and from request handlers. Any failure returns `None` (logged as a warning); a success logs `A2A message/send -> insight_reporter ... ok in N s`, and `nodes/report.py` logs `summary written by <adk-a2a|llm|template>`.
- `nodes/report.py`: `write_summary()` tries ADK over A2A, then `REASONING_MODEL` directly, then the template; each candidate must pass `guardrails.check_summary(summary, recommendation)`. `report["summary_source"]` is `adk-a2a`, `llm` or `template`.
- `services/sidecars.py` starts the MCP server first (on `MCP_HOST`), then the A2A servers (8002, 8004), each in its own uvicorn thread, before the folder watcher and the resume of interrupted runs. Failure to start is a warning, not a startup failure: tool calls then run in-process (counted).
- `adk_agents/common.py`: what both ADK agents share. `build_llm_agent()` (model `LiteLlm(REASONING_MODEL)`, `McpToolset` filtered to the agent's allow-list, temperature 0, 3000 output tokens; for Nova also `top_k=1`, sent as `additionalModelRequestFields.inferenceConfig.topK`, following AWS's Nova tool-use guide), `build_a2a_app()` (`to_a2a`), and the callbacks: `before_model`, `after_model`, `tool_guard(name, allowed, label, fixers)` → `before_tool`, and `after_tool`, which scans every string in a tool result with `scan_document`, neutralises it, and records each phrase once per invocation.

### 14.3a Google ADK Invoice Assistant + A2A

- `adk_agents/assistant.py`: `LlmAgent("invoice_assistant")`, instruction = `personas.assistant` + `adk_invoice_assistant.instruction`, tools = `McpToolset(MCP_URL, tool_filter=[invoice_report, erp_lookup, vendor_history, semantic_retriever])`, max 500 output tokens. Argument fixers in `before_tool`: `semantic_retriever` always gets the `invoice_id` of the request (read from `tool_context.user_content`), no `vendor`, `top_k` ≤ 6; `vendor_history` gets `exclude_invoice_id` = the request's invoice when the model leaves it out. Served with `to_a2a()` on `:8004` (`A2A_ASSISTANT_PORT`), card at `http://A2A_PUBLIC_HOST:8004`.
- `app.py` `POST /invoices/{id}/assistant`: loads the invoice (404), `guardrails.check_question` (blocked → `{"blocked": true}`, recorded, no agent called), `a2a_client.ask_assistant({invoice_id, invoice_no, vendor_id, po_number, question})` (None → 503), then `guardrails.check_assistant_answer(answer, latest recommendation)`: masking, and an answer that claims another outcome is withheld (`answer_contradicts_decision`, recorded).
- `services/a2a_client.send_message()` resends a task that ended in FAILED once (not an unreachable agent) and removes `<thinking>` blocks from the answer.
- `services/a2a_client.py`: `ask_assistant()` sends the request with `A2A_ASSISTANT_TIMEOUT_SECONDS` (180) and collects the tool names from the working-status messages (ADK sends each function call as a data part `{"name", "args"}`); logs `A2A message/send -> invoice_assistant (...) ok in N s, MCP tools used: ...`; Langfuse observation `a2a: invoice_assistant` with the tools in its metadata.
- `audit_repo.latest_report_by_invoice_no()` (Invoice Report Tool) also returns the PO number, date, subtotal, tax, printed tax rate, line items and each discrepancy's message, so the assistant can answer line-level questions.
- UI: `views/invoices.py` view **Ask the ADK agent** (form → `agent_client.ask_assistant`; the last 5 answers with seconds and MCP tools used); `views/system.py` metric **A2A assistant** and its agent card.

### 14.4 Responsible AI (`services/guardrails.py`)

`check_question`, `scan_document` + `neutralize`, `check_answer`, `check_summary`, `check_assistant_answer`, `mask_sensitive`, `record`. Decisions go to `audit.guardrail_events (invoice_id, stage, rule, action, detail, created_at)`, created by `db/init/02_audit_schema.sql` and, for existing volumes, by `database/migrations.py` at startup. `suspicious_content` discrepancies map to `validation_policies.suspicious_content_action: manual_review`.

### 14.5 Observability (`services/observability.py`)

Langfuse client only when both keys are set; otherwise every helper is a no-op. Observations: root `invoice.process` / `invoice.revalidate` (workflow.py) and `rag.ask` (rag/graph.py); one `agent` per pipeline node (`@guarded`); RAG nodes via `@traced`; `tool` per tool call; `generation` per LiteLLM call with token usage (services/llm.py); A2A call; RAG triad as trace scores. A `mask` hook truncates and masks everything before export. Langfuse errors are swallowed.

### 14.6 Other additions

- **Per-task models with fallback** (`services/llm.py`): a failing `TRANSLATION_MODEL` / `RAG_MODEL` / `REASONING_MODEL` / `VISION_MODEL` is retried with `LLM_MODEL`; access errors put the model in `UNAVAILABLE_MODELS` until restart. Translation also retries a chunk with `LLM_MODEL` if the task model's reply is not valid JSON.
- **Multi-modal fallback** (`services/vision.py`): if Tesseract returns fewer than `VISION_MIN_OCR_CHARS` characters, `VISION_MODEL` transcribes the image (`extraction_method = vision-llm`).
- **CSV report** (`services/report_writer.py`): `run-<n>.csv`, one row per discrepancy.
- **Email intake** (`services/mail_watcher.py`, `MAIL_ENABLED=false`): IMAPS poll of unseen mail, invoice attachments saved atomically into `INCOMING_DIR`. Design: `docs/EMAIL_INTAKE_DESIGN.md`.
- **Self-check** (`selfcheck.py`): `docker compose exec agent python selfcheck.py [--quick]` prints PASS / WARN / FAIL / SKIP for the stack, each configured model and the embedding model, the tool registry, MCP (`tools/list` and a `tools/call` sent as raw JSON-RPC), the agents' tool calls over MCP (counts and in-process fallbacks from `/integrations`), the A2A agent card and one summary from the ADK agent over A2A (checked by the summary guardrail), the Invoice Assistant's card and one question about the latest audited invoice (answer guardrail, MCP tools used), the guardrail functions, `audit.guardrail_events`, Langfuse (`auth_check` and one test trace), the summary writers recorded in `validation_runs`, the report files and the mailbox login when mail intake is on. Read-only; exit code 1 on any FAIL.

### 14.7 New settings

`VISION_FALLBACK_ENABLED, VISION_MODEL, VISION_MIN_OCR_CHARS, A2A_ENABLED, A2A_PORT, A2A_PUBLIC_HOST, A2A_REPORTER_URL, A2A_TIMEOUT_SECONDS, A2A_ASSISTANT_ENABLED, A2A_ASSISTANT_PORT, A2A_ASSISTANT_URL, A2A_ASSISTANT_TIMEOUT_SECONDS, MCP_ENABLED, MCP_PORT, MCP_HOST, MCP_URL, TOOLS_VIA_MCP, MCP_LOCAL_FALLBACK, MCP_TOOL_TIMEOUT_SECONDS, MCP_LOG_CALLS, GUARDRAILS_ENABLED, MAX_QUESTION_CHARS, LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST, LANGFUSE_ENVIRONMENT, MAIL_ENABLED, MAIL_IMAP_HOST, MAIL_IMAP_PORT, MAIL_USERNAME, MAIL_PASSWORD, MAIL_FOLDER, MAIL_POLL_SECONDS, MAIL_MAX_ATTACHMENT_MB`.

