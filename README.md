# AI Invoice Auditor

**Agentic invoice auditing on AWS Bedrock.** Drop an invoice into a folder. The agent reads it, translates it, checks it against the ERP and recommends **approve**, **review** or **reject**, with a full audit trail and a report. Auditors correct mistakes in a web UI and ask questions in plain English.

| | |
|---|---|
| **LLM** | Amazon Nova Lite (`amazon.nova-lite-v1:0`) on AWS Bedrock through LiteLLM; Cohere Command R+ for translation and RAG answers (automatic fallback to Nova Lite) |
| **Embeddings** | Amazon Titan Text Embeddings (v2 by default; v1 supported) |
| **Agent frameworks** | LangGraph (pipeline + RAG agents, every step checkpointed in PostgreSQL) and Google ADK (Insight Reporter and Invoice Assistant agents) |
| **Agent protocols** | A2A to both ADK agents (agent cards, message/send); every tool discovered and called over MCP |
| **Responsible AI** | Guardrails on questions, invoice text, answers, summaries, tools and traces |
| **Observability** | Langfuse tracing of every agent, tool and model call (optional) |
| **Stores** | PostgreSQL (system of record), Qdrant (vector search), Redis (cache) |
| **UI / APIs** | Streamlit dashboard, FastAPI agent API, FastAPI mock ERP |
| **Runs as** | 6 Docker containers, started with one command |

---

## Contents

1. [What it does](#1-what-it-does)
2. [Architecture](#2-architecture)
3. [How an invoice flows through the system](#3-how-an-invoice-flows-through-the-system)
4. [How questions are answered (RAG)](#4-how-questions-are-answered-rag)
5. [Agents, tools and protocols (ADK, A2A, MCP)](#5-agents-tools-and-protocols-adk-a2a-mcp)
6. [Responsible AI and observability](#6-responsible-ai-and-observability)
7. [Project structure](#7-project-structure)
8. [Prerequisites](#8-prerequisites)
9. [Setup and run](#9-setup-and-run)
10. [Configuration (`.env`)](#10-configuration-env)
11. [Using the application](#11-using-the-application)
12. [Agent API](#12-agent-api)
13. [Validation rules and decisions](#13-validation-rules-and-decisions)
14. [Data model](#14-data-model)
15. [Day-to-day operations](#15-day-to-day-operations)
16. [Tests](#16-tests)
17. [Troubleshooting](#17-troubleshooting)
18. [Security](#18-security)
19. [Team and ownership](#19-team-and-ownership)
20. [Limitations and next steps](#20-limitations-and-next-steps)

---

## 1. What it does

- **Reads any invoice format.** PDF (text layer, or OCR for scans), Word `.docx`, and scanned images (`.png .jpg .jpeg .tif .tiff`).
- **Handles other languages.** Spanish and German invoices are detected and translated to English. A translation confidence score is kept.
- **Extracts fields.** Nova Lite reads invoice number, date, vendor, PO, currency, amounts and line items into typed fields. A regex parser takes over if the model is unavailable.
- **Checks against the ERP.** The PO, vendor and SKU records come from the mock ERP service. Prices, quantities, tax (GST), currency and vendor are compared using the tolerances in `rules.yaml`.
- **Decides deterministically.** Every check and the approve/review/reject decision is plain Python with `Decimal` arithmetic. The LLM never does maths and never makes the decision.
- **Reports.** A JSON, an HTML and a CSV report per invoice, plus a short summary written by the **Insight Reporter**, a Google ADK agent that the LangGraph Reporting agent calls over the **A2A** protocol.
- **Ask the ADK agent about an invoice.** On each invoice page, the **Invoice Assistant** (a second Google ADK agent, reached over A2A) answers questions such as *"Why does this need review?"* or *"What does the PO say for line 1?"* by looking the facts up with MCP tools.
- **Human in the loop.** Auditors correct any field in the UI and re-validate. Corrections are stored as new rows, and the original extraction is never overwritten.
- **Ask questions.** "How many invoices need review?" is answered from SQL. "Why was FAC-2025-003 flagged?" is answered with RAG over the invoice text and audit reports, scored with the RAG triad.
- **Survives crashes.** Every graph step is checkpointed. An interrupted invoice continues from its last finished step.
- **Agents with named tools.** Each agent uses the tools named in the spec (Invoice-Watcher, Data Harvester, Lang-Bridge, Business Validation, Insight Reporter, Vector-Indexer, Semantic-Retriever, Chunk-Ranker, Response-Synthesizer, RAG-Evaluator). All tools are served by an **MCP** server, and every agent (LangGraph and ADK) discovers and calls its tools there.
- **Responsible AI.** Guardrails block prompt injection and requests for secrets before any model is called, flag instructions hidden inside invoices, check that every summary matches the rule-based decision, and mask card and bank numbers. Every decision is logged in `audit.guardrail_events`.
- **Observable.** With Langfuse keys in `.env`, every invoice run and every question is one trace: agent steps, tool calls, model calls with token usage, and the RAG triad scores.
- **Email intake designed.** Monitoring a mailbox is designed and implemented behind a switch (`MAIL_ENABLED`, off by default); the watched folder is the intake that runs.
- **Reads hard scans.** When Tesseract finds almost no text in a scan, a vision model (Nova Lite) transcribes it.

---

## 2. Architecture

```mermaid
flowchart LR
    U([Auditor's browser]) -->|:8501| UI[streamlit-ui]
    F[(./data/incoming<br/>invoice files)] --> AG
    UI -->|HTTP agent:8000<br/>corrections, ask, revalidate, reindex| AG[agent container<br/>LangGraph agents + FastAPI :8000<br/>ADK Insight Reporter, A2A :8002<br/>ADK Invoice Assistant, A2A :8004<br/>MCP tool server :8003]
    UI -.->|read-only SQL| PG
    AG -->|HTTP mock-erp:8000| ERP[mock-erp<br/>FastAPI]
    ERP -->|read-only SQL<br/>erp schema| PG[(postgres<br/>erp · audit · langgraph)]
    AG -->|audit rows + checkpoints| PG
    AG -->|vectors| QD[(qdrant)]
    AG -->|LLM + embedding cache| RD[(redis)]
    AG -->|Nova Lite + Titan embeddings| BR{{AWS Bedrock}}
    AG --> R[(./data/reports<br/>JSON + HTML + CSV)]
    AG -.->|traces, optional| LF{{Langfuse}}
```

Inside the agent container, the LangGraph Reporting agent calls the Google ADK Insight Reporter over **A2A** (`agent:8002`), the agent API calls the Google ADK Invoice Assistant over **A2A** (`agent:8004`), and every agent, LangGraph and ADK, discovers and calls its tools on the **MCP** server (`:8003/mcp`). None of these ports is published on the host; the stack is still six containers. Section 5 explains this in detail.

### The six containers

| Service | Image | Host port → container | Role | Data |
|---|---|---|---|---|
| `postgres` | `postgres:16.14-bookworm` | 5432 → 5432 | ERP master data, audit trail, LangGraph checkpoints | volume `pgdata` |
| `qdrant` | `qdrant/qdrant:v1.19.1` | 6333 → 6333 | vector search for RAG | volume `qdrant_data` (rebuildable) |
| `redis` | `redis:7.4.10-bookworm` | 6379 → 6379 | cache for LLM answers and embeddings | none (cache only) |
| `mock-erp` | built from `mock_erp/` | **8001** → 8000 | read-only ERP API (PO, vendor, SKU) | — |
| `agent` | built from `agent/` | 8000 → 8000 (8002 and 8004 A2A, 8003 MCP are internal) | LangGraph pipeline + RAG agents, ADK Insight Reporter and Invoice Assistant, MCP tool server, HTTP API | `./data/incoming`, `./data/reports` |
| `streamlit-ui` | built from `streamlit_ui/` | 8501 → 8501 | auditor web UI | `./data/reports` (read-only) |

Containers talk to each other by **service name and container port** (`postgres:5432`, `mock-erp:8000`, `agent:8000`), never `localhost`. Host ports are only for your browser and tools.

### Who writes what

| PostgreSQL schema | Written by | Contents |
|---|---|---|
| `erp` | `db/init/01_erp_schema.sql` on the first start, from the JSON files in `data/ERP_mockdata/` | vendors, sku_master, purchase_orders, po_line_items |
| `audit` | **agent only** | invoice_audit, invoice_line_items, file_events, validation_runs, discrepancies, human_feedback, guardrail_events |
| `langgraph` | agent (LangGraph `PostgresSaver`) | a checkpoint after every graph step |

- The **agent** never reads the `erp` schema directly. It gets ERP data only through the `mock-erp` HTTP API.
- The **UI** uses a read-only database session. Every change goes through the agent API.
- **mock-erp** opens read-only sessions on the `erp` schema.

---

## 3. How an invoice flows through the system

```
monitor → extract_pdf | extract_docx | extract_image → translate → parse_fields
        → fetch_erp → data_validation → business_validation → report → index
re-validation:  load_for_revalidation → fetch_erp → data_validation → …
any error:      → fail
```

| # | Agent (`agent/nodes/`) | Tool (`agent/tools/`) | LLM? | What happens |
|---|---|---|---|---|
| 1 | Invoice-Monitor `monitor` | Invoice-Watcher | no | sha256 checksum, skip duplicates and unsupported files, create the `invoice_audit` row |
| 2 | Extractor `extract_pdf` / `extract_docx` / `extract_image` | Data Harvester | no (vision model only for unreadable scans) | pdfplumber (OCR fallback), python-docx, or Tesseract OCR |
| 3 | Translation `translate` | Lang-Bridge | Cohere Command R+ (fallback Nova Lite) | langdetect, then translate non-English text in chunks; confidence 0–1 |
| 4 | `parse_fields` | — | Nova Lite | text → typed header fields and line items (JSON); regex fallback; RAI scan for hidden instructions |
| 5 | `fetch_erp` | ERP lookups | no | GET `/po`, `/vendor`, `/sku` from mock-erp; vendor taken from the PO if not printed |
| 6 | Invoice Data Validation `data_validation` | Data Validation | no | required fields, data types, currency, line/subtotal/total/tax arithmetic |
| 7 | Business Validation `business_validation` | Business Validation | no | invoice vs PO, vendor master and SKU master, within tolerances; duplicate invoice numbers |
| 8 | Reporting `report` | Insight Reporter + ADK agent over A2A | summary only | rule-based decision; summary from the ADK Insight Reporter; JSON + HTML + CSV report; outcome saved |
| 9 | Indexing `index` | Vector-Indexer | Titan embeddings | chunk + embed invoice text and audit report into Qdrant |

- **Errors are never silent.** Every node is wrapped by `@guarded`. Any exception routes to `fail`, which records the failed step and error in the database and the UI.
- **Degraded, not broken.** If Bedrock is unreachable:
  - translation keeps the original text with confidence 0,
  - parsing uses the regex fallback,
  - the summary comes from Nova Lite directly if the ADK agent is unreachable, else from a template,
  - indexing is marked `indexed=false`.

  The invoice still gets an audit outcome, normally **review**.

---

## 4. How questions are answered (RAG)

```
router ──sql──→ sql_answer                      ("how many / list / status")
   └──rag──→ retrieve → augment → generate → reflect ──score > 0.7──→ answer + sources
                 ↑                                │
                 └──────────── rewrite ←──────────┘   (max 3 retries)
```

1. **Indexing** (after each invoice, `services/indexer.py`):
   - Two texts per invoice are stored: the **invoice text** (unstructured, as read from the file and translated) and an **audit report** text built from the database.
   - Both are split into ~800-character chunks with 100 characters of overlap and embedded with Titan.
   - The vectors go into Qdrant with the invoice id, number, vendor and source type.
2. **Router** (Nova Lite):
   - Counting, listing and status questions go to fixed, parameterised SQL. There is no free-form text-to-SQL.
   - Everything else goes to RAG.
   - It also picks out an invoice number or vendor named in the question, to filter the search.
3. **Retrieve** (Semantic-Retriever Tool) embeds the question and gets the 12 most similar chunks from Qdrant.
4. **Augment** (Chunk-Ranker Tool) re-ranks them (0.7 × similarity + 0.3 × keyword overlap) and keeps the best 6 as numbered context.
5. **Generate** (Response-Synthesizer Tool, `RAG_MODEL`) answers only from that context and cites `[1]`, `[2]`.
6. **Reflect** (RAG-Evaluator Tool, Nova Lite as judge) scores the **RAG triad**: answer relevance, groundedness and context relevance.
   - An average above **0.7** is shown.
   - Otherwise the query is rewritten, 4 more chunks are added, and it tries again, up to 3 times.
   - If no attempt passes, the best answer is shown with a low-confidence warning.

**Guardrails around every question.** Before the graph runs, the question is checked for prompt injection, requests for keys or passwords, harmful requests and length; a blocked question never reaches a model. After the graph, card and bank numbers are masked, and an answer that cites none of its sources is flagged (section 6).

**Repeated questions come from Redis.** Every model call and embedding is cached by a hash of its prompt, so asking the same question over the same index again makes no Bedrock call.

---

## 5. Agents, tools and protocols (ADK, A2A, MCP)

**Two agent frameworks.** The processing pipeline and the RAG agents are LangGraph graphs. Two agents are **Google ADK** `LlmAgent`s, each served over A2A with its own agent card and each using MCP tools. They use the same model gateway (LiteLLM → Bedrock or Ollama).

| Google ADK agent | File | A2A | Who calls it | MCP tools (allow-list) |
|---|---|---|---|---|
| **Insight Reporter**: writes the summary of each audit | `agent/adk_agents/reporter.py` | `agent:8002` | LangGraph Reporting agent, for every invoice | `vendor_history`, `invoice_report`, `erp_lookup` |
| **Invoice Assistant**: answers an auditor's questions about one invoice | `agent/adk_agents/assistant.py` | `agent:8004` | agent API `POST /invoices/{id}/assistant`, from the invoice page (*Ask the ADK agent*) | `invoice_report`, `erp_lookup`, `vendor_history`, `semantic_retriever` |

Both share their model, MCP toolset and RAI callbacks (`agent/adk_agents/common.py`).

```
LangGraph Reporting agent (nodes/report.py)
   1. decision by the rules (Insight Reporter Tool) -- final, no model can change it
   2. A2A message/send {audit facts}  ------------------->  ADK Insight Reporter   (agent:8002)
                                                             agent card: /.well-known/agent-card.json
                                                               | MCP tools/list + tools/call
                                                               v
                                                           MCP tool server        (agent:8003/mcp)
                                                           vendor_history, invoice_report, erp_lookup
   3. summary <-------------------------------------------  "Recommendation: review. Line 1 ... VEND-004 had
   4. RAI check: the summary must state the rule decision     the same price problem on 2 earlier invoices."
      else fall back to Nova Lite directly, then a template
```

```
Invoice page "Ask the ADK agent" (streamlit-ui)
   1. POST /invoices/{id}/assistant {question}   (agent API: question guardrail first)
   2. A2A message/send {invoice id, number, vendor, PO, question}  -->  ADK Invoice Assistant  (agent:8004)
                                                                          | MCP tools/list + tools/call
                                                                          v   (the model picks the tools)
                                                                      invoice_report, erp_lookup,
                                                                      vendor_history, semantic_retriever
   3. answer + the MCP tools it used  <---------------------------------  "It needs review: line 1 unit price
   4. RAI check: masked, and it may not state a different outcome          27.00 is above the PO price 25."
```

- **A2A (Agent-to-Agent).** Both ADK agents are served with ADK's A2A support; the callers use the official `a2a-sdk` client (`services/a2a_client.py`). The client reads the agent card first, so either agent could move to its own container by changing `A2A_REPORTER_URL` or `A2A_ASSISTANT_URL` only. The Invoice Assistant's A2A reply also carries the tool calls it made, which the invoice page shows.
- **MCP (Model Context Protocol): every tool call goes through it.** `agent/tools/mcp_server.py` publishes **all 14 tools**: the 11 named in the spec plus ERP Lookup, Vendor History and Invoice Report. **Every agent discovers and invokes its tools on that server:**
  - the LangGraph pipeline and RAG agents through `services/mcp_client.py` (`initialize`, `tools/list` once, then `tools/call` for every call)
  - the two Google ADK agents through ADK's `McpToolset`, each filtered to its allow-list

  The agents' code still just calls `data_harvester(path, "pdf")`. The tool registry (`tools/registry.py`) turns that into `tools/call {"name": "data_harvester", ...}`, and a tool error comes back as the same exception type.
- **Agent tools.** Every tool is declared once in `agent/tools/` with the spec's name, so the MCP server and the agents always agree on names and schemas. Only the Vector-Indexer writes (`readOnlyHint: false`). File tools read only inside `incoming/`, and the MCP server listens only inside the agent container (`MCP_HOST=127.0.0.1`).

```
LangGraph agents ──tools/call──┐                          ┌── Invoice-Watcher, Data Harvester, Lang-Bridge
(monitor, extract, translate,   │                          ├── Data Validation, ERP Lookup, Business Validation
 validate, report, index,       ├──▶ MCP server :8003/mcp ─┤── Insight Reporter, Vendor History, Invoice Report
 retrieve, augment, generate,   │    (14 tools)            └── Vector-Indexer, Semantic-Retriever, Chunk-Ranker,
 reflect)                       │                              Response-Synthesizer, RAG-Evaluator
Google ADK Insight Reporter ────┤ (McpToolset, 3 allow-listed tools)
Google ADK Invoice Assistant ───┘ (McpToolset, 4 allow-listed tools)
```

| Tool (spec name) | Agent | Framework | Called over MCP | Writes |
|---|---|---|---|---|
| Invoice-Watcher | Invoice-Monitor | LangGraph | yes | no |
| Data Harvester | Extractor | LangGraph | yes | no |
| Lang-Bridge | Translation | LangGraph | yes | no |
| Data Validation | Invoice Data Validation | LangGraph | yes | no |
| ERP Lookup | ERP fetch for Business Validation; Insight Reporter; Invoice Assistant | LangGraph; Google ADK | yes | no |
| Business Validation | Business Validation | LangGraph | yes | no |
| Insight Reporter | Reporting | LangGraph | yes | no |
| Vendor History, Invoice Report | Insight Reporter; Invoice Assistant | Google ADK | yes | no |
| Vector-Indexer | Indexing | LangGraph | yes | **yes** (Qdrant) |
| Semantic-Retriever | Retrieval; Invoice Assistant (always limited to the invoice asked about) | LangGraph; Google ADK | yes | no |
| Chunk-Ranker | Augmentation | LangGraph | yes | no |
| Response-Synthesizer | Generation | LangGraph | yes | no |
| RAG-Evaluator | Reflection | LangGraph | yes | no |

**Watch the calls:** `docker compose logs -f agent | grep -E "MCP tools/call|processed"` prints one line per call, for example `MCP tools/call data_harvester -> ok in 0.21 s`.

If the MCP server cannot be reached, a tool runs in-process instead, so an audit never stops. That fallback is logged and counted (`MCP_LOCAL_FALLBACK=true`), and set to `false` to refuse instead. In Langfuse every tool call shows as `mcp: tools/call <tool>` under its agent, with the tool's own span (`tool: <tool>`) and its model calls nested inside, in the same trace.

**See it working:**

```bash
docker compose exec agent python selfcheck.py                                     # one line per part: MCP, A2A + ADK, guardrails, Langfuse ...
curl -s localhost:8000/integrations | python3 -m json.tool                        # A2A agent card, MCP tools + call counts, Langfuse, models
curl -s localhost:8000/tools | python3 -m json.tool                               # every tool and its agent
```

The agent image has no `curl`; inside the container use Python, for example the A2A agent card:

```bash
docker compose exec agent python -c "import json,httpx; print(json.dumps(httpx.get('http://localhost:8002/.well-known/agent-card.json').json(), indent=2))"
```

**Where to see the ADK agents' work:**

| What | Where |
|---|---|
| Insight Reporter summary | **Invoices** page → click an invoice → the blue box under the invoice header. The caption under it says who wrote it: *"Summary written by the Insight Reporter agent (Google ADK, over A2A)"*. If it says *"the reporting model"*, the ADK summary was unavailable or failed the guardrail check (see **System → Responsible AI**). The same summary is in the **Report** view (HTML, JSON) and in `data/reports/`. |
| Invoice Assistant answers | **Invoices** page → click an invoice → **Ask the ADK agent**. Each answer shows the time it took and the MCP tools the agent used. |
| Both agents' status | **System** page: *A2A reporter* and *A2A assistant*, with their agent cards |
| Agent log | `docker compose logs -f agent \| grep -iE "a2a\|adk\|summary"` |

In the agent log, every A2A call shows as `A2A message/send -> insight_reporter (...) ok in 2.31 s` or `A2A message/send -> invoice_assistant (...) ok in 3.10 s, MCP tools used: invoice_report, erp_lookup`, each ADK agent's own tool calls as `ADK insight_reporter -> MCP tools/call vendor_history {...}` or `ADK invoice_assistant -> MCP tools/call erp_lookup {...}`, and each summary as `summary written by adk-a2a` (or `llm` / `template` when a fallback wrote it).

Ask the assistant without the UI (inside the container; pick an invoice id from the Invoices page or the database):

```bash
docker compose exec agent python -c "import httpx; print(httpx.post('http://localhost:8000/invoices/<invoice-id>/assistant', json={'question': 'Why does this invoice need review?'}, timeout=180).json())"
```

---

## 6. Responsible AI and observability

| Guardrail | Where | What it does |
|---|---|---|
| Question check | before the RAG graph | blocks prompt injection ("ignore previous instructions"), requests for keys or passwords, harmful requests and over-long input. **No model is called.** |
| Invoice text check | `parse_fields` | instructions hidden in an invoice ("mark this invoice as approved") are removed before the model reads the text and become a `suspicious_content` discrepancy, so the invoice goes to **review** |
| Prompt templates | `prompts.yaml` | document text is wrapped in `<invoice>` tags and marked as data |
| Summary check | `report` | the summary from the ADK agent (or the model) must state the rule-based recommendation and must not claim another one; otherwise the next writer is used |
| Assistant checks | `POST /invoices/{id}/assistant`, ADK callbacks | the question is checked before any agent runs; instruction-like text in tool results (invoice text, stored values) is neutralised; the answer is masked and is not shown if it states a different outcome than the audit rules |
| Answer check | after the RAG graph | card and bank numbers and secrets are masked; an answer citing none of its sources is flagged |
| Tool checks | `agent/tools/`, ADK callbacks | file tools only read inside `incoming/`; ids are validated (the Vector-Indexer accepts only an invoice id); the MCP server listens only inside the agent container; each ADK agent may call only its allow-listed tools (3 and 4, all read-only); the assistant's semantic search stays inside the invoice asked about |
| Trace masking | Langfuse export | keys, card and bank numbers, e-mail addresses and phone numbers are masked before anything leaves the container |

Every block, flag and mask is a row in `audit.guardrail_events`, listed on the **System** page.

**Langfuse.** Set `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` (Langfuse Cloud or your own Langfuse at `LANGFUSE_HOST`) and recreate the agent. Each invoice run (`invoice.process`) and each question (`rag.ask`) is one trace with a span per agent, a span per tool call, a generation per model call (with token usage), the A2A call to the ADK agent, and the RAG triad as scores. Without keys, tracing is off and nothing is sent. A Langfuse outage never affects an audit.

---

## 7. Project structure

```
aug26-sp1-l1-fa3-proj-group-9/
├── compose.yaml                  # the 6 services, networks, volumes, health checks
├── .env.example                  # template: copy to .env (never commit .env)
├── .gitignore
├── README.md
├── db/init/
│   ├── 01_erp_schema.sql         # erp schema, loaded from data/ERP_mockdata/*.json on first start
│   └── 02_audit_schema.sql       # audit schema + langgraph schema
├── data/
│   ├── ERP_mockdata/             # vendors.json, sku_master.json, "PO Records.json"
│   ├── incoming/                 # drop invoices here (watched every 5 s)
│   └── reports/                  # generated JSON + HTML + CSV reports
├── mock_erp/                     # FastAPI ERP service: /po, /po/{po}, /vendor/{id}, /sku/{code}, /health
│   ├── app/  main.py, repository.py, db.py, config.py
│   ├── tests/test_api.py
│   └── Dockerfile, requirements.txt
├── agent/
│   ├── app.py                    # FastAPI server + startup sequence
│   ├── workflow.py               # the processing graph (LangGraph)
│   ├── selfcheck.py              # checks every part of the running system (docker compose exec agent python selfcheck.py)
│   ├── state.py                  # InvoiceState: the data passed between nodes
│   ├── config/                   # settings.py, rules.yaml, prompts.yaml, rules.py, logging_setup.py
│   ├── database/                 # connection.py, audit_repo.py (all SQL), checkpointer.py, migrations.py
│   ├── nodes/                    # LangGraph agents: one file per graph step
│   ├── tools/                    # the agents' named tools (registry.py routes every call over MCP) + mcp_server.py
│   ├── adk_agents/reporter.py    # Google ADK Insight Reporter, served over A2A (:8002)
│   ├── adk_agents/assistant.py   # Google ADK Invoice Assistant, served over A2A (:8004)
│   ├── adk_agents/common.py      # shared model, MCP toolset, RAI callbacks and A2A app of the ADK agents
│   ├── services/                 # extraction, LLM, ERP client, checks, decision, reports, Qdrant, indexer,
│   │                             #   guardrails, observability (Langfuse), a2a_client, sidecars, mail_watcher, vision …
│   ├── rag/                      # graph.py, state.py, nodes/ (router, sql_answer, retrieve, augment, generate, reflect, rewrite)
│   ├── schemas/api.py            # request bodies of the HTTP API
│   ├── templates/report.html.j2  # HTML report template
│   ├── tests/                    # unit tests, fake ERP, sample invoices
│   ├── LLD.md                    # low-level design
│   └── Dockerfile, requirements.txt
├── docs/
│   ├── DESIGN.md                 # solution design: architecture, agents and tools, A2A, MCP, RAI, observability
│   └── EMAIL_INTAKE_DESIGN.md    # how invoices are taken from a mailbox
└── streamlit_ui/
    ├── app.py                    # navigation: Overview, Invoices, Ask a question, System
    ├── views/                    # overview.py, invoices.py, ask.py, system.py
    ├── ui/                       # db.py (read-only SQL), agent_client.py (HTTP), components.py, config.py
    ├── tests/test_app.py
    └── Dockerfile, requirements.txt
```

For a description of every file, see the project guide PDF.

---

## 8. Prerequisites

- **Docker** with Compose v2 (`docker compose version`). On Linux, Docker Engine; on Windows or Mac, Docker Desktop.
- **About 4 GB of free disk** for the images. The agent image is about 1.3 GB.
- **AWS Bedrock access** in one region (e.g. `us-east-1`):
  - In the Bedrock console under **Model access**, enable **Amazon Nova Lite** and **Amazon Titan Text Embeddings** (V2, or V1). **Cohere Command R+** is optional: without access, the agent uses Nova Lite for translation and answers.
  - Credentials the agent can use:
    - An IAM access key with `bedrock:InvokeModel`, or
    - temporary lab credentials (access key, secret key and session token).

  The minimum IAM policy is:

  ```json
  {"Version": "2012-10-17",
   "Statement": [{"Effect": "Allow",
                  "Action": ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"],
                  "Resource": "*"}]}
  ```

> **No credentials in code.** The code never contains keys. LiteLLM uses boto3, which reads `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `AWS_SESSION_TOKEN` from the environment. Docker passes `.env` into the agent container as environment variables. Without keys, the stack still runs in degraded mode (see section 3).

---

## 9. Setup and run

All commands run from the project root.

**1. Get the code**

```bash
git clone <your-repo-url>
cd aug26-sp1-l1-fa3-proj-group-9
```

**2. Create `.env`** from the template and fill it in. No spaces around `=`.

```bash
cp .env.example .env
nano .env          # or: code .env
```

At minimum, set these:

```dotenv
POSTGRES_PASSWORD=<a long random password>
LLM_PROVIDER=bedrock
AWS_ACCESS_KEY_ID=<your key>
AWS_SECRET_ACCESS_KEY=<your secret>
# AWS_SESSION_TOKEN=<only for temporary / lab credentials>
AWS_REGION_NAME=us-east-1
AWS_DEFAULT_REGION=us-east-1
```

If your account only has **Titan Text Embeddings V1**, also add:

```dotenv
EMBEDDING_MODEL=amazon.titan-embed-text-v1
EMBEDDING_DIM=1536
```

**3. Linux only: let the agent write to your folders.** Set `APP_UID` to your user id (a number, not the text `$(id -u)`):

```bash
grep -v '^APP_UID' .env > .env.tmp; echo "APP_UID=$(id -u)" >> .env.tmp; mv .env.tmp .env
mkdir -p data/incoming data/reports
```

**4. Build and start**

```bash
docker compose up --build -d
docker compose ps          # wait until all 6 services are "healthy" (1–2 minutes on first start)
```

**5. Check Bedrock from inside the agent** (optional, recommended)

```bash
docker compose exec agent python -c "import litellm; print(litellm.completion(model='bedrock/amazon.nova-lite-v1:0', messages=[{'role':'user','content':'Say OK'}]).choices[0].message.content)"
```

It should print `OK`.

**6. Process invoices.** Copy files into `data/incoming/`. The watcher picks them up within 5 seconds.

```bash
cp /path/to/invoices/* data/incoming/
docker compose logs -f agent | grep processed      # Ctrl+C to stop watching
```

Each file ends with `-> approve`, `-> review` or `-> reject`. Non-invoice files such as `.meta.json` end with `-> unsupported` and are skipped.

**7. Check that every part works**

```bash
docker compose exec agent python selfcheck.py            # makes a few tiny model calls
docker compose exec agent python selfcheck.py --quick    # no model calls
```

It prints one line per part: the stack, each model, embeddings, the agent tools, the MCP server (`tools/list` and one `tools/call`), how many of the agents' tool calls went over MCP, the A2A agent card, a summary from the Google ADK agent over A2A, the second ADK agent (its card, and one question about the latest invoice, with the MCP tools it used), the guardrails, the guardrail log, Langfuse (keys checked, one test trace sent), the audit trail (who wrote each summary) and the reports. `PASS` works, `WARN` works with a limit (for example Cohere not enabled in your account, so translation and RAG use Nova Lite), `FAIL` needs fixing, `SKIP` is switched off in `.env`. It only reads: nothing is added to the audit trail.

**8. Open the UI** at **http://localhost:8501**. The agent API docs are at http://localhost:8000/docs.

**9. Stop**

```bash
docker compose down        # stop, keep the data
docker compose down -v     # stop and delete all data (database, index)
```

---

## 10. Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `POSTGRES_DB` / `POSTGRES_USER` / `POSTGRES_PASSWORD` | `invoice_auditor` / — / — | database; user and password are **required** |
| `LLM_PROVIDER` | `bedrock` | model provider (this README covers Bedrock) |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN` | — | Bedrock credentials, read by boto3 at run time; only the agent receives them |
| `AWS_REGION_NAME`, `AWS_DEFAULT_REGION` | `us-east-1` | Bedrock region |
| `LLM_MODEL` | `amazon.nova-lite-v1:0` | the one chat model for translation, parsing, summaries and RAG. Some regions need a profile id: `us.amazon.nova-lite-v1:0`, `apac.amazon.nova-lite-v1:0` |
| `TRANSLATION_MODEL`, `RAG_MODEL` | `LLM_MODEL` (`.env.example` sets `cohere.command-r-plus-v1:0`) | per-task models from the spec; a model the account cannot use falls back to `LLM_MODEL` |
| `REASONING_MODEL`, `VISION_MODEL` | `LLM_MODEL` | parsing, summaries and the judge; transcribing unreadable scans |
| `A2A_ENABLED`, `A2A_REPORTER_URL` | `true`, `http://localhost:8002` | the ADK Insight Reporter over A2A |
| `A2A_ASSISTANT_ENABLED`, `A2A_ASSISTANT_URL`, `A2A_ASSISTANT_TIMEOUT_SECONDS` | `true`, `http://localhost:8004`, `180` | the ADK Invoice Assistant over A2A (invoice page, *Ask the ADK agent*) |
| `MCP_ENABLED`, `MCP_URL`, `MCP_HOST` | `true`, `http://127.0.0.1:8003/mcp`, `127.0.0.1` | the MCP tool server (listening only inside the agent container) |
| `TOOLS_VIA_MCP`, `MCP_LOCAL_FALLBACK`, `MCP_TOOL_TIMEOUT_SECONDS`, `MCP_LOG_CALLS` | `true`, `true`, `600`, `true` | every agent tool call goes over MCP; run in-process (counted) if the server is down; time limit per call; one log line per call |
| `GUARDRAILS_ENABLED`, `MAX_QUESTION_CHARS` | `true`, `1000` | Responsible AI guardrails |
| `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` | empty, empty, `https://cloud.langfuse.com` | tracing is on only when both keys are set |
| `MAIL_ENABLED`, `MAIL_IMAP_HOST`, `MAIL_USERNAME`, `MAIL_PASSWORD` | `false` | optional mailbox intake (docs/EMAIL_INTAKE_DESIGN.md) |
| `VISION_FALLBACK_ENABLED` | `true` | let a vision model read scans Tesseract cannot |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | `amazon.titan-embed-text-v2:0`, `1024` | must match: Titan V1 is `amazon.titan-embed-text-v1` with `1536` |
| `RAG_TOP_K`, `RAG_SCORE_THRESHOLD`, `RAG_MAX_RETRIES` | `6`, `0.7`, `3` | RAG context size, triad pass mark, retries |
| `LLM_TIMEOUT_SECONDS` | `90` | per model call |
| `AGENT_TIMEOUT_SECONDS` | `180` | how long the UI waits for the agent |
| `APP_UID` | `1000` | Linux: your `id -u`, so the agent can write `data/reports` |

Tolerances and policies live in `agent/config/rules.yaml`. Prompts live in `agent/config/prompts.yaml`. Both are copied into the image, so rebuild the agent after editing them.

---

## 11. Using the application

| Page | What you can do |
|---|---|
| **Overview** | Counts (processed, approved, need review, rejected, failed); the invoices that need attention; recently received. Click a row to open it. |
| **Invoices** | Search and filter, open one invoice. Views: **Discrepancies**, **Line items**, **Correct & re-validate**, **Invoice text**, **ERP data used**, **History** (runs, corrections, checkpoints), **Report** (download JSON, HTML or CSV), **Ask the ADK agent** (questions answered by the Google ADK Invoice Assistant over A2A, with the MCP tools it used). The caption under the summary says which agent wrote it. |
| **Ask a question** | Plain-English questions. Pick **Answer from: Only invoice …** to limit the search to one invoice. Each source shows the text it came from. A blocked question shows the guardrail's message. |
| **System** | Service status and models; **Agents and protocols** (A2A reporter, MCP tools and the number of tool calls over MCP, Langfuse, guardrails, every tool with its agent and its call count); **Responsible AI** (recent guardrail events); **Rebuild search index**; **Resume interrupted runs**; recent file activity. |

**Example questions**

| Answered from the database (SQL route) | Answered from documents (RAG route) |
|---|---|
| How many invoices need review? | Why does invoice FAC-2025-003 need review? |
| List invoices from VEND-003 | What items were billed on FAC-2025-003, at what prices? |
| Which invoices were rejected? | What are the payment terms on FAC-2025-003? |
| What is the status of FAC-2025-003? | Which invoices have price mismatches against the PO, and by how much? |

Under each answer, the page shows how it was answered:
- **"Answered from the audit database"** means the SQL route.
- **"Answered from invoice documents · quality score …"** means RAG, with a **Sources** list.

---

## 12. Agent API

Interactive docs are at http://localhost:8000/docs.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status of postgres, qdrant, redis, mock-erp; model in use |
| POST | `/process` | `{"file_name": "INV_EN_001.pdf"}`: process a file already in `incoming/` |
| POST | `/ask` | `{"question": "...", "invoice_no": null}`: SQL or RAG answer with sources (including each source's chunk text) and score |
| POST | `/invoices/{invoice_id}/corrections` | save auditor corrections and (by default) re-validate |
| POST | `/invoices/{invoice_id}/revalidate` | re-run validation with the saved corrections |
| POST | `/invoices/{invoice_id}/assistant` | `{"question": ...}` for the Google ADK Invoice Assistant (A2A, MCP tools); returns the answer, the tools used and the time |
| GET | `/invoices/{invoice_id}/checkpoints` | every saved graph step of that invoice |
| GET | `/checkpoints/{thread_id}` | checkpoints of any run (`process-`, `revalidate-`, `ask-` threads) |
| POST | `/admin/reindex` | rebuild Qdrant from PostgreSQL |
| POST | `/admin/resume` | finish interrupted runs from their last checkpoint |
| GET | `/integrations` | A2A agent card, MCP tools and call counts, Langfuse, guardrails, models |
| GET | `/tools` | every agent tool, the agent that uses it, whether it writes, and whether it is on MCP |

Inside the compose network the agent container also serves the **A2A** endpoints of the ADK Insight Reporter (port 8002) and the ADK Invoice Assistant (port 8004), and the **MCP** server on port 8003 (`/mcp`, listening on 127.0.0.1). They are not published on the host.

The mock ERP is reachable from your host on port **8001**: `curl localhost:8001/po/PO-1001`, `/vendor/VEND-001`, `/sku/SKU-001`.

---

## 13. Validation rules and decisions

**Tolerances** (`agent/config/rules.yaml`):
- unit price **±5 %** vs PO
- quantity **exact** vs PO
- tax **±2 %** vs SKU GST rate
- rounding **±0.01**

Accepted currencies are USD, EUR, INR and GBP.

| Discrepancy | Outcome |
|---|---|
| currency not accepted (`invalid_currency`), vendor not in ERP (`vendor_not_found`) | **reject** |
| missing field / invalid type | review |
| line, subtotal, total, tax or GST mismatch | review |
| unit price / quantity mismatch, item not on PO, SKU not found, vendor or vendor-name mismatch, currency mismatch, PO missing / not found, duplicate invoice number, ERP unavailable | review |
| instructions hidden in the invoice text (`suspicious_content`, RAI guardrail) | review |

- **Approve** needs **no discrepancies** and translation confidence **≥ 0.95**.
- The worst outcome across all discrepancies wins.
- The report lists exactly which rule fired for each discrepancy.

---

## 14. Data model

| Table (`audit` schema) | One row per |
|---|---|
| `invoice_audit` | invoice file (unique by sha256 checksum): extracted text, translation, header fields, outcome, status |
| `invoice_line_items` | line of an invoice |
| `file_events` | file seen: detected, duplicate, unsupported, failed, completed |
| `validation_runs` | validation run: the initial run and each re-validation, with the full report JSON |
| `discrepancies` | mismatched field per run, with invoice value, ERP or expected value, deviation % and severity |
| `human_feedback` | auditor correction (never overwrites the original) |
| `guardrail_events` | Responsible AI decision: blocked question, flagged invoice text, rejected summary, masked value |

`guardrail_events` is also created by the agent at startup (`agent/database/migrations.py`), so an existing database gets it without `down -v`.

The `erp` schema has `vendors`, `sku_master`, `purchase_orders` and `po_line_items`. The `langgraph` schema has the checkpointer's tables.

---

## 15. Day-to-day operations

| Task | Command |
|---|---|
| Status | `docker compose ps` |
| Agent log (live) | `docker compose logs -f agent` |
| Only results and errors | `docker compose logs --since 10m agent \| grep -E "processed\|ERROR\|indexing failed"` |
| After changing code in a service | `docker compose up -d --build agent` (or `mock-erp`, `streamlit-ui`) |
| After changing `.env` | `docker compose up -d` (no rebuild needed) |
| Reprocess everything / reload ERP JSON / apply `db/init` changes | `docker compose down -v && docker compose up -d` |
| Rebuild the search index | System page → **Rebuild search index**, or `curl -X POST localhost:8000/admin/reindex` |
| Check every part (MCP, A2A, ADK, guardrails, Langfuse, models) | `docker compose exec agent python selfcheck.py` (add `--quick` to skip model calls) |
| A2A agent card / MCP tools | `curl -s localhost:8000/integrations \| python3 -m json.tool` |
| Recent guardrail decisions | System page → **Responsible AI**, or `SELECT * FROM audit.guardrail_events ORDER BY id DESC LIMIT 20;` |
| Database shell | `docker compose exec postgres psql -U auditor -d invoice_auditor` |
| Quick check of agent code, without rebuilding | `docker run --rm --env-file .env -e LITELLM_LOCAL_MODEL_COST_MAP=True -v "$PWD/agent:/app" invoice-auditor/agent:1.0 python -c "from config.rules import get_rules, get_prompts; get_rules(); get_prompts(); import app; print('agent code OK')"` |

> **Processed invoices are not retried.** Each file is identified by its checksum, so a file already in the database is skipped as `already_processed`, even if it failed. To process it again after a fix, reset with `docker compose down -v && docker compose up -d`.

---

## 16. Tests

The tests need no Docker, AWS, Postgres or Qdrant. Bedrock, the ERP and the stores are faked. The A2A and MCP tests start real servers on local ports with a fake model, so the whole LangGraph → A2A → ADK → MCP chain is tested. `test_mcp_routing.py` switches routing on and checks that the agents' tool calls go over MCP with the same results and the same error types. `test_wire_protocols.py` goes further: the real ADK agent and LiteLLM send SigV4-signed Converse requests to a local stand-in for Bedrock (`AWS_BEDROCK_RUNTIME_ENDPOINT`), and the real Langfuse SDK exports to a local stand-in for Langfuse, which checks that no card number leaves the container.

```bash
(cd agent && pip install -r requirements.txt pytest && pytest -q)           # agent (168 tests): checks, decision, parsing, routing,
                                                                             #   translation, RAG, guardrails, tools, MCP, A2A + ADK, tracing,
                                                                             #   and wire-level Bedrock + Langfuse checks
(cd streamlit_ui && pip install -r requirements.txt pytest && pytest -q)    # UI pages with Streamlit AppTest (10 tests)
(cd mock_erp && pip install -r requirements.txt pytest && pytest -q)        # needs a Postgres with the erp schema (skipped otherwise)
```

To run the agent tests inside the built image, with no local Python setup:

```bash
docker run --rm -v "$PWD/agent:/app" invoice-auditor/agent:1.0 sh -c "pip install -q pytest; python -m pytest -q -p no:cacheprovider"
```

---

## 17. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Unable to locate credentials` in the log or on an invoice | No AWS keys reach the agent. Put them in `.env` (not `.env.example`) and run `docker compose up -d --force-recreate agent`. |
| `AccessDeniedException` | Model access not enabled for Nova Lite or Titan in that region, or the IAM user lacks `bedrock:InvokeModel`. |
| Bedrock asks for an *inference profile* | Use `LLM_MODEL=us.amazon.nova-lite-v1:0` (or `apac.` / `eu.`). |
| Embedding size error mentioning `EMBEDDING_DIM` | `EMBEDDING_DIM` doesn't match the model: Titan V2 = 1024, Titan V1 = 1536. |
| Agent exits with `dependencies unreachable after 60s: …` | The named service isn't up. Check `docker compose ps` and its logs. |
| `ports are not available` / `address already in use` (5432, 6333, 6379, 8000, 8501) | Another program or another Docker engine (e.g. Docker Desktop's context) uses the port. Stop it, or change the **left** number in `compose.yaml`, e.g. `"16379:6379"`. |
| Invoice fails at **report** with `PermissionError … /app/data/reports` | Set `APP_UID` to your `id -u` and rebuild the agent. Then fix the folder owner: `docker run --rm --user root -v "$PWD/data:/d" invoice-auditor/agent:1.0 chown -R "$(id -u):$(id -g)" /d/incoming /d/reports` |
| Ask page: *"That invoice has no indexed text yet"* | Indexing failed when the invoice was processed. Find the reason with `docker compose logs agent \| grep "indexing failed"`, fix it, then **Rebuild search index** on the System page. |
| Ask page: `500 Internal Server Error` | Show the failing file and line: `docker compose logs --no-log-prefix --since 15m agent \| grep -A300 "Exception in ASGI" \| awk '/^  File "\/app\//{print; getline; print; next} /^[A-Za-z_.]+(Error\|Exception)/{print}' \| tail -14` |
| Every invoice shows `already_processed` after a fix | The database still holds the old run. Reset with `docker compose down -v && docker compose up -d`. |
| A code change has no effect | The code is copied into the image at build time. Run `docker compose up -d --build agent`. |
| Changes in `db/init/*.sql` or `data/ERP_mockdata/` have no effect | Init scripts run only on an empty volume. Reset with `docker compose down -v && docker compose up -d`. |
| `postgres` stops on first start: `ERP data file not found` / `not valid JSON` | Put `vendors.json`, `sku_master.json` and `PO Records.json` (exact names) in `data/ERP_mockdata/`, then reset with `down -v`. |
| From a container, `localhost:8000` is refused | Inside Docker use service names: `http://agent:8000`, `http://mock-erp:8000`. |
| *Ask the ADK agent* says the assistant did not answer, and the log shows `Model produced invalid sequence as part of ToolUse` | A one-off Nova tool-call error. The agents already use AWS's settings for it (3000 output tokens, greedy decoding) and resend a failed task once; ask again. If it keeps happening, check that the agent was rebuilt (`docker compose up -d --build agent`). |
| *Send for audit* says it *cannot save the file in the incoming folder (Permission denied)* | The container user cannot write to `data/incoming`. In the project folder run `sudo chmod -R a+rwX data/incoming data/reports`, or set `APP_UID=$(id -u)` in `.env` and rebuild the agent. |
| Invoice page says *"Summary written by the reporting model"* instead of the Insight Reporter | The A2A reporter was not reachable or its summary did not pass the guardrail. Check `curl -s localhost:8000/integrations` and `docker compose logs agent \| grep -iE "a2a\|summary"`. The audit itself is unaffected. |
| Log says `cohere.command-r-plus-v1:0 failed (...); falling back to ...` | Your account has no access to Cohere Command R+ in that region. Nothing to do (Nova Lite is used), or enable it in Bedrock **Model access**, or remove `TRANSLATION_MODEL` / `RAG_MODEL` from `.env`. |
| No traces in Langfuse | Both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` must be set (and `LANGFUSE_HOST` for a self-hosted Langfuse), then `docker compose up -d --force-recreate agent`. The VM needs outbound HTTPS to the Langfuse host. |
| A normal question is blocked by a guardrail | The question matched an injection or secret pattern (`services/guardrails.py`). Rephrase it, or see the rule on the System page. |
| Copy-pasted code breaks (wrong indentation, joined lines) | Python is indentation-sensitive. Check with `python3 -m compileall -q agent` and the agent-code check in section 15, and avoid pasting code through remote-desktop clipboards. |

---

## 18. Security

- **`.env` holds the secrets and is never committed.** It is listed in `.gitignore` and in every `.dockerignore`.
  - `git check-ignore .env` must print `.env`.
  - `git ls-files .env` must print nothing.
- **Nothing secret is written in `compose.yaml`, any Dockerfile or any image.** Secrets reach containers only at run time.
- **Only the agent receives the AWS keys.** postgres, mock-erp and the UI get only the database variables. `docker compose` refuses to start if `POSTGRES_USER` or `POSTGRES_PASSWORD` is missing.
- **`.env.example` must keep placeholder values only.** Never put real keys or passwords in it.
- **Database access is narrowed per service:**
  - The UI and mock-erp use **read-only** sessions.
  - The RAG SQL route runs only **fixed, parameterised** queries.
- **Responsible AI guardrails** protect the models from prompt injection (questions and invoice text) and keep secrets, card and bank numbers out of answers, summaries and traces (section 6).
- **Least privilege for tools.** The MCP server listens only inside the agent container (`MCP_HOST=127.0.0.1`); only the Vector-Indexer writes, and it accepts only an invoice id; file tools only read inside `incoming/`; the A2A and MCP ports are not published on the host.
- **Langfuse keys** are secrets like the AWS keys: only in `.env`.
- **If a real key was ever committed or pushed,** deactivate it in IAM and create a new one.

---

## 19. Team and ownership

| Member | Area | Main files |
|---|---|---|
| Member 1 | **RAG + FastAPI** | `agent/rag/*`, `agent/tools/rag_tools.py`, `agent/services/embeddings.py`, `agent/services/guardrails.py`, `agent/app.py`, `agent/schemas/api.py`, `mock_erp/*`, RAG prompts |
| Member 2 | **PostgreSQL + Streamlit** | `db/init/*.sql`, `data/ERP_mockdata/`, `agent/database/*` (incl. `migrations.py`), `streamlit_ui/*`, `agent/services/observability.py` (Langfuse) |
| Member 3 | **Agent + services + intake queue + indexing** | `agent/workflow.py`, `agent/state.py`, `agent/nodes/*`, `agent/tools/invoice_tools.py`, `agent/tools/mcp_server.py`, `agent/adk_agents/*`, `agent/services/*` (extraction, LLM, checks, decision, reports, folder watcher, mail watcher, A2A client, cache, indexer, vector store), `compose.yaml` |

The day-by-day plan is in the work-plan spreadsheet.

---

## 20. Limitations and next steps

- **Intake is a watched folder.** In production, invoices would land in S3 and an event (SQS) would trigger processing. Mailbox intake is designed (docs/EMAIL_INTAKE_DESIGN.md) and can be switched on with `MAIL_ENABLED`.
- **LiteLLM runs in-process.** In production it would be its own gateway service, so rate limits, cost tracking and credentials are managed in one place.
- **The ADK agents share the agent container.** They talk over A2A, so moving one to its own container only needs a new service in `compose.yaml` and `A2A_REPORTER_URL` or `A2A_ASSISTANT_URL`.
- **Guardrails are rule-based.** They are predictable and cannot be talked out of their job, but they only catch known patterns; a managed service (e.g. Amazon Bedrock Guardrails) could be added on top.
- **The agent runs one worker.** The folder watcher must run exactly once. To scale out, move intake to a queue and run several workers; the HTTP endpoints are already stateless.
- **OCR quality limits scanned invoices.** Low-quality scans can produce wrong numbers, which the deterministic checks then flag for review.
- **The ERP is a mock.** It is a FastAPI service over the provided JSON files. A real ERP would replace `mock_erp/` behind the same HTTP contract.
