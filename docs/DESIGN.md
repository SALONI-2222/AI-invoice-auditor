# AI Invoice Auditor: solution design

This is the design of the whole solution, including the enhancements (Google ADK, A2A, MCP, Responsible AI guardrails, Langfuse, email intake design). The README explains how to run it; `agent/LLD.md` has the low-level details of the agent service.

## 1. Architecture

Six containers on one compose network. Inside the agent container, four servers run side by side: the main API (8000), the A2A servers of the two Google ADK agents (Insight Reporter 8002, Invoice Assistant 8004) and the MCP tool server (8003), which serves every agent tool. Only 8000 is published on the host.

```mermaid
flowchart LR
    subgraph host[Docker Compose network: invoice-auditor-net]
        UI[streamlit-ui :8501<br/>human-in-the-loop dashboard]
        subgraph AGC[agent container]
            API[FastAPI :8000]
            LG[LangGraph agents<br/>pipeline + RAG]
            ADK[Google ADK<br/>Insight Reporter<br/>A2A :8002]
            ADK2[Google ADK<br/>Invoice Assistant<br/>A2A :8004]
            MCP[MCP tool server<br/>:8003/mcp]
            LG -- A2A --> ADK
            API -- A2A --> ADK2
            LG -- MCP tools/call --> MCP
            ADK -- MCP tools/call --> MCP
            ADK2 -- MCP tools/call --> MCP
            API --- LG
        end
        ERP[mock-erp :8000<br/>FastAPI]
        PG[(postgres<br/>erp · audit · langgraph)]
        QD[(qdrant<br/>vector index)]
        RD[(redis<br/>LLM cache)]
    end
    IN[(data/incoming)] --> LG
    MAIL[[mailbox<br/>optional]] -.-> IN
    UI -- HTTP --> API
    UI -. read-only SQL .-> PG
    LG -- HTTP --> ERP
    ERP -. read-only SQL .-> PG
    LG --> PG
    LG --> QD
    LG --> RD
    LG --> REP[(data/reports<br/>JSON · HTML · CSV)]
    LG -- LiteLLM --> BR{{AWS Bedrock<br/>Nova Lite · Cohere Command R+ · Titan}}
    ADK -- LiteLLM --> BR
    ADK2 -- LiteLLM --> BR
    AGC -. traces .-> LF{{Langfuse}}
```

Design rules that the code enforces:

| Rule | How |
|---|---|
| The LLM reads, code decides | Models translate, read fields and write summaries. Arithmetic, comparisons and the approve/review/reject decision are deterministic Python (`services/data_checks.py`, `business_checks.py`, `decision.py`) driven by `rules.yaml`. |
| One writer per store | Only the agent writes the `audit` schema; the UI and mock-erp use read-only sessions. The agent reads ERP data only through the mock-erp HTTP API. |
| Everything auditable | Every graph step is checkpointed; every discrepancy, correction and guardrail decision is a row. |
| Degrade, never break | Every model call has a fallback; A2A, MCP and Langfuse are optional; errors go to the `fail` agent and are recorded. |
| No secrets in code or images | Keys only in `.env`, passed to the agent at run time. |

## 2. Agents

| Agent | Framework | Tools | Model | Writes |
|---|---|---|---|---|
| Invoice-Monitor (`nodes/monitor.py`) | LangGraph | Invoice-Watcher | — | invoice row, file events |
| Extractor (`nodes/extract_*.py`) | LangGraph | Data Harvester | vision model only for unreadable scans | raw text |
| Translation (`nodes/translate.py`) | LangGraph | Lang-Bridge | Cohere Command R+ (fallback Nova Lite) | translated text, confidence |
| Field parsing (`nodes/parse_fields.py`) | LangGraph | — | Nova Lite (regex fallback) | header fields, line items |
| ERP fetch (`nodes/fetch_erp.py`) | LangGraph | ERP lookups (mock-erp HTTP) | — | ERP evidence in state |
| Invoice Data Validation (`nodes/data_validation.py`) | LangGraph | Data Validation | — | validation run, discrepancies |
| Business Validation (`nodes/business_validation.py`) | LangGraph | Business Validation | — | discrepancies |
| Reporting (`nodes/report.py`) | LangGraph | Insight Reporter; calls the ADK agent over A2A | summary only | outcome, report files |
| Insight Reporter (`adk_agents/reporter.py`) | **Google ADK** | Vendor History, Invoice Report, ERP Lookup (discovered over MCP) | Nova Lite | — (returns the summary) |
| Invoice Assistant (`adk_agents/assistant.py`) | **Google ADK** | Invoice Report, ERP Lookup, Vendor History, Semantic-Retriever (discovered over MCP) | Nova Lite | — (returns an answer) |
| Indexing (`nodes/index.py`) | LangGraph | Vector-Indexer | Titan embeddings | Qdrant points |
| RAG router (`rag/nodes/router.py`) | LangGraph | — | Nova Lite | — |
| Retrieval (`rag/nodes/retrieve.py`) | LangGraph | Semantic-Retriever | Titan embeddings | — |
| Augmentation (`rag/nodes/augment.py`) | LangGraph | Chunk-Ranker | — | — |
| Generation (`rag/nodes/generate.py`) | LangGraph | Response-Synthesizer | Cohere Command R+ (fallback Nova Lite) | — |
| Reflection (`rag/nodes/reflect.py`) | LangGraph | RAG-Evaluator | Nova Lite (judge) | — |

Why these two are ADK agents: they are the places where a free-form, tool-using agent adds value without any risk to the outcome. The Insight Reporter explains a decision and spots a recurring vendor problem; the Invoice Assistant answers an auditor's open questions about one invoice by choosing which records to look up. In both cases the decision is already made by the rules, the tools are read-only, and the output is checked by a guardrail. The two share their model, MCP toolset and RAI callbacks (`adk_agents/common.py`).

## 3. Processing flow

```
data/incoming ──► monitor ──► extract_pdf | extract_docx | extract_image ──► translate ──► parse_fields
              ──► fetch_erp ──► data_validation ──► business_validation ──► report ──► index
re-validation: load_for_revalidation ──► fetch_erp ──► …        any error: ──► fail
```

1. The file arrives in the mounted incoming folder (from a copy or, optionally, from the mailbox). The file never enters a database.
2. The Invoice-Monitor checksums it (sha256) and skips anything already audited.
3. The Extractor writes the full raw text to PostgreSQL (OCR is never repeated).
4. Translation and parsing go through LiteLLM; repeated prompts are served from Redis.
5. Validation compares invoice lines with PO lines from mock-erp and writes discrepancies.
6. Reporting decides by rules, gets the summary from the ADK agent over A2A, writes the outcome and the files.
7. Indexing chunks the stored text, embeds it and writes vectors to Qdrant.

## 4. A2A: LangGraph to Google ADK

```mermaid
sequenceDiagram
    participant R as LangGraph Reporting agent
    participant C as A2A client (a2a-sdk)
    participant A as ADK Insight Reporter (A2A server :8002)
    participant M as MCP server (:8003)
    participant B as Bedrock (Nova Lite)
    R->>R: decision by rules (Insight Reporter Tool)
    R->>C: request_summary(audit facts)
    C->>A: GET /.well-known/agent-card.json
    C->>A: message/send {facts as JSON}
    A->>M: tools/list (vendor_history, invoice_report, erp_lookup)
    A->>B: prompt + tools
    B-->>A: call vendor_history(VEND-004)
    A->>M: tools/call vendor_history
    M-->>A: outcomes, frequent discrepancies
    A->>B: tool result
    B-->>A: summary text
    A-->>C: artifact (summary), task completed
    C-->>R: summary
    R->>R: guardrail: summary states the rule decision? else Nova Lite, else template
```

If the ADK agent is down or slow, the A2A call returns nothing within `A2A_TIMEOUT_SECONDS` and the Reporting agent writes the summary itself. A2A can never block an audit.

### 4.1 A2A: the agent API to the ADK Invoice Assistant

```mermaid
sequenceDiagram
    participant U as Invoice page (streamlit-ui)
    participant API as Agent API POST /invoices/{id}/assistant
    participant C as A2A client (a2a-sdk)
    participant A as ADK Invoice Assistant (A2A server :8004)
    participant M as MCP server (:8003)
    participant B as Bedrock (Nova Lite)
    U->>API: question
    API->>API: question guardrail (blocked questions stop here)
    API->>C: ask_assistant(invoice id, number, vendor, PO, question)
    C->>A: GET /.well-known/agent-card.json
    C->>A: message/send {request as JSON}
    A->>M: tools/list (invoice_report, erp_lookup, vendor_history, semantic_retriever)
    loop the model decides which tools it needs
        A->>B: prompt + tools (+ earlier results)
        B-->>A: call invoice_report / erp_lookup / ...
        A->>M: tools/call (before_tool: allow-list, search kept to this invoice)
        M-->>A: result (after_tool: hidden instructions neutralised)
    end
    B-->>A: answer text
    A-->>C: working updates (each tool call), artifact (answer), completed
    C-->>API: answer + names of the tools used
    API->>API: answer guardrail (masking; no different outcome than the rules)
    API-->>U: answer, MCP tools used, seconds
```

The assistant is read-only: it cannot change a decision, a field or a correction. If it is down, the endpoint answers 503 and the rest of the system is unaffected.

## 5. MCP: tool discovery and invocation for every agent

The spec asks the solution to *"utilize the Model Context Protocol to dynamically discover, access, and invoke the appropriate tools required for task execution"*. Here every tool call of every agent goes through MCP.

- **One server, all tools.** `agent/tools/registry.py` declares each tool once (name, spec title, description, agent, read-only, uses a model). `agent/tools/mcp_server.py` publishes **all 14** on a streamable-HTTP MCP server (`:8003/mcp`, stateless, JSON responses): the 11 spec tools plus ERP Lookup, Vendor History and Invoice Report.
- **Two kinds of client, one protocol.**
  - The LangGraph agents use `services/mcp_client.py`: `initialize` and `tools/list` once, then `tools/call` for every call.
  - The two Google ADK agents use ADK's `McpToolset`, each limited to its allow-list (Insight Reporter 3 tools, Invoice Assistant 4).
- **No change in the agents' code.** The `@agent_tool` decorator makes each tool function a proxy: `data_harvester(path, "pdf")` becomes `tools/call {"name": "data_harvester", "arguments": {...}}`. The result comes back as the same Python value.
- **Errors keep their type.** The server reports a failure as `isError` with `[ErrorType] message`, and the proxy raises the same exception again. The agents' handling is unchanged: `ToolGuardrailError` → recorded failure, `LLMError` → reflection retry, `ErpUnavailable` → "ERP unavailable" warning.
- **One trace.** The proxy opens `mcp: tools/call <tool>` and sends the W3C `traceparent` header. The server continues that trace, so `tool: <tool>` and its model calls appear nested under the calling agent in Langfuse.
- **Least privilege.**
  - The server listens on `MCP_HOST=127.0.0.1`, so only clients inside the agent container can reach it.
  - Annotations mark the Vector-Indexer as the only tool that writes, and it accepts only an invoice id.
  - File tools read only inside `incoming/`.
- **Degrade, never break.** If the server is unreachable, the tool runs in-process (`MCP_LOCAL_FALLBACK=true`). This is logged as a warning and counted in `GET /integrations`, the self-check and the System page.

```mermaid
sequenceDiagram
    participant N as LangGraph agent (e.g. Extractor)
    participant P as tool proxy (tools/registry.py)
    participant S as MCP server :8003 (tools/mcp_server.py)
    participant T as Data Harvester Tool
    N->>P: data_harvester(path, "pdf")
    P->>S: initialize + tools/list (first call only)
    P->>S: tools/call data_harvester {file_path, file_type} + traceparent
    S->>T: run with guardrails (incoming/ only)
    T-->>S: {text, method}
    S-->>P: structuredContent
    P-->>N: {text, method}
```

| Tool | Agent | Client | Writes |
|---|---|---|---|
| Invoice-Watcher | Invoice-Monitor | LangGraph | no |
| Data Harvester | Extractor | LangGraph | no |
| Lang-Bridge | Translation | LangGraph | no |
| Data Validation | Invoice Data Validation | LangGraph | no |
| ERP Lookup | ERP fetch (Business Validation), Insight Reporter, Invoice Assistant | LangGraph, ADK | no |
| Business Validation | Business Validation | LangGraph | no |
| Insight Reporter | Reporting | LangGraph | no |
| Vendor History, Invoice Report | Insight Reporter, Invoice Assistant | ADK | no |
| Vector-Indexer | Indexing | LangGraph | yes |
| Semantic-Retriever | Retrieval, Invoice Assistant (limited to the invoice asked about) | LangGraph, ADK | no |
| Chunk-Ranker, Response-Synthesizer, RAG-Evaluator | Augmentation, Generation, Reflection | LangGraph | no |

## 6. Responsible AI

| Risk | Control | Code |
|---|---|---|
| Prompt injection in a question | question blocked before any model call | `services/guardrails.check_question`, `rag/graph.py` |
| Prompt injection inside an invoice | phrase removed before the model reads it; `suspicious_content` discrepancy → review | `scan_document`, `neutralize`, `nodes/parse_fields.py`, `nodes/data_validation.py` |
| A model overriding the decision | decision by rules only; the summary must state that decision; an assistant answer that states another outcome is not shown | `services/decision.py`, `check_summary`, `check_assistant_answer`, `nodes/report.py`, `app.py` |
| Instructions hidden in tool results | text returned by a tool to an ADK agent is scanned and neutralised before the model reads it | `adk_agents/common.after_tool` |
| Hallucinated answers | RAG triad judge with retries; uncited answers flagged; low-confidence warning | `rag/nodes/reflect.py`, `check_answer` |
| Leaking secrets or payment data | masking of keys, card numbers (Luhn-checked), bank accounts; plus e-mails and phones in traces | `mask_sensitive`, `services/observability._mask` |
| Requests for credentials or harmful content | blocked | `check_question` |
| Tool misuse | path confinement, id validation, size limits, MCP server only inside the agent container, an allow-list per ADK agent, the assistant's semantic search fixed to the invoice asked about | `tools/registry.py`, `tools/invoice_tools.py`, `adk_agents/common.tool_guard`, `adk_agents/assistant.py` |
| Untraceable decisions | every guardrail action stored | `audit.guardrail_events` |

The guardrails are deterministic code on purpose: a guardrail that is itself a model can be talked out of its job.

## 7. Observability (Langfuse)

| Trace | Contents |
|---|---|
| `invoice.process` / `invoice.revalidate` | one span per LangGraph agent; per tool call an `mcp: tools/call <tool>` span with the tool's own `tool: <tool>` span inside (run by the MCP server, same trace); one generation per model call (model, prompt, output, token usage), the A2A call to the ADK agent, guardrail decisions |
| `rag.ask` | router, retrieval, augmentation, generation and reflection spans; the RAG triad as scores |
| `adk: insight_reporter`, `adk: invoice_assistant` | each ADK agent's model output |
| `a2a: invoice_assistant` | an assistant question: the request, the answer and the MCP tools used |

Inputs are truncated and masked before export. With no keys, every tracing helper is a no-op.

## 8. Data architecture

| Store | Holds | Survives `docker compose down` | Survives `down -v` |
|---|---|---|---|
| Filesystem (`data/`) | original invoice files, report files | yes (bind mount) | yes |
| PostgreSQL (volume `pgdata`) | ERP master data, audit trail, guardrail events, LangGraph checkpoints | yes | no |
| Qdrant (volume `qdrant_data`) | vectors + payload (invoice_id, chunk_text, source_type, vendor, language) | yes | no, rebuilt from PostgreSQL |
| Redis (no volume) | model and embedding caches | no, by design | no |

## 9. Model selection

| Task | Setting | Model | Fallback |
|---|---|---|---|
| Reasoning, field parsing, summaries, RAG judge | `REASONING_MODEL` | Amazon Nova Lite | — |
| RAG generation | `RAG_MODEL` | Cohere Command R+ | Nova Lite |
| Translation | `TRANSLATION_MODEL` | Cohere Command R+ | Nova Lite |
| Unreadable scans | `VISION_MODEL` | Nova Lite (multi-modal) | OCR text |
| Embeddings | `EMBEDDING_MODEL` | Titan Text Embeddings V2 (1024) | — |
| Insight Reporter (ADK) | `REASONING_MODEL` via ADK `LiteLlm` | Nova Lite | Reporting agent writes the summary |
| Invoice Assistant (ADK) | `REASONING_MODEL` via ADK `LiteLlm` | Nova Lite | the invoice page says the assistant did not answer |

A model the account cannot use is remembered and skipped until the agent restarts (`services/llm.py`).

## 10. Spec requirements and where they are met

| # | Requirement | Where |
|---|---|---|
| 1 | Monitor an email inbox (design) | `docs/EMAIL_INTAKE_DESIGN.md`, `services/mail_watcher.py` (off by default); folder watcher runs |
| 2 | Extract from any format and language | Data Harvester: pdfplumber, python-docx, Tesseract (eng/spa/deu), vision fallback |
| 3 | Translate to English | Lang-Bridge, confidence score, Redis cache |
| 4 | Validate against the ERP at line level | mock-erp over HTTP, Business Validation Tool |
| 5 | Detailed report (discrepancies, missing fields, confidence) | Insight Reporter Tool, JSON + HTML + CSV, `validation_runs` |
| 6 | Question answering with vector RAG | RAG graph over Qdrant |
| 7 | RAG agent roles | indexing, retrieval, augmentation, generation, reflection agents |
| 8 | RAG tools | Vector-Indexer, Semantic-Retriever, Chunk-Ranker, Response-Synthesizer, RAG-Evaluator |
| 9 | LangGraph with RAG, prompt engineering, HITL | both graphs; `prompts.yaml`; corrections + re-validation |
| 10 | Pipeline agent roles | monitor, extractor, translation, data validation, business validation, reporting |
| 11 | Pipeline tools | Invoice-Watcher, Data Harvester, Lang-Bridge, Data Validation, Business Validation, Insight Reporter |
| 12 | Agents in two frameworks, LangGraph and Google ADK | Insight Reporter and Invoice Assistant in ADK, the rest in LangGraph |
| 13 | A2A for agent discovery, invocation and communication | agent cards + message/send: LangGraph Reporting agent → ADK Insight Reporter; agent API → ADK Invoice Assistant |
| 14 | RAI guardrails | section 6 |
| 15 | Observability with Langfuse | section 7 |
| — | Prompt templates and personas | `agent/config/prompts.yaml` |
| — | MCP to discover, access and invoke the tools (all agents, all tools) | section 5 |
| — | Containerised, persistent, secret-safe stack | `compose.yaml`, three Dockerfiles and `.dockerignore`s, README sections 9 and 18 |

**Checking it on a running stack:** `docker compose exec agent python selfcheck.py` prints one line per part (stack, models, MCP, A2A and both ADK agents, guardrails, Langfuse, audit trail, reports) with PASS, WARN, FAIL or SKIP.
