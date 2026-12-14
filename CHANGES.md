# Changes in version 1.1 (enhanced specification)

Adds what the enhanced specification asks for on top of the working stack: Google ADK, A2A, MCP, named agent tools, Responsible AI guardrails, Langfuse observability, the email intake design, the spec's model selection, CSV reports and a multi-modal fallback for scans. The six containers, ports, schemas and volumes are unchanged.

**After pulling:** `docker compose up -d --build agent streamlit-ui`. No `down -v` is needed: the agent adds the new `audit.guardrail_events` table to an existing database at startup. Copy the new settings from `.env.example` into your `.env` (all optional).

## Fix: Nova tool calls in the ADK agents, upload errors

On Bedrock, a question to the Invoice Assistant could fail with *"Model produced invalid sequence as part of ToolUse"*, and the invoice page then said the assistant did not answer (503). Nova writes its reasoning in `<thinking>` before each tool call, and that reasoning counts as output. The ADK agents allowed only 500 to 600 output tokens, so the tool call could be cut off.

The fix follows AWS's Nova tool-use troubleshooting guide:
- Both ADK agents now allow 3000 output tokens and use greedy decoding (temperature 0, plus `topK` 1, which LiteLLM sends as `additionalModelRequestFields.inferenceConfig.topK`).
- A2A tasks that still fail are sent once more.
- `<thinking>` text is removed from answers and summaries.

In the same update:
- An upload that cannot be saved now says why, for example *"cannot save the file in the incoming folder (Permission denied) … sudo chmod -R a+rwX data/incoming data/reports"*, instead of "Internal Server Error".
- The README's log filters are case-insensitive (`grep -iE "a2a|adk|summary"`), so they also show warnings such as `adk-a2a summary rejected by guardrail`.

Files: `agent/adk_agents/common.py`, `agent/adk_agents/assistant.py`, `agent/services/a2a_client.py`, `agent/app.py`, `agent/tests/test_adk_assistant.py`, `agent/tests/test_wire_protocols.py`, `agent/tests/test_additions.py`, `README.md`, `agent/LLD.md`, `CHANGES.md`. **After pulling:** `docker compose up -d --build agent`.

## Latest update: a second Google ADK agent, the Invoice Assistant

The spec asks for *"agents using two distinct agentic frameworks LangGraph and Google ADK while ensuring agent discovery, invocation, and communication are aligned with the guidelines to the Agent-to-Agent Protocol"*, with tools found and called over MCP.

**Before this update:** one ADK agent, the Insight Reporter, which writes the summary inside the pipeline.

**Now there are two ADK agents.** The new **Invoice Assistant** (`agent/adk_agents/assistant.py`) answers an auditor's questions about one invoice:
- **Where to use it:** on the invoice page, open **Ask the ADK agent**. Examples: *"Why does this invoice need review?"*, *"What does the purchase order say for line 1?"*, *"Has this vendor had the same problem before?"*, *"What are the payment terms?"*.
- **A2A:** its own A2A server on `agent:8004` with an agent card. The agent API (`POST /invoices/{id}/assistant`) discovers it through the card and calls it with `message/send`.
- **MCP:** the agent discovers four tools on the MCP server and picks the ones each question needs: `invoice_report`, `erp_lookup`, `vendor_history`, `semantic_retriever`. The answer comes back with the names of the tools it used, and the page shows them.
- **RAI:**
  - The question is checked before any agent runs.
  - Each ADK agent may call only its allow-listed, read-only tools.
  - The assistant's semantic search is fixed to the invoice being asked about.
  - Instructions hidden in tool results (invoice text) are neutralised before the model reads them. This also applies to the Insight Reporter.
  - The answer is masked, and it is withheld if it states a different outcome than the audit rules.
- **Shared code:** both ADK agents share their model, MCP toolset and callbacks (`agent/adk_agents/common.py`).
- **Visible in the System page and the self-check:**
  - The System page shows *A2A assistant* and both agent cards.
  - The self-check adds *Assistant card* and *ADK assistant* (one question about the latest invoice, with the MCP tools used).
  - The agent log shows `A2A message/send -> invoice_assistant (...) ok in N s, MCP tools used: ...` and `ADK invoice_assistant -> MCP tools/call ...`.
- **The Insight Reporter summary** is in the same place as before: the blue box on the invoice page. When it says *"Summary written by the reporting model"*, the caption now explains that the ADK summary was unavailable or failed the guardrail check.

New files: `agent/adk_agents/assistant.py`, `agent/adk_agents/common.py`, `agent/tests/test_adk_assistant.py`. Changed:
- agent: `agent/adk_agents/reporter.py`, `agent/adk_agents/__init__.py`, `agent/app.py`, `agent/schemas/api.py`, `agent/services/a2a_client.py`, `agent/services/guardrails.py`, `agent/services/sidecars.py`, `agent/config/settings.py`, `agent/config/prompts.yaml`, `agent/database/audit_repo.py`, `agent/tools/invoice_tools.py`, `agent/tools/rag_tools.py`, `agent/tools/mcp_server.py`, `agent/selfcheck.py`
- UI: `streamlit_ui/views/invoices.py`, `streamlit_ui/views/system.py`, `streamlit_ui/ui/agent_client.py`, `streamlit_ui/tests/test_app.py`
- config and docs: `.env.example`, `.env.mac.example`, `README.md`, `docs/DESIGN.md`, `agent/LLD.md`, `CHANGES.md`

**After pulling:** `docker compose up -d --build agent streamlit-ui`. Nothing else is needed: the new settings have defaults (`A2A_ASSISTANT_ENABLED=true`, `A2A_ASSISTANT_TIMEOUT_SECONDS=180`), and port 8004 is internal to the agent container.

## Earlier update: every tool call goes through MCP

The spec asks the solution to *"utilize the Model Context Protocol to dynamically discover, access, and invoke the appropriate tools required for task execution"*.

**Before this update:** only the Google ADK agent called tools over MCP, and only three extra tools.

**Now:**
- **All 14 tools are on the MCP server:** the 11 named in the spec, plus ERP Lookup, Vendor History and Invoice Report.
- **Every agent calls its tools over MCP:**
  - LangGraph pipeline agents: monitor, extractor, translation, validation, reporting, indexing
  - LangGraph RAG agents: retrieval, augmentation, generation, reflection
  - the Google ADK agent
- **How a call works:** each agent discovers the tools (`initialize`, `tools/list`), then calls them with `tools/call`. Results are identical to an in-process run, and errors keep their Python type.
- **Tracing:** in Langfuse, each call appears as `mcp: tools/call <tool>` under its agent, with the tool's own span inside, in the same trace.

Files touched in this update: `agent/services/mcp_client.py` (new), `agent/tests/test_mcp_routing.py` (new), `agent/tools/registry.py`, `agent/tools/mcp_server.py`, `agent/tools/invoice_tools.py`, `agent/tools/rag_tools.py`, `agent/nodes/fetch_erp.py`, `agent/services/erp_fetcher.py`, `agent/services/observability.py`, `agent/services/sidecars.py`, `agent/services/guardrails.py`, `agent/adk_agents/reporter.py`, `agent/app.py`, `agent/config/settings.py`, `agent/selfcheck.py`, `agent/tests/conftest.py`, `agent/tests/test_agents_protocols.py`, `agent/tests/test_wire_protocols.py`, `streamlit_ui/views/system.py`, `streamlit_ui/tests/test_app.py`, `.env.example`, `.env.mac.example`, `README.md`, `agent/LLD.md`, `docs/DESIGN.md`, `CHANGES.md`.

**After pulling:** `docker compose up -d --build agent streamlit-ui`, then `docker compose exec agent python selfcheck.py`. After one invoice, the line **Tools over MCP** shows the calls per tool. New settings, all optional: `TOOLS_VIA_MCP=true`, `MCP_LOCAL_FALLBACK=true`, `MCP_LOG_CALLS=true` (one log line per tool call; A2A calls and the summary writer are logged too), `MCP_HOST=127.0.0.1`, `MCP_TOOL_TIMEOUT_SECONDS=600`.

The rest of this file lists every file that is new or changed compared with version 1.0.

## Fix: GST rate in the discrepancy message

The GST mismatch message printed a 10% rate as `1E+1%` ("…expected from ERP GST rate 1E+1%…"), and the summary models copied it. It now prints `10%`. Files: `agent/services/business_checks.py`, `agent/tests/test_business_checks.py`. The message is stored when an invoice is validated, so re-validate an invoice (or process it again) to see the corrected text.

## New files (29)

| File | Purpose |
|---|---|
| `agent/tools/__init__.py` | package marker |
| `agent/tools/registry.py` | `@agent_tool` registry: tool name, spec title, agent; every call routed over MCP (proxy); tracing; tool guardrails |
| `agent/tools/invoice_tools.py` | Invoice-Watcher, Data Harvester, Lang-Bridge, Data Validation, ERP Lookup, Business Validation, Insight Reporter, Vendor History, Invoice Report |
| `agent/tools/rag_tools.py` | Vector-Indexer, Semantic-Retriever, Chunk-Ranker, Response-Synthesizer, RAG-Evaluator |
| `agent/tools/mcp_server.py` | MCP server serving all 14 tools (127.0.0.1:8003/mcp), typed errors, trace continuation |
| `agent/adk_agents/__init__.py` | package marker |
| `agent/adk_agents/reporter.py` | Google ADK Insight Reporter agent, served over A2A (agent:8002), tools via MCP, RAI callbacks |
| `agent/adk_agents/assistant.py` | Google ADK Invoice Assistant agent, served over A2A (agent:8004): answers questions about one invoice with 4 MCP tools |
| `agent/adk_agents/common.py` | shared model, MCP toolset, RAI callbacks (before/after model, before/after tool) and A2A app of the two ADK agents |
| `agent/services/mcp_client.py` | MCP client of the LangGraph agents: initialize, tools/list, tools/call; call counts |
| `agent/services/a2a_client.py` | A2A client: the LangGraph Reporting agent → Insight Reporter, the agent API → Invoice Assistant (with the tools it used); agent card discovery |
| `agent/services/sidecars.py` | starts the MCP server and the two A2A servers inside the agent container |
| `agent/services/guardrails.py` | Responsible AI guardrails (questions, invoice text, answers, summaries, masking) |
| `agent/services/observability.py` | Langfuse tracing (no-op without keys) |
| `agent/services/translation.py` | translation logic moved out of the node, with per-model retry |
| `agent/services/ranking.py` | re-ranking logic moved out of the augment node |
| `agent/services/vision.py` | multi-modal fallback: a vision model reads scans OCR cannot |
| `agent/services/mail_watcher.py` | optional IMAP mailbox intake (off by default) |
| `agent/database/migrations.py` | creates new tables on an existing database at startup |
| `agent/selfcheck.py` | `docker compose exec agent python selfcheck.py`: PASS / WARN / FAIL / SKIP for every part (models, MCP, A2A + both ADK agents, guardrails, Langfuse, audit trail, reports) |
| `agent/tests/test_guardrails.py` | guardrail tests |
| `agent/tests/test_agents_protocols.py` | tools, MCP server, the LangGraph → A2A → ADK → MCP chain, and the self-check |
| `agent/tests/test_adk_assistant.py` | the Invoice Assistant over A2A with MCP tools, its guardrails, the endpoint and the self-check lines |
| `agent/tests/test_additions.py` | model fallback, CSV report, email intake, vision fallback, Langfuse |
| `agent/tests/test_mcp_routing.py` | every tool call over a real MCP server: discovery, same results, error types, fallback |
| `agent/tests/test_wire_protocols.py` | the real ADK agent, LiteLLM and Langfuse SDK against Bedrock and Langfuse stand-ins over HTTP |
| `docs/DESIGN.md` | solution design (architecture, agents, A2A, MCP, RAI, observability, traceability) |
| `docs/EMAIL_INTAKE_DESIGN.md` | email intake design |
| `CHANGES.md` | this file |

## Changed files (50)

| File | Change |
|---|---|
| `.env.mac.example` | the same A2A, MCP, guardrail, Langfuse and mail settings as `.env.example`, for a local Ollama model |
| `.env.example` | Cohere Command R+ for translation and RAG (with fallback); A2A, MCP, guardrails, Langfuse and mail settings |
| `README.md` | new sections 5 (agents, tools, ADK, A2A, MCP) and 6 (Responsible AI, observability); setup step 7 (self-check); updated tables; RAGAS section removed |
| `agent/Dockerfile` | documents the internal ports 8002 and 8003 |
| `agent/requirements.txt` | google-adk 2.13.0, a2a-sdk 1.3.0, mcp 2.3.0, langfuse 4.15.6 |
| `agent/LLD.md` | section 14 (enhancements), API and tests updated |
| `agent/app.py` | schema upgrades, starts MCP + A2A servers and the optional mail watcher; `GET /integrations` (with MCP call counts and both agent cards), `GET /tools`, `POST /upload`, `POST /invoices/{id}/assistant` |
| `agent/workflow.py` | one Langfuse trace per invoice run and re-validation |
| `agent/config/settings.py` | new settings (vision, A2A for both ADK agents, MCP and tool routing, guardrails, Langfuse, mail) |
| `agent/schemas/api.py` | `AssistantRequest` for `POST /invoices/{id}/assistant` |
| `agent/config/prompts.yaml` | reporter and assistant personas, both ADK instructions, vision prompt; invoice text marked as data |
| `agent/config/rules.yaml` | `suspicious_content_action: manual_review`; CSV report format |
| `agent/config/logging_setup.py` | quieter MCP / A2A / ADK / Langfuse logs; ADK's "experimental" warnings hidden |
| `agent/database/audit_repo.py` | guardrail events, vendor history, latest report by invoice number (with header and line items) |
| `agent/nodes/common.py` | each agent step traced in Langfuse |
| `agent/nodes/monitor.py` | uses the Invoice-Watcher Tool |
| `agent/nodes/extract_pdf.py`, `extract_docx.py`, `extract_image.py` | use the Data Harvester Tool (vision fallback for images) |
| `agent/nodes/translate.py` | uses the Lang-Bridge Tool |
| `agent/nodes/parse_fields.py` | RAI scan of the invoice text; hidden instructions neutralised |
| `agent/nodes/data_validation.py` | Data Validation Tool; `suspicious_content` discrepancies |
| `agent/nodes/business_validation.py` | Business Validation Tool |
| `agent/nodes/report.py` | Insight Reporter Tool; summary from the ADK agent over A2A, checked by a guardrail, with fallbacks; CSV |
| `agent/nodes/fetch_erp.py` | ERP records read through the ERP Lookup Tool (over MCP) |
| `agent/nodes/index.py` | Vector-Indexer Tool |
| `agent/rag/graph.py` | question and answer guardrails; Langfuse trace with RAG triad scores |
| `agent/rag/nodes/retrieve.py`, `augment.py`, `generate.py`, `reflect.py` | Semantic-Retriever, Chunk-Ranker, Response-Synthesizer, RAG-Evaluator tools; tracing |
| `agent/rag/nodes/router.py`, `rewrite.py` | tracing |
| `agent/services/llm.py` | per-task model fallback to `LLM_MODEL`; Langfuse generation per call |
| `agent/services/decision.py` | policy for `suspicious_content` |
| `agent/services/erp_fetcher.py` | takes the lookup function (the ERP Lookup Tool in the pipeline) |
| `agent/services/report_writer.py` | CSV report of discrepancies |
| `agent/services/business_checks.py` | GST message prints the ERP rate as `10%` (it printed `1E+1%`) |
| `agent/tests/conftest.py` | unit tests call tools in-process (`TOOLS_VIA_MCP=false`); the routing tests turn MCP on |
| `agent/tests/check_extract_image.py` | works with the incoming-folder guardrail |
| `agent/tests/test_business_checks.py` | checks the GST message text |
| `db/init/01_erp_schema.sql` | accepts nested PO records (`line_items` inside each PO); a PO without a currency uses its vendor's; safe to run again on a loaded database |
| `db/init/02_audit_schema.sql` | `audit.guardrail_events` table |
| `streamlit_ui/views/system.py` | Agents and protocols (both ADK agents), tool calls over MCP per tool; Responsible AI events |
| `streamlit_ui/views/overview.py` | Upload invoices box (files go to the incoming folder through the agent's `POST /upload`) |
| `streamlit_ui/views/ask.py` | blocked questions, guardrail notes, source text |
| `streamlit_ui/views/invoices.py` | who wrote the summary; CSV download; **Ask the ADK agent** view |
| `streamlit_ui/ui/agent_client.py` | `integrations()`, `tools()`, `upload()`, `ask_assistant()` |
| `streamlit_ui/ui/db.py` | `guardrail_events()` |
| `streamlit_ui/tests/test_app.py` | tests for the new UI parts |

Unchanged: `compose.yaml`, `mock_erp/`, `streamlit_ui/Dockerfile`, `.gitignore`, every `.dockerignore`, `data/`.

## Tests

Agent: 168 passed (93 before). UI: 10 passed (6 before). An end-to-end run against a real PostgreSQL and the real mock-erp, with only the models faked, processed the sample invoices (review, approve, a duplicate), sent an invoice with hidden instructions to review, produced the summary through LangGraph → A2A → Google ADK → MCP, re-validated a correction, and answered and blocked questions. A second end-to-end run sent every model call over HTTP to a stand-in that speaks the Bedrock Converse API (SigV4-signed requests, the ADK agent's tool call, the Cohere 403 fallback) and exported 116 spans to a stand-in for Langfuse, with no card number or key in them. A third run started the agent app itself (uvicorn, MCP and A2A servers, folder watcher) and ran `python selfcheck.py` as a separate process: 14 PASS, 1 WARN (Cohere refused, fallback in use), mail intake SKIP; with a wrong Langfuse key and a missing MCP server it reported both as FAIL and exited with code 1. A fourth run, after this update, used the production defaults: the agents discovered all 14 tools over MCP, the 3 sample invoices gave the same outcomes as before, a question was answered and an injection was blocked, and all 37 tool calls went over MCP (12 different tools, 0 in-process); the self-check showed 15 PASS. A fifth run, after the Invoice Assistant was added, started the app the same way: the Bedrock stand-in behaved like Nova Lite with tools, and three questions through `POST /invoices/{id}/assistant` were answered over A2A by the ADK agent with the MCP tools each needed (`invoice_report`; `invoice_report` + `erp_lookup`; `invoice_report` + `vendor_history`). A question about the invoice with hidden instructions used `semantic_retriever`, which was limited to that invoice and 6 chunks, and the instructions in the tool results were neutralised before the model saw them. An injection question was blocked before any agent ran. The self-check showed 17 PASS (including *Assistant card* and *ADK assistant*), 1 WARN (Cohere refused, fallback in use) and mail intake SKIP.
