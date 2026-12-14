"""Runtime settings, read from environment variables only.

Secrets (database password, AWS keys) arrive through docker compose `env_file`
at run time. Nothing here has a secret default, so a missing secret fails at
startup instead of silently connecting with a baked-in value.

Two model providers, picked with LLM_PROVIDER:
  bedrock (default)  Amazon Nova Lite + Titan embeddings on AWS Bedrock (needs AWS keys)
  ollama             a local model served by Ollama, e.g. on your Mac (no AWS account needed)
"""
import re
from functools import lru_cache
from typing import Literal

from psycopg.conninfo import make_conninfo
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", case_sensitive=False)

    # PostgreSQL (service name, container port)
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "invoice_auditor"
    postgres_user: str
    postgres_password: str

    # Other services, addressed by compose service name
    redis_url: str = "redis://redis:6379/0"
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "invoice_chunks"
    erp_base_url: str = "http://mock-erp:8000"  # container port, NOT host port 8001
    erp_timeout_seconds: float = 10.0

    # Files
    incoming_dir: str = "/app/data/incoming"
    reports_dir: str = "/app/data/reports"
    rules_path: str = "/app/config/rules.yaml"
    prompts_path: str = "/app/config/prompts.yaml"

    # Watcher
    enable_watcher: bool = True
    poll_interval_seconds: float = 5.0
    file_settle_seconds: float = 2.0  # ignore files still being copied

    # Models, called through LiteLLM. LLM_MODEL is the one LLM used for everything (translation, field
    # parsing, report summaries, RAG); the three overrides below default to it.
    llm_provider: Literal["bedrock", "ollama"] = "bedrock"
    llm_model: str | None = None          # bedrock: amazon.nova-lite-v1:0   ollama: qwen2.5:7b
    reasoning_model: str | None = None    # optional override for parsing + summaries
    translation_model: str | None = None  # optional override for translation
    rag_model: str | None = None          # optional override for RAG answers
    embedding_model: str | None = None    # bedrock: amazon.titan-embed-text-v2:0   ollama: bge-m3
    embedding_dim: int | None = None      # 1024 for both defaults; must match the embedding model
    llm_timeout_seconds: float | None = None  # bedrock 90 s; ollama 300 s (a laptop is slower, first call loads the model)
    llm_cache_ttl_seconds: int = 7 * 24 * 3600

    # Ollama only. From a container, the Mac itself is host.docker.internal (Docker Desktop).
    ollama_base_url: str = "http://host.docker.internal:11434"
    ollama_num_ctx: int = 8192            # Ollama's default window is small and silently cuts long invoices
    ollama_keep_alive: str = "30m"        # keep the model in memory between invoices

    # OCR
    ocr_languages: str = "eng+spa+deu"
    ocr_dpi: int = 300
    pdf_min_text_chars: int = 30  # below this a PDF is treated as scanned

    # Translation / chunking for the index node
    translation_chunk_chars: int = 2500
    rag_chunk_chars: int = 800
    rag_chunk_overlap: int = 100

    # RAG question answering
    rag_top_k: int = 6
    rag_score_threshold: float = 0.7   # show the answer only if the RAG triad average is above this
    rag_max_retries: int = 3           # extra retrieve/generate rounds after the first
    embedding_cache_ttl_seconds: int = 30 * 24 * 3600

    # Multi-modal fallback: a scan that Tesseract cannot read (too little text) is transcribed by a
    # vision-capable model (Nova Lite reads images). VISION_MODEL defaults to LLM_MODEL.
    vision_fallback_enabled: bool = True
    vision_model: str | None = None
    vision_min_ocr_chars: int = 40

    # Agent-to-Agent (A2A): the Google ADK "Insight Reporter" agent runs as its own A2A server inside the
    # agent container. The LangGraph Reporting agent calls it over A2A for the auditor summary.
    a2a_enabled: bool = True
    a2a_port: int = 8002
    a2a_public_host: str = "agent"               # host advertised in the agent card (compose service name)
    a2a_reporter_url: str = "http://localhost:8002"
    a2a_timeout_seconds: float = 60.0
    # The second ADK agent, the "Invoice Assistant", answers questions about one invoice (invoice page in
    # the UI) using MCP tools. Its own A2A server, in the same container, not published on the host.
    a2a_assistant_enabled: bool = True
    a2a_assistant_port: int = 8004
    a2a_assistant_url: str = "http://localhost:8004"
    a2a_assistant_timeout_seconds: float = 180.0  # several tool calls + model turns (slower on a laptop model)

    # Model Context Protocol (MCP): every agent tool is published on an MCP server, and every agent
    # discovers and calls its tools there (LangGraph agents via services/mcp_client.py, the two ADK agents
    # via McpToolset).
    mcp_enabled: bool = True
    mcp_port: int = 8003
    mcp_host: str = "127.0.0.1"                  # only clients inside the agent container; 0.0.0.0 opens it
    mcp_url: str = "http://127.0.0.1:8003/mcp"
    tools_via_mcp: bool = True                   # LangGraph agents call their tools over MCP (tools/call)
    mcp_tool_timeout_seconds: float = 600.0      # translation and OCR of a long scan can take minutes
    mcp_local_fallback: bool = True              # MCP server down: run the tool in-process, log a warning
    mcp_log_calls: bool = True                   # one log line per tools/call (docker compose logs agent)

    # Responsible AI guardrails (services/guardrails.py)
    guardrails_enabled: bool = True
    max_question_chars: int = 1000

    # Observability with Langfuse: tracing is on only when both keys are set.
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    langfuse_environment: str = "development"

    # Email intake (design + optional implementation, services/mail_watcher.py). Off by default:
    # the spec only asks for the design; the folder watcher is the intake that runs.
    mail_enabled: bool = False
    mail_imap_host: str | None = None
    mail_imap_port: int = 993
    mail_username: str | None = None
    mail_password: str | None = None
    mail_folder: str = "INBOX"
    mail_poll_seconds: float = 60.0
    mail_max_attachment_mb: float = 15.0

    startup_dependency_timeout: int = 60
    log_level: str = "INFO"

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _provider_lowercase(cls, value: str) -> str:
        return value.strip().lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _resolve_models(self) -> "Settings":
        """Fill provider defaults and make sure LiteLLM routes every model to the chosen provider."""
        defaults = PROVIDER_DEFAULTS[self.llm_provider]
        chat = CHAT_PREFIX[self.llm_provider]

        self.llm_model = with_prefix(self.llm_model or defaults["llm_model"], chat)
        self.reasoning_model = with_prefix(self.reasoning_model or self.llm_model, chat)
        self.translation_model = with_prefix(self.translation_model or self.llm_model, chat)
        self.rag_model = with_prefix(self.rag_model or self.llm_model, chat)
        self.vision_model = with_prefix(self.vision_model or self.llm_model, chat)
        self.embedding_model = with_prefix(self.embedding_model or defaults["embedding_model"],
                                           EMBEDDING_PREFIX[self.llm_provider])
        self.embedding_dim = self.embedding_dim or defaults["embedding_dim"]
        self.llm_timeout_seconds = self.llm_timeout_seconds or defaults["llm_timeout_seconds"]
        self.ollama_base_url = self.ollama_base_url.rstrip("/")
        return self

    @property
    def collection_name(self) -> str:
        """Qdrant collection for the current embedding model, e.g. invoice_chunks__bge-m3.

        Vectors from different embedding models cannot be compared, so switching models (Bedrock <-> Ollama)
        switches to that model's own collection instead of mixing vectors in one.
        """
        model = self.embedding_model.split("/", 1)[-1].removesuffix(":latest")
        return f"{self.qdrant_collection}__{re.sub(r'[^A-Za-z0-9.-]+', '-', model).strip('-')}"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)

    @property
    def postgres_conninfo(self) -> str:
        return make_conninfo(
            host=self.postgres_host,
            port=self.postgres_port,
            dbname=self.postgres_db,
            user=self.postgres_user,
            password=self.postgres_password,
        )


PROVIDER_DEFAULTS = {
    "bedrock": {"llm_model": "amazon.nova-lite-v1:0", "embedding_model": "amazon.titan-embed-text-v2:0",
                "embedding_dim": 1024, "llm_timeout_seconds": 90.0},
    "ollama": {"llm_model": "qwen2.5:7b", "embedding_model": "bge-m3",
               "embedding_dim": 1024, "llm_timeout_seconds": 300.0},
}
# LiteLLM routes on the prefix: bedrock/... -> AWS Bedrock, ollama_chat/... -> Ollama /api/chat,
# ollama/... -> Ollama /api/embed for embeddings.
CHAT_PREFIX = {"bedrock": "bedrock/", "ollama": "ollama_chat/"}
EMBEDDING_PREFIX = {"bedrock": "bedrock/", "ollama": "ollama/"}
KNOWN_PREFIXES = ("bedrock/", "ollama/", "ollama_chat/")


def with_prefix(model: str, prefix: str) -> str:
    """'qwen2.5:7b' -> 'ollama_chat/qwen2.5:7b'; 'amazon.nova-lite-v1:0' -> 'bedrock/amazon.nova-lite-v1:0'.

    A model that already names a provider is left alone, so LLM_MODEL=bedrock/... or ollama_chat/... also works.
    """
    model = model.strip()
    if model.startswith(KNOWN_PREFIXES):
        return model
    if prefix == "bedrock/" and "/" in model:  # e.g. bedrock/converse/..., or another LiteLLM provider on purpose
        return model
    return prefix + model


def ollama_name(model: str) -> str:
    """LiteLLM model id -> the name Ollama knows ('ollama_chat/qwen2.5:7b' -> 'qwen2.5:7b')."""
    for prefix in ("ollama_chat/", "ollama/"):
        if model.startswith(prefix):
            return model[len(prefix):]
    return model


@lru_cache
def get_settings() -> Settings:
    return Settings()
