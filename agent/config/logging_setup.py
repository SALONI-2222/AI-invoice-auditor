"""Logging goes to stdout only (container rule: never log to files inside the container)."""
import logging
import sys
import warnings


def setup_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # LiteLLM, httpx and the MCP / A2A / ADK libraries are very chatty at INFO
    for noisy in ("LiteLLM", "litellm", "httpx", "httpx2", "httpcore", "botocore", "mcp", "a2a", "google_adk",
                  "google_genai", "langfuse", "opentelemetry"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # ADK probes Google Cloud mTLS for every MCP connection; without Google credentials (we use Bedrock) the
    # probe fails harmlessly. Keep that one warning out of the log.
    logging.getLogger("google_adk.google.adk.tools.mcp_tool.mcp_session_manager").setLevel(logging.ERROR)
    # Google ADK marks its A2A support "experimental" with a Python warning on every A2A request.
    warnings.filterwarnings("ignore", message=r"\[EXPERIMENTAL\]")
