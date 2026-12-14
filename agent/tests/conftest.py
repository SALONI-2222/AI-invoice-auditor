"""Unit tests run without Docker, Postgres, Redis, Qdrant or AWS.

Run from the agent folder:  pip install -r requirements.txt pytest && pytest -q
"""
import os
import sys
from pathlib import Path

import pytest

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR))

os.environ.setdefault("POSTGRES_USER", "test")
os.environ.setdefault("POSTGRES_PASSWORD", "test")
os.environ.setdefault("RULES_PATH", str(AGENT_DIR / "config" / "rules.yaml"))
os.environ.setdefault("PROMPTS_PATH", str(AGENT_DIR / "config" / "prompts.yaml"))
# Unit tests call the tools in-process; tests/test_mcp_routing.py starts a real MCP server and turns
# routing on to test the path every tool call takes in production (TOOLS_VIA_MCP=true).
os.environ.setdefault("TOOLS_VIA_MCP", "false")


@pytest.fixture
def rules():
    from config.rules import get_rules

    return get_rules()


@pytest.fixture
def erp():
    """Point the ERP client at the in-process fake mock-erp (TestClient is an httpx.Client)."""
    from fastapi.testclient import TestClient

    from services import erp_client
    from tests.fake_erp import app

    erp_client.set_client(TestClient(app))
    yield erp_client
    erp_client.set_client(None)
