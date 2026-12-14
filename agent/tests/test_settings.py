"""LLM_MODEL drives every LLM call; ids without a provider prefix are routed to Bedrock."""
from config.settings import Settings

BASE = {"postgres_user": "u", "postgres_password": "p"}


def test_default_is_nova_lite_everywhere():
    s = Settings(**BASE)
    assert s.translation_model == s.reasoning_model == "bedrock/amazon.nova-lite-v1:0"


def test_llm_model_without_prefix(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "amazon.nova-lite-v1:0")
    s = Settings(**BASE)
    assert s.translation_model == s.reasoning_model == "bedrock/amazon.nova-lite-v1:0"


def test_inference_profile_id(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "us.amazon.nova-lite-v1:0")
    assert Settings(**BASE).translation_model == "bedrock/us.amazon.nova-lite-v1:0"


def test_per_task_override(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "amazon.nova-lite-v1:0")
    monkeypatch.setenv("TRANSLATION_MODEL", "amazon.nova-pro-v1:0")
    s = Settings(**BASE)
    assert (s.translation_model, s.reasoning_model) == ("bedrock/amazon.nova-pro-v1:0", "bedrock/amazon.nova-lite-v1:0")
