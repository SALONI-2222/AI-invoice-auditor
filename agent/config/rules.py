"""Loads config/rules.yaml and config/prompts.yaml.

Both are copied into the image; mount ./agent/config over /app/config in compose
if you want to change tolerances or prompts without rebuilding. `reload()` re-reads them.
"""
from __future__ import annotations

from functools import lru_cache
from string import Template
from typing import Any

import yaml

from config.settings import get_settings


@lru_cache
def get_rules() -> dict[str, Any]:
    with open(get_settings().rules_path, encoding="utf-8") as fh:
        rules = yaml.safe_load(fh) or {}
    _validate(rules)
    return rules


@lru_cache
def get_prompts() -> dict[str, Any]:
    with open(get_settings().prompts_path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def reload() -> None:
    get_rules.cache_clear()
    get_prompts.cache_clear()


def _validate(rules: dict[str, Any]) -> None:
    """Fail fast at startup if the rules file is missing a section the agents rely on."""
    for key in ("required_fields", "tolerances", "accepted_currencies", "validation_policies"):
        if key not in rules:
            raise ValueError(f"rules.yaml is missing the '{key}' section")


def tolerance(name: str, default: float = 0.0) -> float:
    return float(get_rules().get("tolerances", {}).get(name, default))


def policy(name: str, default: Any = None) -> Any:
    return get_rules().get("validation_policies", {}).get(name, default)


def build_messages(prompt_name: str, persona: str = "auditor", **values: Any) -> list[dict[str, str]]:
    """Render a prompt template from prompts.yaml into chat messages.

    Templates use $placeholders (string.Template), so JSON braces in prompts are safe.
    """
    prompts = get_prompts()
    tpl = prompts[prompt_name]
    persona_text = prompts.get("personas", {}).get(persona, "")
    system = Template(tpl.get("system", "")).safe_substitute(persona=persona_text, **values)
    user = Template(tpl["user"]).safe_substitute(**{k: str(v) for k, v in values.items()})
    messages = []
    if system.strip():
        messages.append({"role": "system", "content": system.strip()})
    messages.append({"role": "user", "content": user})
    return messages
