"""Translation agent. Tool: Lang-Bridge Tool (tools/invoice_tools.py -> services/translation.py).

Detects the language locally (langdetect), passes English through with confidence 1.0, and
translates other languages with TRANSLATION_MODEL (defaults to LLM_MODEL; the spec's model selection
names Cohere Command R+, with automatic fallback to LLM_MODEL). Chunks are cached in Redis.
If the model call fails, the original text is kept and confidence is set to 0.0, which is below the
0.95 auto-approve threshold, so the invoice goes to manual review instead of being lost.
"""
from __future__ import annotations

from typing import Any

from database import audit_repo
from nodes.common import guarded
from services.translation import translate_text  # noqa: F401  (re-exported for tests and scripts)
from state import InvoiceState
from tools.invoice_tools import lang_bridge


@guarded("translate")
def translate_node(state: InvoiceState) -> dict[str, Any]:
    bridged = lang_bridge(state["raw_text"], state.get("file_name") or "")
    warnings = list(state.get("warnings", [])) + bridged["warnings"]
    audit_repo.save_translation(state["invoice_id"], bridged["translated_text"], bridged["source_language"],
                                bridged["translation_confidence"])
    return {
        "source_language": bridged["source_language"],
        "translated_text": bridged["translated_text"],
        "translation_confidence": bridged["translation_confidence"],
        "warnings": warnings,
    }
