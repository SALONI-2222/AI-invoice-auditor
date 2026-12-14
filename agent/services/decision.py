"""Turns discrepancies into a recommendation using the policies in rules.yaml.

Deterministic and explainable: the reasons list says exactly which rule fired.
"""
from __future__ import annotations

from typing import Any

# rules.yaml action -> value stored in audit.invoice_audit.recommendation
ACTION_TO_RECOMMENDATION = {"reject": "reject", "manual_review": "review", "flag": "review", "approve": "approve"}
POLICY_FOR_CODE = {
    "invalid_currency": "invalid_currency_action",
    "vendor_not_found": "unknown_vendor_action",
    "missing_field": "missing_field_action",
    "invalid_type": "missing_field_action",
    "line_total_mismatch": "total_mismatch_action",
    "subtotal_mismatch": "total_mismatch_action",
    "invoice_total_mismatch": "total_mismatch_action",
    "tax_mismatch": "total_mismatch_action",
    "gst_mismatch": "total_mismatch_action",
    "suspicious_content": "suspicious_content_action",  # RAI: instructions hidden in the invoice text
}
RANK = {"approve": 0, "review": 1, "reject": 2}


def decide(issues: list[dict], translation_confidence: float | None, rules: dict[str, Any]) -> dict[str, Any]:
    policies = rules.get("validation_policies", {})
    threshold = float(policies.get("auto_approve_confidence_threshold", 0.95))
    recommendation, reasons = "approve", []

    for issue in issues:
        policy_key = POLICY_FOR_CODE.get(issue["code"])
        action = policies.get(policy_key) if policy_key else None
        if action is None:
            # no explicit policy: critical issues reject, everything else needs a human
            action = "reject" if issue["severity"] == "critical" else "manual_review"
        outcome = ACTION_TO_RECOMMENDATION.get(str(action), "review")
        reasons.append(f"{issue['code']} on {issue['field_name']} -> {outcome}")
        if RANK[outcome] > RANK[recommendation]:
            recommendation = outcome

    confidence = 1.0 if translation_confidence is None else float(translation_confidence)
    if recommendation == "approve" and confidence < threshold:
        recommendation = "review"
        reasons.append(f"translation confidence {confidence:.3f} < auto-approve threshold {threshold}")

    if not issues:
        validation_status = "passed"
    elif recommendation == "reject":
        validation_status = "failed"
    else:
        validation_status = "partial"
    if not reasons:
        reasons.append("no discrepancies and confidence above threshold")
    return {"recommendation": recommendation, "validation_status": validation_status, "reasons": reasons}
