"""Pure preparation and validation for one evidence-bounded RCA draft review."""

import json

from loghawk.api.services import investigation_assessment as assessment
from loghawk.api.services import investigation_current_status as current_status
from loghawk.builtin_tasks.contracts import validate_arguments


REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "outcome": {"type": "string", "enum": ["ACCEPTED", "CORRECTED", "INCONCLUSIVE"]},
        "issues": {
            "type": "array", "maxItems": 10,
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": [
                        "correlation", "duration", "overgeneralization", "http_error_vs_timeout",
                        "root_cause", "coverage", "citation", "other"]},
                    "text": {"type": "string", "minLength": 1, "maxLength": 1000},
                    "references": {"type": "array", "maxItems": 10,
                                   "items": {"type": "string", "minLength": 2, "maxLength": 200}},
                },
                "required": ["category", "text", "references"], "additionalProperties": False,
            },
        },
        "assessment": json.loads(json.dumps(assessment.ASSESSMENT_SCHEMA)),
    },
    "required": ["outcome", "issues", "assessment"], "additionalProperties": False,
}


def response_schema(status_version=0):
    schema = json.loads(json.dumps(REVIEW_SCHEMA))
    if status_version in {1, 2}:
        schema["properties"]["current_status"] = current_status.status_schema(status_version)
        schema["required"].append("current_status")
    elif status_version != 0:
        raise ValueError("Unsupported saved current-status format.")
    return schema


def prepare_messages(prompt, draft, aliases, evidence_messages, *, status_version=0, observations=None,
                     schema=None):
    """Reuse the exact supplied evidence; never collect or silently drop records."""
    if not isinstance(prompt, dict) or not isinstance(prompt.get("text"), str) or not prompt["text"].strip():
        raise ValueError("This saved request has no conclusion-review prompt. Start a new RCA request to enable review.")
    user_messages = [message for message in evidence_messages if message.get("role") == "user"]
    if len(user_messages) != 1:
        raise ValueError("The explanation's exact evidence payload is unavailable for review.")
    payload = json.loads(user_messages[0]["content"])
    # The generated draft replaces the earlier provisional assessment as the
    # object under review; primary evidence and coverage remain unchanged.
    payload.pop("prior_assessment", None)
    data = {"draft": assessment.model_assessment(draft, aliases), "evidence_context": payload}
    if status_version:
        data["current_status_observations"] = observations
    serialize = lambda value: json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return [{"role": "system", "content": prompt["text"] + "\nOutput JSON schema:\n" + serialize(schema or response_schema(status_version))},
            {"role": "user", "content": serialize(data)}]


def validate_response(value, draft, aliases, references, *, status_version=0, observations=None):
    """Validate shape and supplied citations; AI's semantic judgment is provisional."""
    schema = response_schema(status_version)
    status_value = None
    if status_version and isinstance(value, dict):
        status_value = value.get("current_status")
        value = {key: item for key, item in value.items()
                 if key != "current_status"}
        schema["properties"].pop("current_status")
        schema["required"].remove("current_status")
    result = validate_arguments(schema, value)
    result["assessment"] = assessment.validate_model_assessment(result["assessment"], aliases, references)
    supplied = {label: ref for ref, label in aliases.items() if ref in references}
    for issue in result["issues"]:
        if any(label not in supplied for label in issue["references"]):
            raise ValueError("Review issue cites evidence not supplied to this attempt.")
        issue["references"] = [supplied[label] for label in dict.fromkeys(issue["references"])]
    if result["outcome"] == "ACCEPTED" and (result["issues"] or result["assessment"] != draft):
        raise ValueError("An accepted review must preserve the draft unchanged and report no corrections.")
    if result["outcome"] == "CORRECTED" and not result["issues"]:
        raise ValueError("A corrected review must explain the issues corrected.")
    if status_version:
        warnings = []
        diagnostics = {
            "submitted_current_status": json.loads(json.dumps(status_value)),
            "eligible_evidence_labels": sorted(supplied),
            "eligible_application_observations": (observations or {}).get("candidate_observations", []),
            "validation_error": None, "fallback_applied": False,
            "status_source": "model",
        }
        if status_version == 2:
            result["current_status"], branch_diagnostics, warnings = current_status.validate_decisions(
                status_value, aliases, references, observations or {})
            diagnostics.update(branch_diagnostics)
        else:
            try:
                result["current_status"] = current_status.validate_status(
                    status_value, aliases, references, observations or {})
                if isinstance(status_value, dict) and "as_of" in status_value:
                    warnings.append("Ignored legacy model-supplied as_of; LogHawk derives observation time from cited evidence.")
            except ValueError as exc:
                diagnostics.update(validation_error=str(exc), fallback_applied=True,
                                   status_source="server_fallback")
                result["current_status"] = current_status.unknown(
                    "The current-status response failed validation; "
                    "the separately validated assessment was retained.")
                warnings.append(
                    "Invalid current-status response replaced with UNKNOWN.")
            diagnostics["as_of_source"] = (
                "latest_cited_application_observation"
                if result["current_status"]["status"] != "UNKNOWN" else "none_for_unknown")
        diagnostics["accepted_current_status"] = result["current_status"]
        diagnostics["normalization_warnings"] = warnings
        result["current_status_validation"] = diagnostics
        result["validation_warnings"] = warnings
    return result
