"""Validated investigation assessments and deterministic evidence references."""
import hashlib
import json
import re

from loghawk.builtin_tasks.contracts import validate_arguments
from loghawk.config import LH_LLM_TOOL_MAX_EVIDENCE_REFERENCES_PER_CLAIM

CLAIM = {
    "type": "object", "properties": {
        "text": {"type": "string", "minLength": 1, "maxLength": 1500,
                 "description": "One concise evidence-based claim; preserve material uncertainty and coverage limits."},
        "references": {"type": "array", "items": {"type": "string", "maxLength": 200},
                       "maxItems": LH_LLM_TOOL_MAX_EVIDENCE_REFERENCES_PER_CLAIM,
                       "description": f"At most {LH_LLM_TOOL_MAX_EVIDENCE_REFERENCES_PER_CLAIM} distinct supplied evidence labels supporting this claim. Cite primary records; do not repeat labels."},
    }, "required": ["text", "references"], "additionalProperties": False,
}
ASSESSMENT_SCHEMA = {
    "type": "object", "properties": {
        **{key: {"type": "array", "items": CLAIM, "maxItems": 10}
           for key in ("observations", "hypotheses", "contradictions")},
        **{key: {"type": "array", "items": {"type": "string", "maxLength": 1000}, "maxItems": 10}
           for key in ("missing_evidence", "next_steps")},
        "conclusion": CLAIM,
    },
    "required": ["observations", "hypotheses", "contradictions", "missing_evidence", "conclusion", "next_steps"],
    "additionalProperties": False,
}
SEARCH_SCHEMA = {
    "type": "object", "properties": {
        "query": {"type": "string", "minLength": 1, "maxLength": 1000},
        "limit": {"type": "integer", "minimum": 1, "maximum": 5, "default": 3},
    }, "required": ["query"], "additionalProperties": False,
}


RUNBOOK_SEARCH_SCHEMA = {
    "type": "object", "properties": {
        "requested": {"type": "boolean"},
        "reason": {"type": "string", "minLength": 20, "maxLength": 500},
    }, "required": ["requested", "reason"], "additionalProperties": False,
}
FINISH_SCHEMA = {
    **ASSESSMENT_SCHEMA,
    "properties": {**ASSESSMENT_SCHEMA["properties"], "runbook_search": RUNBOOK_SEARCH_SCHEMA},
    "required": [*ASSESSMENT_SCHEMA["required"], "runbook_search"],
}


def citation_schema(schema, visible, observations=None):
    """Limit the model's choices without changing shared schemas or server validation."""
    result = json.loads(json.dumps(schema))
    labels = sorted({v for v in visible if re.fullmatch(r"E[1-9][0-9]*", v)},
                    key=lambda v: (len(v), v))
    candidates = {item["reference"] for item in (observations or {}).get("candidate_observations", [])}
    recent = [v for v in labels if v in candidates]

    def restrict(node, allowed):
        refs = node["properties"]["references"]
        if allowed:
            refs["items"]["enum"] = allowed
        else:
            refs["maxItems"] = 0  # An empty enum is invalid JSON Schema.

    fields = result["properties"]
    claims = fields.get("assessment", result)["properties"]
    for section in ("observations", "hypotheses", "contradictions"):
        restrict(claims[section]["items"], labels)
    restrict(claims["conclusion"], labels)
    if "issues" in fields:
        restrict(fields["issues"]["items"], labels)
    if "current_status" in fields:
        status = fields["current_status"]
        outcomes = status["properties"].get("application_outcomes")
        # Format 2 also allows evidence tying the observation to the incident.
        restrict(status, labels if outcomes else recent)
        if outcomes:
            restrict(outcomes, recent)
    return result


def tools(*, include_current_check=False):
    from loghawk.api.services.investigation_raw_correlation import ANALYZE_RAW_LOGS_SCHEMA
    from loghawk.api.services.investigation_current_status import CHECK_TOOL_SCHEMA
    check_tools = [{"type": "function", "function": {
        "name": "record_current_check",
        "description": (
            "Record whether the user's request requires current application outcomes "
            "(current status or remediation). Initially use pending once when required, "
            "otherwise not_required with a reason. Before attempted, obtain an actual "
            "application-outcome execution: reuse an eligible result already collected, "
            "or request execution using a supplied contract; discover the collector "
            "contract only if missing. Update attempted using collector_references: "
            "copy checkpoint_reference from the recorded outcome ledger, or declare "
            "each exact ID with id_type=call_id or run_id. Never use E labels or model "
            "tool-call IDs. Readiness, configuration and discovery do not qualify. "
            "After rejection, correct the reference to an existing qualifying execution "
            "or request the missing outcome collection; do not resubmit readiness "
            "references or unchanged pending. Pending/not_required/skipped use "
            "collector_references=[]. Use skipped only with a specific supported "
            "reason. This records a checkpoint; it never runs a collector or "
            "establishes ongoing impact/recovery."
        ),
        "parameters": CHECK_TOOL_SCHEMA}}] if include_current_check else []
    return check_tools + [
        {"type": "function", "function": {
            "name": "analyze_raw_logs",
            "description": "Ask the configured Raw-log correlation model to correlate saved raw logs by request/trace/span identifiers. The server selects records only by UTC time windows. Omit windows to use linked incidents. For another batch, copy continuation_arguments exactly; for example, {\"continuation\":\"C1\"} is the entire arguments object. Use only a token returned by this request. Do not also include incident_labels or windows: the token already identifies the saved selection. To request a different selection, omit continuation. Explicit windows analyze surrounding context without adding evidence or changing linked incidents. No collector runs.",
            "parameters": ANALYZE_RAW_LOGS_SCHEMA}},
        {"type": "function", "function": {
            "name": "search_knowledge",
            "description": "Retrieve saved RAG document excerpts as background knowledge, not live observations.",
            "parameters": SEARCH_SCHEMA}},
        {"type": "function", "function": {
            "name": "finish_investigation",
            "description": f"Finish with a concise assessment of roughly 500-700 tokens: 3-5 key observations where supported, hypotheses, contradictions, missing evidence, conclusion and next steps. Cite primary supplied evidence labels, at most {LH_LLM_TOOL_MAX_EVIDENCE_REFERENCES_PER_CLAIM} distinct labels per claim. Observations require references. Preserve uncertainty and coverage limits. Declare runbook_search.requested from the user question and explain why; this is workflow metadata, not evidence. When requested, perform a relevant search_knowledge call before finishing if budgets permit. Call alone; the validated assessment is the final response.",
            "parameters": FINISH_SCHEMA}},
    ]


def fingerprint(target, arguments):
    payload = [target.get("kind"), target.get("task_id", target["name"]),
               target["version"], target.get("artifact_id"), arguments]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def context_references(snapshot):
    """References are derived from immutable selected records, not user-supplied claims."""
    refs = {}
    for incident in snapshot.get("incidents", []):
        refs["incident:" + incident["id"]] = "imported incident"
    for finding in snapshot.get("findings", []):
        refs["finding:" + finding["id"]] = "user finding"
    for source in snapshot.get("evidence", []):
        for row in source.get("records", []):
            refs[f"source:{source['source_id']}:record:{row['record_number']}"] = "imported record"
        if source.get("collector_evidence"):
            refs["source:" + source["source_id"]] = "attached collector result"
    return refs


def assign_alias(reference, aliases):
    """Assign a stable, request-scoped model label to a canonical evidence reference."""
    if reference not in aliases:
        aliases[reference] = f"E{len(aliases) + 1}"
    return aliases[reference]


def assign_aliases(references, aliases=None):
    result = dict(aliases or {})
    for reference in references:
        assign_alias(reference, result)
    return result


def model_context(value, aliases, *, hide_source_ids=False):
    """Prepare evidence for a model without exposing canonical evidence IDs."""
    if isinstance(value, list):
        return [model_context(item, aliases, hide_source_ids=hide_source_ids) for item in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if hide_source_ids and key == "source_id":
                continue
            if key == "evidence_ref" and isinstance(item, str):
                result[key] = aliases.get(item, "[unavailable]")
            else:
                result[key] = model_context(item, aliases, hide_source_ids=hide_source_ids)
        if isinstance(value.get("evidence_ref"), str) and value["evidence_ref"] in aliases and "id" in result:
            result["id"] = aliases[value["evidence_ref"]]
        return result
    return value


def model_assessment(value, aliases):
    """Translate canonical references in a saved assessment to model-facing labels."""
    result = json.loads(json.dumps(value))
    for key in ("observations", "hypotheses", "contradictions", "conclusion"):
        claims = [result[key]] if key == "conclusion" else result[key]
        for claim in claims:
            claim["references"] = [aliases.get(reference, "[unavailable]")
                                   for reference in claim["references"]]
    return result


class CitationReviewRequired(ValueError):
    """A structurally valid draft whose citation support needs human review."""
    def __init__(self, review):
        super().__init__("Explanation needs citation review; readable draft retained.")
        self.review = review


def _citation_problem(label, sources, supplied):
    if label in {"incident_context", "collection_notice", "workflow_metadata", "evidence_type_guidance"}:
        return "metadata_label", "This field groups data or instructions. Cite the supporting E-labels instead."
    if re.fullmatch(r"S[1-9][0-9]*", label):
        source = next((s for s in sources if s.get("evidence_id") == label), None)
        if source and source.get("source_id"):
            name = str(source.get("name") or label).replace("\\", "/").rsplit("/", 1)[-1]
            name = " ".join(name.split())[:120]
            prefix = f"source:{source['source_id']}:record:"
            records = [key for key, ref in supplied.items() if ref.startswith(prefix)]
            hint = ("Available record labels include " + ", ".join(records[:4]) + "."
                    if records else "No record from this file was supplied for citation.")
            return "source_label", f"In the evidence list, {label} identifies the file {name}. {hint}"
        return "source_label", "A source ID cannot support a claim. Cite the relevant record's E-label."
    return "unknown_label", "Unresolved evidence label"


def validate_model_assessment(value, aliases, references, *, saved_references=None, sources=()):
    """Normalize supplied inline citations; retain citation problems as a separate draft."""
    shape_schema = json.loads(json.dumps(ASSESSMENT_SCHEMA))
    for key in ("observations", "hypotheses", "contradictions", "conclusion"):
        schema = shape_schema["properties"][key]
        claim_schema = schema if key == "conclusion" else schema["items"]
        claim_schema["properties"]["references"].pop("maxItems")
    result = validate_arguments(shape_schema, value)
    original = json.loads(json.dumps(result))
    supplied = {label: ref for ref, label in aliases.items() if ref in references}
    saved = set(aliases) if saved_references is None else set(saved_references)
    known = {label: ref for ref, label in aliases.items()}
    warnings, support = [], {}
    for section in ("observations", "hypotheses", "contradictions", "conclusion"):
        claims = [result[section]] if section == "conclusion" else result[section]
        for index, claim in enumerate(claims):
            inline = re.findall(r"(?<![A-Za-z0-9_])E[1-9][0-9]*(?![A-Za-z0-9_])", claim["text"])
            labels = list(dict.fromkeys([*claim["references"], *inline]))
            claim["references"] = labels
            location = section + ":" + str(index)
            support[location] = [supplied[label] for label in labels if label in supplied]
            for label in labels:
                if label in supplied:
                    continue
                if label not in known:
                    reason, message = _citation_problem(label, sources, supplied)
                elif known[label] in saved:
                    reason, message = "omitted_from_input", "Saved evidence exists; not supplied for this assessment"
                else:
                    reason, message = "content_unavailable", "Referenced content unavailable"
                warnings.append({"section": section, "claim_index": index,
                                 "label": label, "reason": reason, "message": message})
            if len(labels) > LH_LLM_TOOL_MAX_EVIDENCE_REFERENCES_PER_CLAIM:
                warnings.append({"section": section, "claim_index": index, "label": "",
                                 "reason": "reference_limit", "message": "Claim exceeds the configured evidence-reference limit; no references were discarded"})
    if warnings:
        raise CitationReviewRequired({"status": "NEEDS_CITATION_REVIEW", "draft": original,
                                      "normalized_draft": result, "warnings": warnings,
                                      "supplied_references": support})
    for section in ("observations", "hypotheses", "contradictions", "conclusion"):
        claims = [result[section]] if section == "conclusion" else result[section]
        for claim in claims:
            claim["references"] = [supplied[label] for label in claim["references"]]
    return validate(result, references)


def render_citation_draft(review, citation_labels=None):
    """Render a marked draft without passing it off as a validated assessment."""
    citation_labels = citation_labels or {}
    lines = ["EXPLANATION NEEDS CITATION REVIEW", "",
             "Some citations could not be validated. This draft is not a validated assessment or remediation basis.", ""]
    draft = review["normalized_draft"]
    for section in ("observations", "hypotheses", "contradictions", "missing_evidence", "conclusion", "next_steps"):
        lines.append(section.replace("_", " ").title())
        entries = [draft[section]] if section == "conclusion" else draft[section]
        for index, entry in enumerate(entries):
            if isinstance(entry, str):
                lines.append("- " + entry)
                continue
            lines.append("- " + entry["text"])
            refs = review["supplied_references"].get(section + ":" + str(index), [])
            if refs:
                lines.append("  Supplied references: " + "; ".join(
                    citation_labels.get(ref, "Evidence citation unavailable") for ref in refs))
            for warning in review["warnings"]:
                if warning["section"] == section and warning["claim_index"] == index:
                    lines.append("  Citation warning: " + (warning["label"] + " — " if warning["label"] else "") + warning["message"])
        if not entries:
            lines.append("- None reported.")
        lines.append("")
    return "\n".join(lines)


def validate(value, references):
    result = validate_arguments(ASSESSMENT_SCHEMA, value)
    for key in ("observations", "hypotheses", "contradictions", "conclusion"):
        claims = [result[key]] if key == "conclusion" else result[key]
        for claim in claims:
            unknown = set(claim["references"]) - set(references)
            if unknown:
                raise ValueError("Unknown evidence reference(s): " + ", ".join(sorted(unknown)))
            if key == "observations" and not claim["references"]:
                raise ValueError("Every observation requires a saved evidence reference.")
    return result


def partial(reason):
    return {"observations": [], "hypotheses": [], "contradictions": [],
            "missing_evidence": [reason[:1000]],
            "conclusion": {"text": "Investigation incomplete; saved evidence does not establish a verified root cause.",
                           "references": []},
            "next_steps": ["Review saved evidence and the stop reason before starting another request."]}


def render(value, citation_labels=None):
    citation_labels = citation_labels or {}
    lines = []
    for key in ("observations", "hypotheses", "contradictions", "missing_evidence", "conclusion", "next_steps"):
        lines.append(key.replace("_", " ").title())
        entries = [value[key]] if key == "conclusion" else value[key]
        for item in entries:
            if isinstance(item, str):
                lines.append("- " + item)
            else:
                citations = [citation_labels.get(reference, "Evidence citation unavailable")
                             for reference in item["references"]]
                lines.append("- " + item["text"] +
                             (f"\n  Evidence: {'; '.join(citations)}" if citations else ""))
        if not entries:
            lines.append("- None reported.")
        lines.append("")
    return "\n".join(lines)
