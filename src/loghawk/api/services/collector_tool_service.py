"""Bounded native tool calling. Only server-selected saved collectors can execute."""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import logging
import os
import re
import time
import promql_parser
from uuid import uuid4

from loghawk import config
from loghawk.api.services import collector_tool_store as store, task_runner, task_store2, investigation_context
from loghawk.api.services import investigation_assessment as assessment, rag_service, rca_profiles
from loghawk.api.services import investigation_raw_correlation as raw_correlation
from loghawk.api.services.collector_evidence import bounded_json, compact_evidence, evidence_metadata, prepare_model_evidence
from loghawk.builtin_tasks import builtin_task_registry as registry
from loghawk.builtin_tasks.loader import load_definitions
from loghawk.builtin_tasks.contracts import validate_arguments, validate_schema
from loghawk.llm import get_llm_client
from loghawk.llm.client import _chat_model, EmptyToolResponseError
from loghawk.prompts.loader import load_prompt

logger = logging.getLogger(__name__)

AI_POLICIES = {"ai-assisted", "auto-approved"}
SYSTEM = load_prompt("collector_tools/tool_loop.txt")


def redact(value):
    """Redact sensitive keys and configured credentials before model/audit exposure."""
    from loghawk.builtin_tasks import tools_config

    sensitive = re.compile(r"password|secret|token|api.?key|authorization|credential", re.I)
    secrets = [str(v) for source in (vars(config), vars(tools_config), os.environ)
               for k, v in source.items() if sensitive.search(k) and isinstance(v, str) and len(v) >= 4]

    def clean(item):
        if isinstance(item, dict):
            return {str(k): "[REDACTED]" if sensitive.search(str(k)) else clean(v) for k, v in item.items()}
        if isinstance(item, list):
            return [clean(v) for v in item]
        if isinstance(item, str):
            try:
                parsed = json.loads(item)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, (dict, list)):
                return json.dumps(clean(parsed), ensure_ascii=False)
            for secret in sorted(set(secrets), key=len, reverse=True):
                item = item.replace(secret, "[REDACTED]")
            item = re.sub(r"(?i)(Bearer\s+)\S+", r"\1[REDACTED]", item)
            item = re.sub(r'(?i)((?:password|token|secret|api_key)\s*[=:]\s*)[^\s,;]+', r'\1[REDACTED]', item)
        return item
    return clean(value)


def _audit_copy(value, redaction_enabled):
    """Apply the request redaction preference to persisted audit/evidence copies."""
    return redact(value) if redaction_enabled else value


def redact_audit_metadata(value):
    """Preserve known numeric LLM settings/counts; redact other metadata."""
    safe_numeric_fields = {
        "LH_LLM_TOOL_MAX_TOKENS",
        "LH_LLM_REASONING_MAX_TOKENS",
        "LH_LLM_RAWLOG_CORRELATION_MAX_TOKENS",
        "estimated_input_tokens", "reserved_output_tokens", "input_budget_tokens", "context_length_tokens",
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
        "cached_tokens",
        "reasoning_tokens",
        "audio_tokens",
        "text_tokens",
        "image_tokens",
        "accepted_prediction_tokens",
        "rejected_prediction_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    }
    safe_containers = {
        "usage",
        "context_preparation",
        "prompt_tokens_details",
        "completion_tokens_details",
        "input_tokens_details",
        "output_tokens_details",
    }
    cleaned = redact(value)
    if not isinstance(value, dict):
        return cleaned

    for key, item in value.items():
        if (
            key in safe_numeric_fields
            and isinstance(item, int)
            and not isinstance(item, bool)
            and item >= 0
        ):
            cleaned[key] = item
        elif key in safe_containers and isinstance(item, dict):
            cleaned[key] = redact_audit_metadata(item)
    return cleaned


def catalog() -> dict[str, dict]:
    result = {}
    for item in registry.list_tasks(task_kind="collector"):
        if not item["approved"] or not item["enabled"] or item.get("execution_policy") not in AI_POLICIES:
            continue
        if str(load_definitions().get(item["name"], {}).get("version")) != str(item["version"]):
            continue
        result["builtin_" + item["name"].replace("-", "_")] = {
            "name": item["name"], "version": str(item["version"]), "kind": "builtin",
            "policy": item["execution_policy"], "schema": validate_schema(item["arguments_schema"]),
            "description": item["description"][:1000],
        }
    for task in task_store2.list_tasks():
        artifact = task.get("latest_artifact") or {}
        if (task.get("task_kind") != "collector" or task.get("execution_policy") not in AI_POLICIES
                or task["artifact_type"] not in {"python", "bash", "powershell", "windows-cmd"}
                or not artifact.get("approved") or not artifact.get("enabled")
                or artifact.get("arguments_schema") is None):
            continue
        try:
            schema = validate_schema(artifact["arguments_schema"])
        except ValueError:
            continue
        result["collector_" + task["id"]] = {
            "name": task["name"], "version": str(artifact["version"]), "kind": "custom",
            "task_id": task["id"], "artifact_id": artifact["id"],
            "policy": task["execution_policy"], "schema": schema,
            "description": task.get("description", "")[:1000],
        }
    return result


DISCOVERY_SCHEMA = {
    "type": "object", "properties": {
        "query": {"type": "string", "maxLength": 200, "default": ""},
        "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
        "offset": {"type": "integer", "minimum": 0, "maximum": 100000, "default": 0},
    }, "required": [], "additionalProperties": False,
}


def _dispatcher_tools():
    return [
        {"type": "function", "function": {
            "name": "list_collectors",
            "description": "Discover eligible collector contracts by name or capability; paginate using next_offset. For Prometheus metric names or labels, discover and execute prometheus-discover.",
            "parameters": DISCOVERY_SCHEMA,
        }},
        {"type": "function", "function": {
            "name": "execute_collector",
            "description": "Request the exact collector version returned by list_collectors. The server enforces argument review and execution-policy confirmation.",
            "parameters": {"type": "object", "properties": {
                "collector_id": {"type": "string"},
                "version": {"type": "string"},
                "arguments": {"type": "object", "additionalProperties": True},
            }, "required": ["collector_id", "version", "arguments"], "additionalProperties": False},
        }},
    ]


STOP_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "enum": ["missing_information", "cannot_execute"]},
        "message": {"type": "string", "minLength": 1, "maxLength": 1000},
    },
    "required": ["reason", "message"],
    "additionalProperties": False,
}


def _stop_schema(state):
    if not state.get("investigation_context"):
        return STOP_SCHEMA
    return {**STOP_SCHEMA, "properties": {**STOP_SCHEMA["properties"],
            "reason": {"type": "string", "enum": ["missing_information", "cannot_execute", "evidence_sufficient"]}}}


def _limit(state, name):
    return state.get("limits", {}).get(name, getattr(config, "LH_LLM_TOOL_" + name))


def _progress(state, *, reason=None):
    state["loop_progress"] = {
        "mode": state.get("mode", "configured"),
        "model": state.get("model", config.LH_LLM_TOOL_MODEL),
        "reasoning_model": state.get("reasoning_model", config.LH_LLM_REASONING_MODEL),
        "rawlog_correlation_model": state.get("rawlog_correlation_model",
            state.get("reasoning_model", config.LH_LLM_REASONING_MODEL)),
        "model_turns": state.get("model_turns", 0),
        "discovery_calls": state["discovery_calls"],
        "execution_requests": state["execution_requests"],
        "knowledge_searches": state.get("knowledge_searches", 0),
        "raw_correlation_calls": state.get("raw_correlation_calls", 0),
        "raw_correlation_remaining_seconds": round(max(0, state.get(
            "raw_correlation_remaining_seconds", 0)), 2),
        "empty_turn_recoveries": state.get("empty_turn_recoveries", 0),
        "limits": state["limits"],
        "remaining_seconds": round(max(0, state["remaining"]), 2),
        "partial": bool(state.get("collection_notice")),
        "stop_reason": reason or state.get("collection_notice", ""),
    }


def _utc_deadline(seconds):
    return (datetime.now(timezone.utc) + timedelta(seconds=max(0, seconds))).isoformat()


def _publish_progress(request_id, state, phase, *, deadline=None, model_timeout=None, detail="", reason=None,
                      raw_timeout=None):
    """Publish actual workflow transitions; polling never drives execution."""
    if deadline is not None:
        state["remaining"] = max(0, deadline - time.monotonic())
    _progress(state, reason=reason)
    store.update_progress(request_id, {
        **state["loop_progress"], "phase": phase, "phase_started_at": store.now(),
        "processing_deadline_at": _utc_deadline(state["remaining"]) if deadline is not None else None,
        "model_call_deadline_at": _utc_deadline(model_timeout) if model_timeout is not None else None,
        "explanation_deadline_at": None,
        "raw_correlation_deadline_at": _utc_deadline(raw_timeout) if raw_timeout is not None else None,
        "detail": str(redact(detail)),
    })


def _reserve_execution(state, target, arguments):
    if not state.get("investigation_context"):
        return
    key = assessment.fingerprint(target, arguments)
    seen = state.setdefault("execution_fingerprints", [])
    if key in seen:
        raise ValueError("Duplicate collector/version/arguments request; no collector ran again. Use saved evidence or finish.")
    seen.append(key)


def _execute_tracked(request_id, state, target, arguments, userid, deadline, *, confirmed=False):
    _publish_progress(request_id, state, "executing_collector", deadline=deadline, detail=target["name"])
    text = _execute(request_id, target, arguments, userid, deadline, confirmed=confirmed,
                    redact_evidence=state.get("redact_evidence", True))
    if state.get("investigation_context"):
        event_id = store.latest_execution_event(request_id)
        event = next((e for e in store.execution_summary(request_id)["events"]
                      if e["call_id"] == event_id), None)
        ref = "collector:" + event_id
        if event and event["status"] == "COMPLETED":
            state["evidence_references"][ref] = "collector result"
            assessment.assign_alias(ref, state.setdefault("evidence_aliases", {}))
        # Prepare from the stored original, without adding a second result envelope.
        original = event["evidence"] if event and event.get("evidence") else text
        text = prepare_model_evidence(original, config.LH_LLM_TOOL_MAX_RESULT_CHARS,
                                      state.get("evidence_aliases"))
    return text


def _search_knowledge(request_id, state, arguments, deadline):
    normalized = dict(arguments)
    normalized["query"] = re.sub(r"\s+", " ", arguments["query"].strip()).casefold().rstrip("?").rstrip()
    key = json.dumps(normalized, sort_keys=True)
    seen = state.setdefault("knowledge_fingerprints", [])
    if key in seen:
        raise ValueError("Duplicate knowledge search; use the previously saved excerpts.")
    seen.append(key)
    _publish_progress(request_id, state, "searching_knowledge", deadline=deadline)
    target = {"name": "search_knowledge", "version": "1"}
    event_id = store.record(request_id, target, redact(arguments), "RUNNING", "")
    try:
        result = redact(rag_service.search_knowledge(**arguments, timeout=_remaining(deadline)))
        for index, chunk in enumerate(result["chunks"], 1):
            ref = f"rag:{event_id}:{index}"
            chunk["evidence_ref"] = ref
            state["evidence_references"][ref] = "background knowledge"
            assessment.assign_alias(ref, state.setdefault("evidence_aliases", {}))
        text = json.dumps(result, ensure_ascii=False)
        status = "COMPLETED"
    except Exception as exc:
        text = json.dumps({"error": str(redact(str(exc))), "kind": "background_knowledge"})
        status = "FAILED"
    store.record(request_id, target, {}, status, text, call_id=event_id)
    prepared = prepare_model_evidence(text, config.LH_LLM_TOOL_MAX_RESULT_CHARS,
                                      state.get("evidence_aliases"))
    store.record_evidence_view(request_id, event_id, None, "knowledge_retrieval", text, prepared,
                               config.LH_LLM_TOOL_MAX_RESULT_CHARS, evidence_metadata(text, prepared))
    return event_id, prepared


def _available_tools(state):
    if state.get("investigation_context") and state.get("finish_recovery_pending"):
        return [tool for tool in assessment.tools()
                if tool["function"]["name"] == "finish_investigation"]
    tools = _dispatcher_tools()
    if state["discovery_calls"] >= _limit(state, "MAX_DISCOVERY_CALLS"):
        tools = [tool for tool in tools if tool["function"]["name"] != "list_collectors"]
    if state["execution_requests"] >= _limit(state, "MAX_EXECUTION_REQUESTS"):
        tools = [tool for tool in tools if tool["function"]["name"] != "execute_collector"]
    if not state["catalog"]:
        tools = [tool for tool in tools if tool["function"]["name"] == "list_collectors"]
    if state.get("investigation_context"):
        extra = assessment.tools()
        if state.get("knowledge_searches", 0) >= _limit(state, "MAX_RAG_SEARCHES"):
            extra = [tool for tool in extra if tool["function"]["name"] != "search_knowledge"]
        raw_sources = any(source.get("evidence_type") == "raw-logs"
                          for source in state["investigation_context"].get("evidence", []))
        if (not raw_sources or state.get("raw_correlation_calls", 0) >= _limit(state, "MAX_RAW_CORRELATION_CALLS")
                or state.get("raw_correlation_remaining_seconds", 0) <= 0):
            extra = [tool for tool in extra if tool["function"]["name"] != "analyze_raw_logs"]
        if state.get("model_turns", 0) >= _limit(state, "MAX_MODEL_TURNS") - 1:
            # Reserve the final turn for a bounded assessment of evidence already saved.
            return [tool for tool in extra if tool["function"]["name"] == "finish_investigation"]
        return tools + extra
    if not state.get("execution_attempted", False):
        tools.append({
            "type": "function",
            "function": {
                "name": "stop_without_execution",
                "description": (
                    ("With investigation context, also stop with evidence_sufficient when attached evidence answers the question. " if state.get("investigation_context") else "") +
                    "Stop because required information is missing or execution is impossible. "
                    "Do not use this to announce future execution or request policy approval; "
                    "LogHawk handles approval."
                ),
                "parameters": _stop_schema(state),
            },
        })
    return tools


def _discover(state, arguments):
    candidates = catalog()
    query = arguments["query"].strip().lower()
    terms = set(re.findall(r"\w+", query))
    def score(key):
        target = candidates[key]
        return len(terms & set(re.findall(r"\w+", (target["name"] + " " + target["description"]).lower())))
    keys = sorted((key for key in candidates if not terms or score(key)),
                  key=lambda key: (-score(key), candidates[key]["name"].lower(), key))
    metric_name_query = bool(re.fullmatch(r"[a-z_:][a-z0-9_:]*", query)
                             and ("_" in query or ":" in query))
    metric_metadata_query = bool(
        terms & {"metric", "metrics"}
        and terms & {"names", "labels", "types", "discover", "available", "list"})
    if (metric_name_query or metric_metadata_query) and not any(
            candidates[key]["name"].lower() == query for key in keys):
        discover_key = next(
            (key for key, target in candidates.items()
             if target["kind"] == "builtin" and target["name"] == "prometheus-discover"),
            None,
        )
        if discover_key is not None:
            keys = [discover_key, *[key for key in keys if key != discover_key]]
    offset = arguments["offset"]
    result = {"collectors": [], "total_matches": len(keys), "next_offset": None,
              "skipped_oversized": 0}
    # Keep complete contracts, never truncate a schema into an unusable JSON fragment.
    def fits(page):
        text = json.dumps(page, ensure_ascii=False)
        reply = {"role": "tool", "tool_call_id": "discovery-budget", "content": text}
        return (len(text) <= config.LH_LLM_TOOL_MAX_RESULT_CHARS
                and _input_tokens([{"role": "user", "content": state.get("original_question", "")}, reply],
                                 _dispatcher_tools() + (assessment.tools() if state.get("investigation_context") else []),
                                 state.get("model")) <= state["budget"])
    if not fits(result):
        raise ValueError("Insufficient discovery context; shorten the question or increase LH_LLM_TOOL_CONTEXT_LENGTH.")
    selected = {}
    cursor = offset
    while cursor < len(keys) and len(result["collectors"]) < arguments["limit"]:
        key = keys[cursor]
        target = candidates[key]
        item = {"collector_id": key, "name": target["name"], "version": target["version"],
                "description": redact(target["description"]), "execution_policy": target["policy"],
                "arguments_schema": redact(target["schema"])}
        result["collectors"].append(item)
        # Reserve the final pagination/notice fields while measuring the full reply.
        preview = {**result, "next_offset": len(keys), "notice": "Some contracts exceed the result/context budget; increase the configured limits to discover them."}
        if not fits(preview):
            result["collectors"].pop()
            if result["collectors"]:
                break
            result["skipped_oversized"] += 1
        else:
            selected[key] = target
        cursor += 1
    result["next_offset"] = cursor if cursor < len(keys) else None
    if result["skipped_oversized"]:
        result["notice"] = "Some contracts exceed the result/context budget; increase the configured limits to discover them."
    state["catalog"].update(selected)
    return json.dumps(result, ensure_ascii=False)


def _discovery_outline(text, *, repeated=False, prior_call_id=None):
    """Keep collector identities while omitting contracts from an older model view."""
    try:
        result = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(result, dict) or not isinstance(result.get("collectors"), list):
        return None
    if repeated:
        brief = _json({"already_discovered": True, "prior_tool_call_id": prior_call_id,
                       "collector_count": len(result["collectors"]),
                       "notice": "Use the earlier contract. If its schema was condensed, "
                                 "search for the specific collector with a different query."})
        return brief if len(brief) < len(text) else _json({"already_discovered": True})
    collectors = [{"collector_id": item.get("collector_id"), "name": item.get("name"),
                   "version": item.get("version")}
                  for item in result["collectors"] if isinstance(item, dict)]
    outline = {"collectors": collectors, "total_matches": result.get("total_matches"),
               "next_offset": result.get("next_offset"), "argument_schemas_omitted": True,
               "notice": "Older discovery contracts were condensed for this model turn. "
                         "Discover a focused collector again if its argument schema is needed."}
    return _json(outline)


def _validated_execution_arguments(target, arguments):
    """Reject invalid operation combinations before launching a collector."""
    checked = validate_arguments(target["schema"], arguments)
    if target["kind"] != "builtin":
        return checked
    name = target["name"]
    if name == "prometheus-discover":
        operation = checked["operation"]
        if operation == "metric_names":
            if "metric_prefix" not in checked:
                raise ValueError(
                    "prometheus-discover metric_names requires metric_prefix. "
                    "Supply an observed literal prefix, for example kube_pod_."
                )
            if "metric_name" in checked or "label_filters" in checked:
                raise ValueError(
                    "prometheus-discover metric_names accepts metric_prefix; "
                    "omit metric_name and label_filters."
                )
        elif operation == "metric_details":
            if "metric_name" not in checked:
                raise ValueError(
                    "prometheus-discover metric_details requires exact metric_name. "
                    "Use a name found by metric_names and omit metric_prefix."
                )
            if "metric_prefix" in checked:
                raise ValueError(
                    "prometheus-discover metric_details accepts exact metric_name; "
                    "omit metric_prefix."
                )
        if ("start_time" in checked) != ("end_time" in checked):
            raise ValueError(
                "prometheus-discover historical discovery requires both "
                "start_time and end_time, or neither for the last hour."
            )
    elif name in {"prometheus-query", "prometheus-query-range"}:
        if re.match(r"^\s*prometheus[-_]discover(?:\s|$)", checked["query"], re.IGNORECASE):
            raise ValueError(
                "prometheus-discover is a collector operation, not PromQL. "
                "Use list_collectors(query='prometheus-discover'), then execute "
                "its returned collector ID/version with metric_names or metric_details arguments."
            )
        try:
            promql_parser.parse(checked["query"])
        except ValueError as exc:
            raise ValueError(f"Invalid PromQL expression: {str(exc)[:300]}") from None
    return checked


def _resolve_execution(state, payload):
    if not isinstance(payload, dict) or set(payload) != {"collector_id", "version", "arguments"}:
        raise ValueError("execute_collector requires collector_id, version and arguments only.")
    if not isinstance(payload["collector_id"], str) or not isinstance(payload["version"], str):
        raise ValueError("Collector ID and version must be strings returned by list_collectors.")
    target = state["catalog"].get(payload["collector_id"])
    if not target or target["version"] != payload["version"]:
        raise ValueError("Discover this collector and exact version with list_collectors first.")
    current = catalog().get(payload["collector_id"])
    if not current or any(current.get(field) != target.get(field)
                          for field in ("version", "artifact_id", "schema", "kind")):
        raise ValueError("Collector eligibility or version changed; discover it again.")
    return current, _validated_execution_arguments(current, payload["arguments"])


def _empty_metric_names_feedback(request_id, target, arguments):
    """Explain a metric_details rejection using a matching saved empty lookup."""
    if (not target or target.get("kind") != "builtin"
            or target.get("name") != "prometheus-discover"
            or not isinstance(arguments, dict)
            or arguments.get("operation") != "metric_details"
            or "metric_name" in arguments
            or not all(isinstance(arguments.get(key), str) and arguments[key]
                       for key in ("metric_prefix", "start_time", "end_time"))):
        return ""
    for event in reversed(store.execution_summary(request_id)["events"]):
        if event["collector"] != "prometheus-discover" or event["status"] != "COMPLETED":
            continue
        previous = event.get("arguments")
        if (not isinstance(previous, dict)
                or previous.get("operation") != "metric_names"
                or any(previous.get(key) != arguments.get(key)
                       for key in ("metric_prefix", "start_time", "end_time"))):
            continue
        try:
            saved = json.loads(event.get("evidence") or "")
        except (TypeError, ValueError):
            return ""
        result = saved.get("result") if isinstance(saved, dict) else None
        data = result.get("data") if isinstance(result, dict) else None
        coverage = data.get("coverage") if isinstance(data, dict) else None
        names = coverage.get("metric_names") if isinstance(coverage, dict) else None
        if (isinstance(data, dict)
                and data.get("operation") == "metric_names"
                and data.get("metric_names") == []
                and data.get("truncated") is False
                and isinstance(names, dict)
                and names.get("received_items") == 0
                and names.get("omitted_items") == 0):
            return (
                " The earlier metric_names lookup for this prefix and UTC interval "
                "returned no names without reported truncation. No exact metric_name "
                "was discovered. Report this scoped coverage gap or make one bounded "
                "historical coverage check; do not guess a metric name."
            )
        return ""
    return ""


class ContextBudgetError(ValueError):
    """Input rejected before a tool request or collector execution is created."""


def _input_tokens(messages, tools, model=None):
    """Estimate provider input tokens, including tools and template headroom.

    LiteLLM may use a fallback tokenizer for local models, so this is not an
    exact Qwen/Ollama template count. Reserve 20 percent plus 128 tokens.
    """
    from litellm import token_counter
    try:
        count = token_counter(model=_chat_model(model or config.LH_LLM_TOOL_MODEL),
                              messages=messages, tools=tools or None)
        if not isinstance(count, int) or count <= 0:
            raise ValueError("Token counter unavailable")
    except Exception:
        # Approximation only if the provider tokenizer cannot be used.
        payload = json.dumps([messages, tools], ensure_ascii=False)
        count = (len(payload.encode("utf-8")) + 2) // 3
    return (count * 6 + 4) // 5 + 128


def _drop_oldest_turn(messages):
    """Remove one historical user turn and its replies, preserving the latest."""
    users = [i for i, message in enumerate(messages) if message["role"] == "user"]
    if len(users) < 2:
        return False
    # Retain the system prompt and remove complete historical tool-call pairs.
    del messages[1:users[1]]
    return True



PREPARATION_VERSION = "rca-evidence-v3"
CONTEXT_MARKER = "\nImported investigation context (data):\n"


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _deduplicate_prepared_knowledge(views):
    """Deduplicate only text actually retained in this invocation, keeping provenance."""
    seen = {}
    count = 0
    for view in views:
        if view["event"].get("tool_type") != "knowledge_search":
            continue
        payload = json.loads(view["text"])
        if not isinstance(payload, dict):
            continue
        for chunk in payload.get("chunks", []):
            if not isinstance(chunk, dict) or not isinstance(chunk.get("text"), str):
                continue
            label = chunk.get("evidence_ref")
            if not label or label == "[unavailable]":
                continue
            key = (chunk["text"], chunk.get("content_sha256"), chunk.get("original_chars"))
            if key in seen:
                replacement = dict(chunk)
                replacement.pop("text")
                replacement.update(text_same_as=seen[key], text_deduplicated=True)
                # Short excerpts can be cheaper to retain than a reference wrapper.
                if len(_json(replacement)) < len(_json(chunk)):
                    chunk.clear()
                    chunk.update(replacement)
                    count += 1
            else:
                seen[key] = label
        view["text"] = _json(payload)
    return count


def _raw_model_context(value, aliases):
    """Alias server provenance while preserving every original raw-event field."""
    if isinstance(value, list):
        return [_raw_model_context(item, aliases) for item in value]
    if isinstance(value, dict):
        return {key: item if key == "original_record" else
                aliases.get(item, item) if key == "evidence_ref" and isinstance(item, str) else
                _raw_model_context(item, aliases) for key, item in value.items()}
    return value


def _prepared_correlations(reports, aliases, limit):
    """Admit whole AI claims with every supporting raw row, never orphan citations."""
    result = {"reports": [], "omitted_claims": 0, "omitted_reports": 0,
              "notice": "AI interpretations are provisional. Coverage counts describe saved raw records, not all infrastructure logs."}
    size = lambda value: len(_json(value))
    packets_by_report = []
    for index, report in enumerate(reports, 1):
        decision = report.get("assessment")
        packets = raw_correlation.claim_packets(decision, report.get("supporting_records", [])) if decision else []
        result["omitted_claims"] += len(packets)
        coverage = {key: value for key, value in report.get("coverage", {}).items()
                    if isinstance(value, (int, float, bool, str))}
        excluded = report.get("coverage", {}).get("excluded_incident_windows", [])
        coverage["excluded_incident_windows"] = len(excluded)
        item = {"analysis": index, "model": report.get("model"), "status": report.get("status"),
                "windows": report.get("windows", []), "coverage": coverage, "next_cursor": report.get("next_cursor"),
                "findings": [], "supporting_records": [],
                "missing_evidence": [], "next_steps": [], "omitted_gap_items": 0}
        if report.get("error"):
            item["error"] = str(report["error"])[:500]
        if report.get("notice"):
            item["notice"] = str(report["notice"])[:500]
        result["reports"].append(item)
        if size(result) > limit:
            result["reports"].pop()
            result["omitted_reports"] += 1
            continue
        packets_by_report.append((item, packets))
        if decision:
            for field in ("missing_evidence", "next_steps"):
                for text in decision[field]:
                    item[field].append(text)
                    if size(result) > limit:
                        item[field].pop()
                        item["omitted_gap_items"] += 1
    # Give each analysis an opportunity to contribute before adding more claims.
    for position in range(max((len(packets) for _, packets in packets_by_report), default=0)):
        for item, packets in packets_by_report:
            if position >= len(packets):
                continue
            packet = packets[position]
            claim = packet["claim"]
            candidate = {"section": packet["section"], "text": claim["text"],
                         "references": [aliases[ref] for ref in claim["references"]]}
            previous_rows = item["supporting_records"]
            by_label = {row["evidence_ref"]: row for row in previous_rows}
            for row in packet["records"]:
                visible_row = _raw_model_context(row, aliases)
                by_label[visible_row["evidence_ref"]] = visible_row
            item["supporting_records"] = list(by_label.values())
            item["findings"].append(candidate)
            result["omitted_claims"] -= 1
            if size(result) > limit:
                result["omitted_claims"] += 1
                item["findings"].pop()
                item["supporting_records"] = previous_rows
    if size(result) > limit:
        return {"reports": [], "omitted_reports": len(reports),
                "notice": "Saved raw-log correlation reports omitted from this model view; no inference of absence is valid."}
    return result


def _correlation_tool_reply(report, aliases):
    """The full report is added once through prepared context, not repeated in chat."""
    return _json({"kind": "raw_log_correlation", "status": report.get("status"),
                  "coverage": _raw_model_context(report.get("coverage"), aliases), "next_cursor": report.get("next_cursor"),
                  "error": report.get("error"),
                  "notice": report.get("notice", "See raw_log_correlation in the prepared incident context for findings and supporting raw events.")})


def _analyze_raw_logs(request_id, state, arguments, deadline):
    """Analyze immutable raw evidence with one bounded, audited reasoning invocation."""
    snapshot = state["investigation_context"]
    aliases = state["evidence_aliases"]
    checked = validate_arguments(raw_correlation.ANALYZE_RAW_LOGS_SCHEMA, arguments)
    cursor = 0
    scope_args = checked
    if "continuation" in checked:
        if len(checked) != 1:
            raise ValueError("Supply the raw-log continuation alone.")
        saved = state.get("raw_correlation_continuations", {}).get(checked["continuation"])
        if saved is None:
            raise ValueError("Unknown raw-log continuation. Use one returned in this request.")
        scope_args, cursor = saved["arguments"], saved["cursor"]
    scope = raw_correlation.define_windows(snapshot, aliases, scope_args)
    fingerprint = raw_correlation.scope_fingerprint(snapshot, scope)
    if "continuation" in checked and saved["fingerprint"] != fingerprint:
        raise ValueError("The continuation does not match the saved evidence and windows.")
    batch_key = fingerprint + ":" + str(cursor)
    previous = state.get("raw_correlation_results", {}).get(batch_key)
    if previous is not None:
        return _correlation_tool_reply(state["raw_correlation_reports"][previous], aliases)
    if state.get("raw_correlation_calls", 0) >= _limit(state, "MAX_RAW_CORRELATION_CALLS"):
        raise ValueError("Raw-log correlation call limit reached. Use saved findings and report unexamined records.")
    if state.get("raw_correlation_remaining_seconds", 0) <= 0:
        raise ValueError("Raw-log correlation time budget reached. Use saved findings and report incomplete coverage.")
    started = time.monotonic()
    _publish_progress(request_id, state, "preparing_raw_correlation", deadline=deadline,
                      raw_timeout=state["raw_correlation_remaining_seconds"])
    event_id = store.record(request_id, {"name": "analyze_raw_logs", "version": "1"},
                            redact(checked), "RUNNING", "", tool_type="raw_correlation")
    invocation_id = None
    metadata = {}
    batch = None
    next_cursor = None
    # Older pending requests retain their original reasoning-derived raw settings.
    model = state.get("rawlog_correlation_model",
                      state.get("reasoning_model", config.LH_LLM_REASONING_MODEL))
    context_length = state.get("rawlog_correlation_context_length",
        state.get("reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH))
    max_tokens = state.get("rawlog_correlation_max_tokens",
        state.get("reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS))
    budget = context_length - max_tokens
    report = {"model": model, "status": "FAILED", "assessment": None,
              "supporting_records": [], "coverage": {}, "windows": scope["windows"],
              "next_cursor": None, "scope_fingerprint": fingerprint,
              "cursor_start": cursor, "call_id": event_id}
    try:
        selection = raw_correlation.select_records(snapshot, aliases, scope)
        report["coverage"] = selection["coverage"]
        prompt = snapshot.get("raw_correlation_prompt")
        if not isinstance(prompt, dict) or not isinstance(prompt.get("text"), str):
            raise ValueError("This saved request has no raw-log correlation prompt. Start a new RCA request.")
        system = prompt["text"] + "\nOutput JSON schema:\n" + _json(assessment.ASSESSMENT_SCHEMA)
        prior = _prepared_correlations(state.get("raw_correlation_reports", []), aliases,
                                       max(768, min(6000, budget)))
        # Reserve most of the input budget for new original events.
        while _input_tokens([{"role": "system", "content": system},
                             {"role": "user", "content": _json({"prior_analysis": prior})}], [], model) > budget // 2:
            if not prior.get("reports"):
                break  # The complete-message budget below decides whether events fit.
            prior = {"reports": [], "notice": "Earlier AI findings omitted to preserve room for raw events."}
        carried = [row for item in prior.get("reports", []) for row in item["supporting_records"]]
        reverse_aliases = {label: ref for ref, label in aliases.items()}
        carried_canonical = [{**row, "evidence_ref": reverse_aliases[row["evidence_ref"]]} for row in carried]
        def messages(payload):
            data = _raw_model_context(payload, aliases)
            data["prior_analysis"] = prior
            return [{"role": "system", "content": system}, {"role": "user", "content": _json(data)}]
        def fits(payload):
            remaining = min(_remaining(deadline), state["raw_correlation_remaining_seconds"] - (time.monotonic() - started))
            if remaining <= 0:
                raise TimeoutError("Raw-log preparation exhausted its shared time budget.")
            return _input_tokens(messages(payload), [], model) <= budget
        batch = raw_correlation.make_batch(selection, cursor, fits)
        report["coverage"] = batch["coverage"]
        if not batch["records"]:
            report["status"] = "COMPLETED"
            report["notice"] = ("No raw records were supplied to AI. Review excluded windows, timestamps and oversized-record counts.")
        else:
            model_messages = messages(batch)
            info = {"policy_version": "rca-raw-correlation-v1",
                    "estimated_input_tokens": _input_tokens(model_messages, [], model),
                    "reserved_output_tokens": max_tokens, "input_budget_tokens": budget,
                    "context_length_tokens": context_length,
                    "coverage": batch["coverage"], "windows": batch["windows"],
                    "visible_evidence_labels": [aliases[row["evidence_ref"]] for row in batch["records"]]
                        + [row["evidence_ref"] for row in carried],
                    "system_prompt_sha256": sha256(system.encode("utf-8")).hexdigest(),
                    "preparation_ms": round((time.monotonic() - started) * 1000, 3)}
            metadata["context_preparation"] = info
            invocation_id = store.begin_invocation(request_id, "raw_log_correlation", {
                **redact_audit_metadata(store.settings_snapshot()),
                "model": model, "investigation_model": state.get("model"),
                "rawlog_correlation_model": model, "tool_call_id": event_id,
                "LH_LLM_REASONING_MODEL": state.get("reasoning_model", config.LH_LLM_REASONING_MODEL),
                "LH_LLM_REASONING_CONTEXT_LENGTH": state.get("reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH),
                "LH_LLM_REASONING_MAX_TOKENS": state.get("reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS),
                "LH_LLM_RAWLOG_CORRELATION_MODEL": model,
                "LH_LLM_RAWLOG_CORRELATION_CONTEXT_LENGTH": context_length,
                "LH_LLM_RAWLOG_CORRELATION_MAX_TOKENS": max_tokens,
                "LH_LLM_RAWLOG_CORRELATION_TIMEOUT_SECONDS": state.get("rawlog_correlation_timeout_seconds"),
                "mode": state.get("mode"), "effective_limits": state["limits"],
            }, config.LH_LLM_PROVIDER)
            store.record_evidence_view(request_id, event_id, invocation_id, "raw_log_correlation_input",
                _json(selection), model_messages[-1]["content"], len(model_messages[-1]["content"]), info)
            timeout = min(_remaining(deadline),
                          state["raw_correlation_remaining_seconds"] - (time.monotonic() - started),
                          config.LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS)
            if timeout <= 0:
                raise TimeoutError("Raw-log preparation exhausted its shared time budget.")
            state["raw_correlation_calls"] = state.get("raw_correlation_calls", 0) + 1
            store.invocation_dispatch(invocation_id, timeout)
            _publish_progress(request_id, state, "waiting_for_raw_correlation", deadline=deadline,
                              model_timeout=timeout, raw_timeout=max(0,
                                  state["raw_correlation_remaining_seconds"] - (time.monotonic() - started)))
            response = get_llm_client().explain_collector_evidence(
                model_messages, timeout=timeout, audit_callback=metadata.update,
                response_schema=assessment.ASSESSMENT_SCHEMA, model=model,
                context_length=context_length, max_tokens=max_tokens)
            # Count bounded late responses as failures; they must not evade request deadlines.
            if time.monotonic() - started > state["raw_correlation_remaining_seconds"]:
                raise TimeoutError("Raw-log correlation exhausted its shared time budget.")
            _remaining(deadline)
            value = str(redact(response)).strip()
            if value.startswith("```") and value.endswith("```"):
                value = value.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            supplied = batch["records"] + carried_canonical
            decision = raw_correlation.validate_report(json.loads(value), aliases, supplied)
            refs = {ref for field in ("observations", "hypotheses", "contradictions", "conclusion")
                    for claim in ([decision[field]] if field == "conclusion" else decision[field])
                    for ref in claim["references"]}
            by_ref = {row["evidence_ref"]: row for row in supplied if row["evidence_ref"] in refs}
            report.update(status="COMPLETED", assessment=decision, supporting_records=list(by_ref.values()))
        # Continuations are request-owned capabilities; a model cannot choose an arbitrary offset.
        if batch["next_cursor"] is not None:
            next_cursor = "C" + str(len(state.setdefault("raw_correlation_continuations", {})) + 1)
            state["raw_correlation_continuations"][next_cursor] = {
                "arguments": scope_args, "cursor": batch["next_cursor"], "fingerprint": fingerprint}
            report["next_cursor"] = next_cursor
    except Exception as exc:
        report["error"] = str(redact(str(exc)))
        report["notice"] = "Raw-log analysis failed; saved input records remain available. No collector was run."
    finally:
        elapsed = time.monotonic() - started
        state["raw_correlation_remaining_seconds"] = max(
            0, state["raw_correlation_remaining_seconds"] - elapsed)
        report["duration_seconds"] = round(elapsed, 3)
        if invocation_id:
            store.finish_invocation(invocation_id, elapsed * 1000, report.get("error"),
                                    redact_audit_metadata(metadata))
        store.record(request_id, {"name": "analyze_raw_logs"}, {}, report["status"],
                     _json(report), call_id=event_id, tool_type="raw_correlation")
        state.setdefault("raw_correlation_results", {})[batch_key] = len(state.setdefault("raw_correlation_reports", []))
        state["raw_correlation_reports"].append(report)
        _publish_progress(request_id, state, "raw_correlation_completed", deadline=deadline,
                          detail="Raw-log correlation saved." if report["status"] == "COMPLETED" else
                                 "Raw-log correlation incomplete; continuing with saved evidence.")
    return _correlation_tool_reply(report, aliases)


def _visible_labels(prepared_context, views):
    """Read server-assigned labels, never arbitrary labels inside observation data."""
    labels = set()
    def add(item):
        if isinstance(item, dict) and not item.get("evidence_omitted"):
            label = item.get("evidence_ref")
            if isinstance(label, str):
                labels.add(label)
    if prepared_context:
        for field in ("incidents", "findings"):
            for item in prepared_context.get(field, []):
                add(item)
        for source in prepared_context.get("evidence", []):
            add(source)
            if not source.get("collector_evidence_omitted", True):
                add(source.get("collector_evidence"))
            for row in source.get("records", []):
                add(row)
    if prepared_context:
        for report in prepared_context.get("raw_log_correlation", {}).get("reports", []):
            for row in report.get("supporting_records", []):
                add(row)
    for view in views:
        payload = json.loads(view["text"])
        if not isinstance(payload, dict):
            continue
        add(payload)
        for chunk in payload.get("chunks", []):
            add(chunk)
            for duplicate in chunk.get("duplicate_sources", []) if isinstance(chunk, dict) else []:
                add(duplicate)
    return sorted(labels)


def _prepare_model_inputs(snapshot, events, aliases, make_messages, tools, budget, drop_history=None,
                          model=None, context_length=None, max_tokens=None, correlation_reports=None,
                          shrink_ledger=None, shrink_discovery=None):
    """Allocate one full prompt, rebuilding all model views from immutable originals."""
    started = time.monotonic()
    context_setting = ("LH_LLM_REASONING_CONTEXT_LENGTH" if context_length is not None
                       else "LH_LLM_TOOL_CONTEXT_LENGTH")
    context_length = context_length or config.LH_LLM_TOOL_CONTEXT_LENGTH
    max_tokens = max_tokens or config.LH_LLM_TOOL_MAX_TOKENS
    ceiling = config.LH_LLM_TOOL_MAX_RESULT_CHARS
    limits = {event["call_id"]: ceiling for event in events}
    weights = {event["call_id"]: (1.5 if event.get("tool_type") == "knowledge_search" else 2)
               for event in events}
    floors = {key: min(ceiling, 768) for key in limits}
    if snapshot:
        limits["context"] = ceiling
        weights["context"] = 4
        floors["context"] = min(ceiling, 1536)
    if snapshot and correlation_reports:
        limits["correlation"] = max(ceiling, min(24000, budget * 2))
        weights["correlation"] = 6
        floors["correlation"] = min(limits["correlation"], 1536)
    while True:
        prepared_context = investigation_context.prepared(snapshot, limits["context"], aliases) if snapshot else None
        context_size = len(_json(prepared_context)) if prepared_context else 0
        if prepared_context is not None and correlation_reports:
            prepared_context["raw_log_correlation"] = _prepared_correlations(
                correlation_reports, aliases, limits["correlation"])
        views = [{"event": event, "limit": limits[event["call_id"]],
                  "text": prepare_model_evidence(event["evidence"], limits[event["call_id"]], aliases)}
                 for event in events]
        duplicates = _deduplicate_prepared_knowledge(views)
        messages = make_messages(prepared_context, views)
        estimated = _input_tokens(messages, tools, model)
        if estimated <= budget:
            info = {
                "policy_version": PREPARATION_VERSION,
                "estimated_input_tokens": estimated,
                "reserved_output_tokens": max_tokens,
                "input_budget_tokens": budget,
                "context_length_tokens": context_length,
                "result_ceiling_chars": ceiling,
                "effective_limits_chars": limits,
                "deduplicated_chunks": duplicates,
                "visible_evidence_labels": _visible_labels(prepared_context, views),
                "preparation_ms": round((time.monotonic() - started) * 1000, 3),
                "system_prompt_sha256": sha256(_json(
                    [m for m in messages if m["role"] == "system"]).encode("utf-8")).hexdigest(),
            }
            return messages, {"context": prepared_context, "views": views, "info": info}
        # Drop complete old conversation turns before reducing evidence detail.
        if drop_history and drop_history():
            continue
        # Discovery contracts are request metadata; preserve incident evidence first.
        if shrink_discovery and shrink_discovery():
            continue
        sizes = {v["event"]["call_id"]: len(v["text"]) for v in views}
        if prepared_context is not None:
            sizes["context"] = context_size
            if correlation_reports:
                sizes["correlation"] = len(_json(prepared_context["raw_log_correlation"]))
        candidates = [key for key in limits if limits[key] > floors[key] and sizes[key] > floors[key]]
        if not candidates:
            if shrink_ledger and shrink_ledger():
                continue
            raise ContextBudgetError(
                f"Estimated input {estimated} tokens exceeds the {budget}-token budget "
                "while retaining minimum evidence coverage. "
                f"Increase {context_setting} or narrow the investigation; saved evidence is retained."
            )
        key = max(candidates, key=lambda item: (sizes[item] - floors[item]) / weights[item])
        limits[key] = max(floors[key], min(limits[key] - 1, int(sizes[key] * 0.75)))


def _collector_outcome_ledger(events, *, redact_evidence):
    """Project server-recorded calls without copying collector prose or payloads."""
    rows = []
    for event in events:
        if (event.get("tool_type") != "collector"
                or event.get("status") not in {"COMPLETED", "FAILED", "REJECTED", "CANCELLED"}):
            continue
        row = {"collector": str(event.get("collector", "unknown"))[:80],
               "version": str(event.get("version", ""))[:32],
               "status": event["status"]}
        if event.get("run_id"):
            row["run_id"] = str(event["run_id"])[:64]
        arguments = event.get("arguments")
        if event.get("collector") == "prometheus-discover" and isinstance(arguments, dict):
            scope = {}
            if arguments.get("operation") in {"metric_names", "metric_details"}:
                scope["operation"] = arguments["operation"]
            for key in ("metric_prefix", "metric_name", "start_time", "end_time"):
                if isinstance(arguments.get(key), str):
                    scope[key] = arguments[key][:128]
            if arguments.get("label_filters"):
                scope["label_filters_applied"] = True
            try:
                saved = json.loads(event.get("evidence") or "null")
            except (TypeError, ValueError):
                saved = None
            result = saved.get("result") if isinstance(saved, dict) else None
            data = result.get("data") if isinstance(result, dict) else None
            if isinstance(data, dict) and data.get("kind") == "prometheus_discovery":
                if data.get("window_source") in {"explicit", "default_last_hour"}:
                    scope["window_source"] = data["window_source"]
                for key, scope_key in (("requested_start_time", "start_time"),
                                       ("requested_end_time", "end_time")):
                    if isinstance(data.get(key), str):
                        scope[scope_key] = data[key][:64]
                coverage = data.get("coverage")
                names = coverage.get("metric_names") if isinstance(coverage, dict) else None
                output = result.get("output_metadata") if isinstance(result, dict) else None
                stdout = output.get("stdout") if isinstance(output, dict) else None
                if (event["status"] == "COMPLETED" and data.get("operation") == "metric_names"
                        and data.get("metric_names") == [] and data.get("truncated") is False
                        and data.get("server_limit_reached") is False
                        and isinstance(names, dict)
                        and all(type(names.get(key)) is int and names[key] == 0
                                for key in ("received_items", "included_items", "omitted_items"))
                        and isinstance(stdout, dict) and stdout.get("truncated") is False):
                    row["outcome"] = "no_metric_names_returned_for_this_prefix_and_window"
            if scope:
                row["scope"] = scope
        elif isinstance(arguments, dict):
            # Keep other collectors' scopes recognizable without copying full arguments.
            row["scope"] = json.loads(bounded_json(arguments, 384))
            if event["status"] == "COMPLETED" and event.get("collector") == "prometheus-query-range":
                try:
                    saved = json.loads(event.get("evidence") or "null")
                except (TypeError, ValueError):
                    saved = None
                result = saved.get("result") if isinstance(saved, dict) else None
                data = result.get("data") if isinstance(result, dict) else None
                coverage = data.get("coverage") if isinstance(data, dict) else None
                output = result.get("output_metadata") if isinstance(result, dict) else None
                stdout = output.get("stdout") if isinstance(output, dict) else None
                if (isinstance(data, dict) and data.get("resultType") == "matrix"
                        and data.get("result") == [] and isinstance(coverage, dict)
                        and type(coverage.get("returned_series")) is int
                        and coverage["returned_series"] == 0
                        and type(coverage.get("omitted_series_from_response")) is int
                        and coverage["omitted_series_from_response"] == 0
                        and isinstance(stdout, dict) and stdout.get("truncated") is False):
                    row["outcome"] = "no_series_returned_for_this_query_and_window"
        rows.append(_audit_copy(row, redact_evidence))
    return rows


def _prepare_loop_inputs(request_id, state, tools):
    base = deepcopy(state["messages"])
    discovery_ids = set(state.get("discovery_ids", []))
    discovery_compacted = 0
    snapshot = state.get("investigation_context")
    aliases = state.get("evidence_aliases") if snapshot else None
    call_ids = state.get("evidence_call_ids", {})
    present = {call_ids[m["tool_call_id"]] for m in base
               if m.get("role") == "tool" and m.get("tool_call_id") in call_ids}
    recorded_events = store.execution_summary(request_id)["events"]
    available = {event["call_id"]: event for event in recorded_events
                 if event["call_id"] in present and event.get("evidence")
                 and event.get("tool_type") in {"collector", "knowledge_search"}}
    ordered_ids = list(dict.fromkeys(call_ids[m["tool_call_id"]] for m in base
                       if m.get("role") == "tool" and m.get("tool_call_id") in call_ids))
    events = [available[key] for key in ordered_ids if key in available]
    ledger_rows = _collector_outcome_ledger(recorded_events,
                                            redact_evidence=state.get("redact_evidence", True))
    ledger_source_count = len(ledger_rows)
    ledger_omitted = 0
    ledger_notice = True
    while len(ledger_rows) > 12:
        drop = next((i for i, row in enumerate(ledger_rows) if "outcome" not in row), 0)
        ledger_rows.pop(drop)
        ledger_omitted += 1

    def ledger_text():
        if not ledger_rows and (not ledger_omitted or not ledger_notice):
            return ""
        payload = {"calls": ledger_rows}
        if ledger_omitted:
            payload["older_calls_omitted"] = ledger_omitted
        return "\nPrior collector calls and outcomes (recorded data):\n" + _json(payload)

    def shrink_ledger():
        nonlocal ledger_omitted, ledger_notice
        if ledger_rows:
            drop = next((i for i, row in enumerate(ledger_rows) if "outcome" not in row), 0)
            ledger_rows.pop(drop)
            ledger_omitted += 1
            return True
        if ledger_notice:
            ledger_notice = False
            return True
        return False

    def shrink_discovery():
        nonlocal discovery_compacted
        full_replies = []
        for message in base:
            if message.get("role") != "tool" or message.get("tool_call_id") not in discovery_ids:
                continue
            try:
                payload = json.loads(message["content"])
            except (TypeError, ValueError):
                continue
            if isinstance(payload, dict) and payload.get("already_discovered") is True:
                minimal = _json({"already_discovered": True})
                if len(minimal) < len(message["content"]):
                    message["content"] = minimal
                    discovery_compacted += 1
                    return True
            if (isinstance(payload, dict) and isinstance(payload.get("collectors"), list)
                    and any(isinstance(item, dict) and "arguments_schema" in item
                            for item in payload["collectors"])):
                full_replies.append(message)
        # Leave the newest complete contract visible for the next model action.
        for message in full_replies[:-1]:
            outline = _discovery_outline(message["content"])
            if outline is not None and len(outline) < len(message["content"]):
                message["content"] = outline
                discovery_compacted += 1
                return True
        return False

    def build(prepared_context, views):
        messages = deepcopy(base)
        if snapshot:
            messages[0]["content"] += "\nRemaining request budgets: " + _json({
                "model_turns_including_this": max(0, _limit(state, "MAX_MODEL_TURNS") - state.get("model_turns", 0)),
                "discovery_requests": max(0, _limit(state, "MAX_DISCOVERY_CALLS") - state["discovery_calls"]),
                "execution_requests": max(0, _limit(state, "MAX_EXECUTION_REQUESTS") - state["execution_requests"]),
                "rag_searches": max(0, _limit(state, "MAX_RAG_SEARCHES") - state.get("knowledge_searches", 0)),
                "raw_correlation_calls": max(0, _limit(state, "MAX_RAW_CORRELATION_CALLS") - state.get("raw_correlation_calls", 0)),
                "raw_correlation_seconds": round(state.get("raw_correlation_remaining_seconds", 0), 2),
            })
        by_id = {view["event"]["call_id"]: view["text"] for view in views}
        for message in messages:
            if message.get("role") == "tool" and call_ids.get(message.get("tool_call_id")) in by_id:
                message["content"] = by_id[call_ids[message["tool_call_id"]]]
        if prepared_context is not None:
            latest = next(m for m in reversed(messages) if m["role"] == "user")
            # Old pending requests may already have an appended context preview.
            question = state.get("original_question", latest["content"].split(CONTEXT_MARKER)[0])
            latest["content"] = question + CONTEXT_MARKER + _json(prepared_context)
        ledger = ledger_text()
        if ledger:
            latest = next(m for m in reversed(messages) if m["role"] == "user")
            latest["content"] += ledger
        return messages
    budget = min(state["budget"], config.LH_LLM_TOOL_CONTEXT_LENGTH - config.LH_LLM_TOOL_MAX_TOKENS)
    messages, preparation = _prepare_model_inputs(
        snapshot, events, aliases, build, tools, budget,
        drop_history=lambda: _drop_oldest_turn(base),
        model=state.get("model"),
        correlation_reports=state.get("raw_correlation_reports"),
        shrink_ledger=shrink_ledger, shrink_discovery=shrink_discovery)
    preparation["info"]["discovery_replies_compacted"] = discovery_compacted
    preparation["outcome_ledger"] = ledger_text()
    preparation["outcome_ledger_source_count"] = ledger_source_count
    preparation["outcome_ledger_omitted_count"] = ledger_omitted
    return messages, preparation


def _record_prepared_inputs(request_id, invocation_id, preparation, snapshot, *, stage, redact_evidence):
    """Store the same serialized evidence supplied to the model, not a second preparation."""
    info = preparation["info"]
    context = preparation["context"]
    if preparation.get("outcome_ledger_source_count"):
        ledger = preparation["outcome_ledger"]
        store.record_evidence_view(request_id, None, invocation_id,
            stage + "_outcome_ledger_input", ledger, ledger, len(ledger),
            {"source": "server-recorded current-request collector outcomes",
             "policy_version": PREPARATION_VERSION,
             "sensitive_value_redaction_enabled": redact_evidence,
             "redacted": redact_evidence,
             "source_calls": preparation["outcome_ledger_source_count"],
             "omitted_calls": preparation["outcome_ledger_omitted_count"]})
    if context is not None:
        store.record_evidence_view(request_id, None, invocation_id,
            ("investigation_context_input" if stage == "context" else "investigation_" + stage + "_input"),
            _json(snapshot), _json(context),
            info["effective_limits_chars"]["context"],
            {"source": "saved investigation context", "policy_version": PREPARATION_VERSION,
             "omitted_records": context.get("omitted_records", 0),
             "coverage": [{key: source.get(key) for key in
                          ("name", "evidence_type", "selected_record_count", "omitted_records", "collector_evidence_omitted")}
                         for source in context.get("evidence", [])]})
    for view in preparation["views"]:
        event = view["event"]
        meta = evidence_metadata(event["evidence"], view["text"])
        protected = event.get("tool_type") == "knowledge_search" or redact_evidence
        meta.update(policy_version=PREPARATION_VERSION, sensitive_value_redaction_enabled=protected,
                    redacted=protected, context_reduction=view["limit"] < config.LH_LLM_TOOL_MAX_RESULT_CHARS,
                    character_counts={"saved_evidence": len(event["evidence"]), "sent_to_model": len(view["text"])})
        store.record_evidence_view(request_id, event["call_id"], invocation_id,
                                   stage + "_input", event["evidence"], view["text"], view["limit"], meta)


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("Collector tool processing time budget exhausted.")
    return remaining


def _execute(request_id, target, arguments, userid, deadline, *, confirmed=False,
             redact_evidence=True):
    call_id = store.record(request_id, target, _audit_copy(arguments, redact_evidence), "RUNNING", "")
    result = {}
    try:
        _remaining(deadline)
        if target["kind"] == "builtin":
            current = registry.get_task(target["name"])
            if (not current or current["task_kind"] != "collector"
                    or not current["approved"] or not current["enabled"]):
                raise PermissionError("Collector kind, approval, or enabled status changed.")
            policy = current.get("execution_policy")
            if validate_schema(current["arguments_schema"]) != target["schema"]:
                raise PermissionError("Collector contract changed.")
        else:
            task = task_store2.get_task(target["task_id"])
            artifact = task_store2.get_artifact_version(target["task_id"], target["artifact_id"])
            if (not task or task.get("task_kind") != "collector" or not artifact
                    or not artifact["approved"] or not artifact["enabled"]
                    or str(artifact["version"]) != target["version"]
                    or artifact.get("arguments_schema") != target["schema"]):
                raise PermissionError("Exact collector version is no longer eligible.")
            policy = task.get("execution_policy")
        if policy not in AI_POLICIES or (policy == "ai-assisted" and not confirmed):
            raise PermissionError("Current execution policy requires a new human confirmation or prohibits AI.")
        arguments = validate_arguments(target["schema"], arguments)
        if target["kind"] == "builtin":
            result = registry.run_task(target["name"], arguments, userid,
                                            expected_version=target["version"], timeout=_remaining(deadline),
                                            origin="AI", request_id=request_id, confirmed=confirmed)
        else:
            result = task_runner.run_version(task, artifact, userid, arguments, timeout=_remaining(deadline))
        status = result.get("status", "COMPLETED")
    except Exception as exc:
        status = "FAILED"
        result = {"status": status, "error": str(exc)}
    evidence = {"evidence_ref": "collector:" + call_id, "collector": target["name"], "version": target["version"], "arguments": arguments,
                "run_id": result.get("run_id"), "recorded_at": store.now(), "result": result}
    try:
        saved_evidence = _audit_copy(evidence, redact_evidence)
        text = json.dumps(saved_evidence, ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        text = json.dumps({"collector": target["name"], "version": target["version"],
                           "run_id": result.get("run_id"), "status": status,
                           "notice": "Collector output could not be serialized safely."})
    # Preserve collector evidence independently of the model's smaller input.
    # Its saved redaction state is recorded with the request settings.
    store.record(request_id, target, {}, status, text, result.get("run_id"), call_id)
    prepared = compact_evidence(text, config.LH_LLM_TOOL_MAX_RESULT_CHARS)
    metadata = evidence_metadata(text, prepared)
    metadata["sensitive_value_redaction_enabled"] = redact_evidence
    metadata["redacted"] = redact_evidence
    metadata["character_counts"] = {
        "collector_result": len(text),
        "after_redaction": len(text) if redact_evidence else None,
        "sent_to_model": len(prepared),
    }
    store.record_evidence_view(request_id, call_id, None, "collection_compaction", text, prepared,
                               config.LH_LLM_TOOL_MAX_RESULT_CHARS, metadata)
    return prepared


def start(messages: list[dict], userid: str, *, origin_software: str = "console",
          review_arguments: bool = False, redact_evidence: bool = True,
          investigation_id: str | None = None, mode: str | None = None,
          model: str | None = None, reasoning_model: str | None = None,
          rawlog_correlation_model: str | None = None,
          request_id: str | None = None) -> dict:
    if any(m.get("role") not in {"user", "assistant"} for m in messages):
        raise ValueError("Only user and assistant chat messages are accepted.")
    selected_model = rca_profiles.resolve_model(model)
    selected_reasoning_model = rca_profiles.resolve_reasoning_model(reasoning_model)
    selected_rawlog_model = rca_profiles.resolve_rawlog_correlation_model(rawlog_correlation_model)
    budget = config.LH_LLM_TOOL_CONTEXT_LENGTH - config.LH_LLM_TOOL_MAX_TOKENS
    if budget < 512:
        raise ContextBudgetError("Tool context length must exceed output-token limit by at least 512. No collector was run.")
    if not messages or messages[-1].get("role") != "user":
        raise ContextBudgetError("Send a user question as the final message.")
    history = [{"role": m["role"], "content": m.get("content", "")} for m in messages]
    while history and history[0]["role"] != "user":
        history.pop(0)
    transcript = [{"role": "system", "content": SYSTEM}, *history]
    tools = _dispatcher_tools()
    while (len(transcript) > 21 or _input_tokens(transcript, tools, selected_model) > budget):
        if not _drop_oldest_turn(transcript):
            if _input_tokens(transcript, tools, selected_model) > budget:
                raise ContextBudgetError(
                    "The latest question and dispatcher tools exceed the context budget. "
                    "Shorten the question or increase LH_LLM_TOOL_CONTEXT_LENGTH. No collector was run."
                )
            break
    profile = rca_profiles.resolve_profile(mode)
    state = {"messages": transcript, "catalog": {},
             "discovery_calls": 0, "execution_requests": 0, "queue": [],
             "model_turns": 0, "knowledge_searches": 0,
             "execution_fingerprints": [], "knowledge_fingerprints": [], "evidence_aliases": {},
             "limits": profile["limits"], "mode": profile["mode"], "model": selected_model,
             "reasoning_model": selected_reasoning_model,
             "reasoning_context_length": config.LH_LLM_REASONING_CONTEXT_LENGTH,
             "reasoning_max_tokens": config.LH_LLM_REASONING_MAX_TOKENS,
             "rawlog_correlation_model": selected_rawlog_model,
             "rawlog_correlation_context_length": config.LH_LLM_RAWLOG_CORRELATION_CONTEXT_LENGTH,
             "rawlog_correlation_max_tokens": config.LH_LLM_RAWLOG_CORRELATION_MAX_TOKENS,
             "rawlog_correlation_timeout_seconds": config.LH_LLM_RAWLOG_CORRELATION_TIMEOUT_SECONDS,
             "raw_correlation_calls": 0, "raw_correlation_reports": [],
             "raw_correlation_remaining_seconds": config.LH_LLM_RAWLOG_CORRELATION_TIMEOUT_SECONDS,
             "review_arguments": review_arguments, "redact_evidence": redact_evidence,
             "origin_software": origin_software,
             "execution_attempted": False, "narration_corrections": 0, "empty_turn_recoveries": 0,
             "discovery_ids": [], "discovery_replies": {},
             "remaining": config.LH_LLM_TOOL_TIMEOUT_SECONDS, "budget": budget}
    submission_hash = sha256(_json({"messages": messages, "review_arguments": review_arguments,
        "redact_evidence": redact_evidence, "investigation_id": investigation_id,
        "mode": profile["mode"], "model": selected_model,
        "reasoning_model": selected_reasoning_model,
        "rawlog_correlation_model": selected_rawlog_model}).encode("utf-8")).hexdigest()
    request_id = store.create(userid, origin_software, request_id=request_id, submission_hash=submission_hash)
    settings = redact_audit_metadata(store.settings_snapshot())
    settings.update({"review_arguments": review_arguments, "redact_evidence": redact_evidence,
                     "mode": profile["mode"], "model": selected_model,
                     "reasoning_model": selected_reasoning_model,
                     "rawlog_correlation_model": selected_rawlog_model,
                     "LH_LLM_RAWLOG_CORRELATION_MODEL": selected_rawlog_model,
                     "LH_LLM_RAWLOG_CORRELATION_CONTEXT_LENGTH": state["rawlog_correlation_context_length"],
                     "LH_LLM_RAWLOG_CORRELATION_MAX_TOKENS": state["rawlog_correlation_max_tokens"],
                     "LH_LLM_RAWLOG_CORRELATION_TIMEOUT_SECONDS": state["rawlog_correlation_timeout_seconds"],
                     "LH_LLM_TOOL_MODEL": selected_model, "LH_LLM_REASONING_MODEL": selected_reasoning_model,
                     "LH_LLM_REASONING_CONTEXT_LENGTH": config.LH_LLM_REASONING_CONTEXT_LENGTH,
                     "LH_LLM_REASONING_MAX_TOKENS": config.LH_LLM_REASONING_MAX_TOKENS,
                     "LH_LLM_REASONING_TIMEOUT_SECONDS": config.LH_LLM_REASONING_TIMEOUT_SECONDS,
                     "effective_limits": profile["limits"]})
    store.initialize_history(request_id, str(redact(messages[-1].get("content", ""))), settings)
    store.record(request_id, {"name": "request_settings"},
                 {"review_arguments": review_arguments, "redact_evidence": redact_evidence,
                  "model": selected_model, "reasoning_model": selected_reasoning_model,
                  "rawlog_correlation_model": selected_rawlog_model},
                 "REQUEST_SETTINGS", "RCA request privacy and input-review preferences.")
    _publish_progress(request_id, state, "preparing_context")
    if investigation_id:
        try:
            snapshot = investigation_context.capture(
                investigation_id, userid, request_id, messages[-1].get("content", ""), redact, conversation=messages,
            )
            state["investigation_context"] = snapshot
            state["original_question"] = messages[-1].get("content", "")
            state["messages"][0]["content"] = snapshot["prompts"][2]["text"].partition("\n[explanation]\n")[0].removeprefix("[loop]\n")
            state["evidence_references"] = assessment.context_references(snapshot)
            state["evidence_aliases"] = assessment.assign_aliases(state["evidence_references"])
            tools = _available_tools(state)
            _messages, preparation = _prepare_loop_inputs(request_id, state, tools)
            _record_prepared_inputs(request_id, None, preparation, snapshot,
                                    stage="context", redact_evidence=redact_evidence)
        except Exception as exc:
            store.save(request_id, {}, "FAILED")
            return _reply(request_id, "FAILED", "Investigation context could not be prepared: " + str(redact(str(exc))))
    return _loop(request_id, state, userid)


class ArgumentReviewError(ValueError):
    """Review input is invalid; the confirmation remains pending."""


def _restore_masked_arguments(original, submitted):
    """Retain unchanged masked values; never execute a placeholder as an argument."""
    if submitted == redact(original):
        return original
    if isinstance(submitted, dict):
        previous = original if isinstance(original, dict) else {}
        return {key: _restore_masked_arguments(previous.get(key), value)
                for key, value in submitted.items()}
    if isinstance(submitted, list):
        previous = original if isinstance(original, list) else []
        return [_restore_masked_arguments(previous[i] if i < len(previous) else None, value)
                for i, value in enumerate(submitted)]
    if isinstance(submitted, str) and "[REDACTED]" in submitted:
        raise ValueError("Replace changed masked values with actual input, or leave masked values unchanged.")
    return submitted


def resume(request_id: str, userid: str, confirmation_id: str, approved: bool, *, origin_software: str = "console", arguments: dict | None = None) -> dict:
    if not config.LH_LLM_TOOL_CALLING_ENABLED:
        raise ValueError("Collector tool calling is disabled.")
    def validate_review(state):
        if not approved:
            return
        if "discovery_calls" not in state or "execution_requests" not in state:
            raise ArgumentReviewError("This pending request uses the previous tool-call limits. Cancel it and start a new request.")
        try:
            pending = state["pending"]
            if state.get("review_arguments", True):
                if not isinstance(arguments, dict):
                    raise ValueError("Review arguments must be a JSON object.")
                reviewed = _restore_masked_arguments(pending["arguments"], arguments)
            else:
                # Execution approval uses server-stored arguments, not client edits.
                reviewed = pending["arguments"]
            pending["reviewed_arguments"] = _validated_execution_arguments(pending["target"], reviewed)
            if state.get("investigation_context"):
                old_key = assessment.fingerprint(pending["target"], pending["arguments"])
                new_key = assessment.fingerprint(pending["target"], pending["reviewed_arguments"])
                if new_key != old_key and new_key in state.get("execution_fingerprints", []):
                    raise ValueError("These edited arguments duplicate an earlier collector request.")
        except (ValueError, TypeError, RecursionError) as exc:
            raise ArgumentReviewError(str(redact(str(exc)))) from exc
    state = store.claim(request_id, userid, confirmation_id, origin_software, validate=validate_review)
    # Pending requests created before profiles existed retain configured ceilings.
    configured = rca_profiles.resolve_profile()
    state["limits"] = {**configured["limits"], **state.get("limits", {})}
    state.setdefault("mode", "configured")
    if state.get("investigation_context") and "model_turns" not in state:
        # A pre-upgrade pending request completes its original collection flow.
        state["legacy_investigation"] = state.pop("investigation_context")
    pending = state.pop("pending")
    if not approved:
        store.record(request_id, pending["target"],
                     _audit_copy(pending["arguments"], state.get("redact_evidence", True)),
                     "CANCELLED", "Cancelled by user.")
        if state.get("investigation_context"):
            state["messages"].append({"role": "tool", "tool_call_id": pending["call_id"],
                                      "content": "Cancelled by the user. Do not repeat this collector request."})
            return _loop(request_id, state, userid)
        store.save(request_id, {}, "CANCELLED")
        return _reply(request_id, "CANCELLED", "Collector request cancelled. No further calls were run.")
    deadline = time.monotonic() + state["remaining"]
    reviewed = pending["reviewed_arguments"]
    store.record(request_id, pending["target"],
                 _audit_copy(reviewed, state.get("redact_evidence", True)), "CONFIRMED", ("Input arguments reviewed by the authenticated request owner."
                               if state.get("review_arguments", True)
                               else "Execution confirmed by the authenticated request owner."))
    if state.get("investigation_context"):
        key = assessment.fingerprint(pending["target"], reviewed)
        if key not in state["execution_fingerprints"]:
            state["execution_fingerprints"].append(key)
    text = _execute_tracked(request_id, state, pending["target"], reviewed, userid, deadline, confirmed=True)
    state["execution_attempted"] = True
    state.setdefault("evidence_call_ids", {})[pending["call_id"]] = store.latest_execution_event(request_id)
    state["messages"].append({"role": "tool", "tool_call_id": pending["call_id"], "content": text})
    state["remaining"] = max(0, deadline - time.monotonic())
    return _loop(request_id, state, userid)


def _reply(request_id, status, response, pending=None):
    store.save_response(request_id, str(redact(response)))
    if status != "PENDING":
        store.update_progress(request_id, {"phase": "failed" if status == "FAILED" else "completed",
            "phase_started_at": store.now(), "processing_deadline_at": None,
            "model_call_deadline_at": None, "explanation_deadline_at": None,
            "raw_correlation_deadline_at": None, "detail": ""})
    result = {"status": status, "request_id": request_id, "response": response,
              "execution": store.execution_summary(request_id)}
    investigation = investigation_context.saved(request_id)
    if investigation:
        result["investigation_id"] = investigation["investigation_id"]
    if pending is not None:
        result["pending"] = pending
    explanation = store.explanation_info(request_id)
    if explanation is not None:
        result["explanation"] = explanation
    return result


def _loop(request_id, state, userid):
    deadline = time.monotonic() + state["remaining"]
    try:
        if state.get("investigation_context") and not state.get("raw_correlation_initialized"):
            state["raw_correlation_initialized"] = True
            if any(source.get("evidence_type") == "raw-logs"
                   for source in state["investigation_context"].get("evidence", [])):
                # One initial analysis; subsequent batches are explicitly requested by the model.
                if state["investigation_context"].get("raw_correlation_prompt"):
                    _analyze_raw_logs(request_id, state, {}, deadline)
        while True:
            if state.get("execution_attempted") and not state["queue"] and not state.get("investigation_context"):
                return _start_explanation(request_id, state, userid, deadline=deadline)
            _remaining(deadline)
            if state["queue"]:
                call = state["queue"].pop(0)
                function = call.get("function", {})
                target = None
                if function.get("name") == "list_collectors":
                    state["discovery_calls"] += 1
                    if state["discovery_calls"] > _limit(state, "MAX_DISCOVERY_CALLS"):
                        raise ValueError("Maximum collector discovery calls reached.")
                elif function.get("name") == "execute_collector":
                    if state["execution_requests"] >= _limit(state, "MAX_EXECUTION_REQUESTS"):
                        raise ValueError("Maximum collector execution requests reached.")
                elif state.get("investigation_context") and function.get("name") in {"search_knowledge", "finish_investigation", "analyze_raw_logs"}:
                    if function["name"] == "search_knowledge":
                        state["knowledge_searches"] += 1
                        if state["knowledge_searches"] > _limit(state, "MAX_RAG_SEARCHES"):
                            raise ValueError("Maximum knowledge searches reached.")
                elif function.get("name") != "stop_without_execution":
                    raise ValueError("Unknown tool; no further calls were executed.")
                raw = function.get("arguments", "{}")
                payload = None
                try:
                    if not isinstance(raw, str) or len(raw) > 32000:
                        raise ValueError("Invalid or oversized collector arguments.")
                    payload = json.loads(raw)
                    if function.get("name") == "list_collectors":
                        arguments = validate_arguments(DISCOVERY_SCHEMA, payload)
                        _publish_progress(request_id, state, "discovering_collectors", deadline=deadline)
                        discovery_key = json.dumps(arguments, ensure_ascii=False, sort_keys=True,
                                                   separators=(",", ":"))
                        previous_id = state.setdefault("discovery_replies", {}).get(discovery_key)
                        previous = next((item for item in state["messages"]
                                         if item.get("role") == "tool"
                                         and item.get("tool_call_id") == previous_id), None) if previous_id else None
                        text = (_discovery_outline(previous["content"], repeated=True,
                                                   prior_call_id=previous_id)
                                if previous is not None else None)
                        if text is None:
                            text = _discover(state, arguments)
                            state["discovery_replies"][discovery_key] = call["id"]
                        store.record(request_id, {"name": "list_collectors"}, redact(arguments), "COMPLETED", text)
                        state.setdefault("discovery_ids", []).append(call["id"])
                        state["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": text})
                        continue
                    if state.get("investigation_context") and function.get("name") == "search_knowledge":
                        arguments = validate_arguments(assessment.SEARCH_SCHEMA, payload)
                        event_id, text = _search_knowledge(request_id, state, arguments, deadline)
                        state.setdefault("evidence_call_ids", {})[call["id"]] = event_id
                        state["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": text})
                        continue
                    if state.get("investigation_context") and function.get("name") == "analyze_raw_logs":
                        text = _analyze_raw_logs(request_id, state, payload, deadline)
                        state["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": text})
                        continue
                    if state.get("investigation_context") and function.get("name") == "finish_investigation":
                        references = store.assessment_references(request_id, state["investigation_context"])
                        decision = assessment.validate_model_assessment(
                            payload,
                            state.get("evidence_aliases", {}),
                            {key: kind for key, kind in references.items()
                             if key in state["evidence_references"]
                             and state.get("evidence_aliases", {}).get(key) in state.get(
                                 "citable_evidence_labels", state.get("model_evidence_labels", []))},
                        )
                        state["assessment"] = redact(decision)
                        state["remaining"] = max(0, deadline - time.monotonic())
                        _publish_progress(request_id, state, "completed", reason="Model submitted a validated assessment.")
                        store.record(request_id, {"name": "finish_investigation"}, {}, "COMPLETED",
                                     json.dumps(state["assessment"], ensure_ascii=False))
                        return _start_explanation(request_id, state, userid, deadline=deadline)
                    if function.get("name") == "stop_without_execution":
                        if state.get("execution_attempted", False):
                            raise ValueError("Execution was already attempted; report its actual outcome.")
                        decision = validate_arguments(_stop_schema(state), payload)
                        message = str(redact(decision["message"]))
                        store.record(request_id, {"name": "stop_without_execution"},
                                     {"reason": decision["reason"]}, "NOT_EXECUTED", message)
                        if state.get("investigation_context"):
                            state["collection_notice"] = message
                            return _start_explanation(request_id, state, userid, deadline=deadline)
                        store.save(request_id, {}, "COMPLETED")
                        prefix = (
                            "No collector was executed. More information is needed: "
                            if decision["reason"] == "missing_information"
                            else "No collector was executed. Unable to proceed: "
                        )
                        return _reply(request_id, "COMPLETED", prefix + message)
                    if function.get("name") != "execute_collector":
                        raise ValueError("Unknown tool. Use list_collectors or execute_collector.")
                    collector_id = payload.get("collector_id") if isinstance(payload, dict) else None
                    if isinstance(collector_id, str):
                        target = state["catalog"].get(collector_id)
                    target, arguments = _resolve_execution(state, payload)
                    _reserve_execution(state, target, arguments)
                    state["execution_requests"] += 1
                except (ValueError, TypeError) as exc:
                    text = str(redact(str(exc)))
                    name = function.get("name", "unknown")
                    if (name == "execute_collector"
                            and str(exc).startswith(
                                "prometheus-discover metric_details requires exact metric_name.")):
                        text += _empty_metric_names_feedback(
                            request_id, target,
                            payload.get("arguments") if isinstance(payload, dict) else None)
                    rejected_target = target or {"name": name if name in {"list_collectors", "search_knowledge", "finish_investigation", "analyze_raw_logs"} else "unknown"}
                    if payload is None:
                        if isinstance(raw, str):
                            audit_arguments = {"raw_tool_arguments": raw[:32000]}
                            if len(raw) > 32000:
                                audit_arguments["truncated"] = True
                        else:
                            audit_arguments = {"raw_tool_arguments": raw}
                    elif name == "execute_collector" and isinstance(payload, dict):
                        audit_arguments = {
                            "collector_id": payload.get("collector_id"),
                            "version": payload.get("version"),
                            "arguments": payload.get("arguments"),
                        }
                    else:
                        audit_arguments = payload
                    store.record(request_id, rejected_target,
                                 _audit_copy(audit_arguments, state.get("redact_evidence", True)),
                                 "REJECTED", text)
                else:
                    review_arguments = state.get("review_arguments", True)
                    if review_arguments or target["policy"] == "ai-assisted":
                        pending = {"target": target, "arguments": arguments, "call_id": call["id"],
                                   "confirmation_id": uuid4().hex}
                        state.update(pending=pending, remaining=_remaining(deadline))
                        store.record(request_id, target,
                                     _audit_copy(arguments, state.get("redact_evidence", True)),
                                     "AWAITING_CONFIRMATION",
                                     ("Waiting for input-argument review; collector approval is unchanged."
                                      if review_arguments else "Execution policy requires human confirmation."))
                        _publish_progress(request_id, state, "awaiting_confirmation")
                        store.save(request_id, state, "PENDING")
                        return _reply(request_id, "PENDING",
                                      ("Review the input arguments, then confirm execution or cancel."
                                       if review_arguments else "AI-assisted policy requires execution confirmation."),
                                      {"collector": target["name"], "version": target["version"],
                                       "review_arguments": review_arguments,
                                       "arguments": redact(arguments), "confirmation_id": pending["confirmation_id"]})
                    text = _execute_tracked(request_id, state, target, arguments, userid, deadline)
                    state["execution_attempted"] = True
                    state.setdefault("evidence_call_ids", {})[call["id"]] = store.latest_execution_event(request_id)
                state["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": text})
                continue
            if state.get("investigation_context") and state.get("time_budget_finish_pending"):
                return _structured_time_budget_finish(request_id, state, userid, deadline)
            if (state.get("investigation_context")
                    and not state.get("finish_recovery_pending")
                    and state.get("model_turns", 0) < _limit(state, "MAX_MODEL_TURNS")
                    and _remaining(deadline) <= min(
                        config.LH_LLM_TOOL_TIMEOUT_SECONDS * 0.75,
                        config.LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS * 1.25)):
                # Preserve time for a fresh structured assessment without another tool turn.
                state["time_budget_finish_pending"] = True
                state.pop("next_turn_is_narration_correction", None)
                state.pop("next_turn_is_empty_recovery", None)
                return _structured_time_budget_finish(request_id, state, userid, deadline)
            tools = _available_tools(state)
            if state.get("model_turns", 0) >= _limit(state, "MAX_MODEL_TURNS"):
                if state.get("investigation_context"):
                    mode = str(state.get("mode") or "selected").replace("_", " ").title()
                    turn_limit = _limit(state, "MAX_MODEL_TURNS")
                    raise ValueError(
                        f"{mode} mode reached its {turn_limit}-turn model limit before the investigation "
                        "could be finalized. Saved evidence remains available. Start a New Chat using a "
                        "mode that displays a higher model-turn limit, if available."
                    )
                raise ValueError("Model-turn limit reached before completion; saved evidence remains available.")
            if not state.get("investigation_context") and state["execution_requests"] >= _limit(state, "MAX_EXECUTION_REQUESTS"):
                if state.get("execution_attempted"):
                    return _start_explanation(request_id, state, userid, deadline=deadline)
                raise ValueError("Maximum collector execution requests reached without execution.")
            require_tool = bool(state.get("investigation_context")) or not state.get("execution_attempted", False)
            if require_tool and not tools:
                raise ValueError("Tool-call limit reached without collector execution.")
            _publish_progress(request_id, state, "preparing_model_input", deadline=deadline)
            model_messages, preparation = _prepare_loop_inputs(request_id, state, tools)
            if state.get("investigation_context"):
                labels = preparation["info"]["visible_evidence_labels"]
                state["model_evidence_labels"] = labels
                state["citable_evidence_labels"] = list(dict.fromkeys(
                    [*state.get("citable_evidence_labels", []), *labels]))
            try:
                state["model_turns"] = state.get("model_turns", 0) + 1
                remaining = _remaining(deadline)
                call_timeout = min(remaining, config.LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS)
                _publish_progress(request_id, state, "waiting_for_model", deadline=deadline, model_timeout=call_timeout)
                message = _audited_tool_turn(
                    request_id, model_messages, tools,
                    call_timeout, require_tool,
                    state.get("evidence_call_ids", {}),
                    narration_correction=state.pop("next_turn_is_narration_correction", False),
                    finish_recovery=state.pop("next_turn_is_finish_recovery", False),
                    empty_response_recovery=state.pop("next_turn_is_empty_recovery", False),
                    redact_evidence=state.get("redact_evidence", True),
                    investigation=bool(state.get("investigation_context")),
                    preparation=preparation, snapshot=state.get("investigation_context"),
                    request_settings={"mode": state.get("mode", "configured"), "model": state.get("model"),
                                      "effective_limits": state["limits"]},
                    model=state.get("model"),
                )
            except EmptyToolResponseError as exc:
                if state.get("finish_recovery_pending"):
                    reason = (
                        "Focused finish recovery failed: the model returned an empty response "
                        "while finish_investigation was the only offered action. "
                        "No collector ran in this recovery; saved evidence remains available."
                    )
                    state["assistant_error"] = reason
                    raise ValueError(reason) from exc
                if (require_tool and state.get("empty_turn_recoveries", 0) < 1
                        and state["model_turns"] < _limit(state, "MAX_MODEL_TURNS")):
                    _remaining(deadline)
                    state["empty_turn_recoveries"] = state.get("empty_turn_recoveries", 0) + 1
                    state["next_turn_is_empty_recovery"] = True
                    state["messages"].append({"role": "system", "content":
                        load_prompt("collector_tools/empty_response_recovery.txt")})
                    logger.info("Collector empty-response recovery: request_id=%s attempt=1", request_id)
                    continue
                state["assistant_error"] = str(redact(str(exc)))
                raise
            except Exception as exc:
                state["assistant_error"] = str(redact(str(exc)))
                raise
            _remaining(deadline)
            calls = message.get("tool_calls") or []
            if not calls:
                if require_tool:
                    # Redact before truncation; diagnostics must not disrupt retries.
                    try:
                        excerpt = str(redact(message.get("content") or ""))[:500]
                        logger.warning(
                            "Required tool call missing: request_id=%s origin=%s model=%s "
                            "message_count=%s estimated_input_tokens=%s tools=%s "
                            "retry_number=%s response_excerpt=%r",
                            request_id, state.get("origin_software", "unknown"),
                            redact(state.get("model", config.LH_LLM_TOOL_MODEL)), len(state["messages"]),
                            _input_tokens(state["messages"], tools, state.get("model")),
                            [tool["function"]["name"] for tool in tools],
                            state.get("narration_corrections", 0), excerpt,
                        )
                    except Exception:
                        pass
                    if state.get("finish_recovery_pending"):
                        raise ValueError(
                            "Focused finish recovery failed: the model returned narration "
                            "while finish_investigation was the only offered action. "
                            "No collector ran in this recovery; saved evidence remains available. "
                            "Review RCA History and start a New Chat with an investigation model "
                            "that makes native tool calls."
                        )
                    if (state.get("investigation_context")
                            and state["model_turns"] >= _limit(state, "MAX_MODEL_TURNS")):
                        mode = str(state.get("mode") or "selected").replace("_", " ").title()
                        limit = _limit(state, "MAX_MODEL_TURNS")
                        raise ValueError(
                            f"The model returned narration instead of a required tool call, "
                            f"and {mode} mode has used all {limit} model turns. "
                            "Saved evidence remains available."
                        )
                    if state.get("narration_corrections", 0) >= 1:
                        if state.get("investigation_context"):
                            state["finish_recovery_pending"] = True
                            state["next_turn_is_finish_recovery"] = True
                            state["messages"].append(message)
                            state["messages"].append({
                                "role": "system",
                                "content": load_prompt("collector_tools/finish_recovery.txt"),
                            })
                            continue
                        raise ValueError(
                            "The model returned narration instead of a required tool call. Check recorded execution outcomes."
                        )
                    state["narration_corrections"] = 1
                    state["next_turn_is_narration_correction"] = True
                    state["messages"].append(message)
                    state["messages"].append({
                        "role": "system",
                        "content": load_prompt("collector_tools/narration_recovery.txt"),
                    })
                    continue
                store.save(request_id, {}, "COMPLETED")
                return _reply(request_id, "COMPLETED", redact(message["content"]))
            names = [call.get("function", {}).get("name") for call in calls]
            offered = {tool["function"]["name"] for tool in tools}
            if any(name not in offered for name in names):
                raise ValueError("Model requested an unavailable tool. None of this batch ran.")
            if names.count("search_knowledge") > 1:
                raise ValueError("Only one knowledge search is allowed per model turn. None of this batch ran.")
            if (names.count("stop_without_execution") or names.count("finish_investigation")) and len(calls) != 1:
                raise ValueError("Stop must be requested alone. None of this batch ran.")
            if names.count("list_collectors") > _limit(state, "MAX_DISCOVERY_CALLS") - state["discovery_calls"]:
                raise ValueError("Model exceeded the remaining discovery limit. None of this batch ran.")
            execution_limit = _limit(state, "MAX_EXECUTION_REQUESTS")
            remaining_executions = max(0, execution_limit - state["execution_requests"])
            requested_executions = names.count("execute_collector")
            if requested_executions > remaining_executions:
                mode_label = str(state.get("mode", "selected")).replace("_", " ").title()
                raise ValueError(
                    f"Partial investigation: {mode_label} mode allows up to {execution_limit} "
                    f"collector execution requests. The model requested {requested_executions} "
                    f"in one batch with {remaining_executions} remaining; none ran. Start a New Chat "
                    "with a mode that allows more collector requests."
                )
            ids = [c.get("id") for c in calls]
            if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
                raise ValueError("Model returned invalid tool-call IDs.")
            if state.get("investigation_context"):
                state["narration_corrections"] = 0
                state.pop("finish_recovery_pending", None)
            state["messages"].append(message)
            state["queue"] = calls
    except Exception as exc:
        # Never erase saved explanation context or release another attempt's claim.
        if store.explanation_info(request_id) is not None:
            raise
        execution = store.execution_summary(request_id)
        if execution["succeeded"] or execution["failed"] or state.get("investigation_context"):
            state["collection_notice"] = str(redact(str(exc)))
            state["remaining"] = max(0, deadline - time.monotonic())
            if state.get("investigation_context"):
                state["assessment"] = assessment.partial(state["collection_notice"])
                _progress(state)
                store.record(request_id, {"name": "finish_investigation"}, {}, "PARTIAL",
                             json.dumps(state["assessment"], ensure_ascii=False))
            return _start_explanation(request_id, state, userid, deadline=deadline)
        store.save(request_id, {}, "FAILED")
        return _reply(request_id, "FAILED", "Collector assistant stopped: " + str(redact(str(exc))))


EXPLANATION_SYSTEM = load_prompt("collector_tools/evidence_explanation.txt")


def _structured_time_budget_finish(request_id, state, userid, deadline):
    """Use one fresh, no-tools JSON turn to assess saved evidence before time expires."""
    if state["model_turns"] >= _limit(state, "MAX_MODEL_TURNS"):
        raise ValueError("No model turn remains for a time-budget assessment.")
    snapshot = state["investigation_context"]
    execution = store.execution_summary(request_id)
    events = [event for event in execution["events"] if event.get("evidence")
              and event.get("tool_type") in {"collector", "knowledge_search"}]
    unexecuted = [{"collector": str(event.get("collector") or "unknown")[:80],
                   "status": event["status"],
                   "reason": str(event.get("reason") or "")[:300],
                   "reason_truncated": len(str(event.get("reason") or "")) > 300}
                  for event in execution["events"]
                  if event.get("tool_type") == "collector"
                  and event.get("status") in {"REJECTED", "CANCELLED"}]
    unexecuted_omitted = max(0, len(unexecuted) - 4)
    unexecuted = unexecuted[-4:]
    references = store.assessment_references(request_id, snapshot)
    aliases = assessment.assign_aliases(sorted(references), state.get("evidence_aliases"))
    state["evidence_aliases"] = aliases
    saved_guardrails = (snapshot["prompts"][3]["text"] if len(snapshot["prompts"]) > 3
                        else load_prompt("investigation/explanation_guardrails.txt"))
    system = "\n".join((
        snapshot["prompts"][1]["text"].replace(
            "Reference actual incident/source record IDs and collector execution IDs.",
            "Cite only supplied E-labels."),
        snapshot["prompts"][2]["text"].partition("\n[explanation]\n")[2],
        saved_guardrails,
        load_prompt("collector_tools/time_budget_finish.txt"),
        "Output JSON schema:\n" + _json(assessment.ASSESSMENT_SCHEMA),
    ))

    def build(prepared_context, views):
        payload = {
            "question": state["original_question"],
            "stop_reason": "Investigation time budget is running low; no further tools will run.",
            "execution_summary": execution["summary"],
            "unexecuted_collector_requests": unexecuted,
            "unexecuted_collector_requests_omitted": unexecuted_omitted,
            "evidence": [json.loads(view["text"]) for view in views],
        }
        if prepared_context is not None:
            payload["incident_context"] = prepared_context
        return [{"role": "system", "content": system},
                {"role": "user", "content": _json(payload)}]

    _publish_progress(request_id, state, "preparing_model_input", deadline=deadline,
                      detail="Preparing saved evidence for final assessment.")
    budget = min(state["budget"], config.LH_LLM_TOOL_CONTEXT_LENGTH - config.LH_LLM_TOOL_MAX_TOKENS)
    messages, preparation = _prepare_model_inputs(
        snapshot, events, aliases, build, [], budget, model=state.get("model"),
        correlation_reports=state.get("raw_correlation_reports"))
    visible = set(preparation["info"]["visible_evidence_labels"])
    state["model_evidence_labels"] = sorted(visible)
    state["model_turns"] += 1
    timeout = min(_remaining(deadline), config.LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS)
    _publish_progress(request_id, state, "waiting_for_model", deadline=deadline,
                      model_timeout=timeout, detail="Writing a structured final assessment from saved evidence.")
    try:
        message = _audited_tool_turn(
            request_id, messages, [], timeout, False, {},
            time_budget_finish=True, redact_evidence=state.get("redact_evidence", True),
            investigation=True, preparation=preparation, snapshot=snapshot,
            request_settings={"mode": state.get("mode", "configured"), "model": state.get("model"),
                              "effective_limits": state["limits"]},
            model=state.get("model"), response_schema=assessment.ASSESSMENT_SCHEMA,
        )
    except EmptyToolResponseError as exc:
        raise ValueError("Structured time-budget finalization returned no assessment; saved evidence remains available.") from exc
    _remaining(deadline)
    if message.get("tool_calls"):
        raise ValueError("Structured time-budget finalization returned an unexpected tool call.")
    content = str(message.get("content") or "").strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(content)
    except (TypeError, ValueError) as exc:
        raise ValueError("Structured time-budget finalization returned invalid JSON; saved evidence remains available.") from exc
    decision = assessment.validate_model_assessment(
        value, aliases,
        {ref: kind for ref, kind in references.items() if aliases.get(ref) in visible},
    )
    state["assessment"] = redact(decision)
    state.pop("time_budget_finish_pending", None)
    state["remaining"] = max(0, deadline - time.monotonic())
    _publish_progress(request_id, state, "completed",
                      reason="Structured final assessment validated from saved evidence; no tool was called.")
    store.record(request_id, {"name": "finish_investigation"},
                 {"finalization": "time_budget_structured_response"}, "COMPLETED",
                 json.dumps(state["assessment"], ensure_ascii=False))
    return _start_explanation(request_id, state, userid, deadline=deadline)


def _explanation_messages(context, execution, invocation_id=None):
    events = [event for event in execution["events"] if event.get("evidence")
              and event.get("tool_type", "collector") in {"collector", "knowledge_search"}]
    snapshot = context.get("investigation_context")
    if not events and not snapshot:
        raise ValueError("No saved collector evidence is available for explanation.")
    aliases = context.get("evidence_aliases") if snapshot else None
    if snapshot:
        references = store.assessment_references(execution["request_id"], snapshot)
        context["evidence_references"] = references
        aliases = assessment.assign_aliases(sorted(references), aliases)
        context["evidence_aliases"] = aliases
    # Evidence snapshots stay immutable, including the prompts originally captured.
    system = EXPLANATION_SYSTEM
    if snapshot:
        saved_prompt = snapshot["prompts"][1]["text"].replace(
            "Reference actual incident/source record IDs and collector execution IDs.",
            "Cite only supplied E-labels.")
        system += "\n" + saved_prompt
        if context.get("assessment") is not None:
            system += "\n" + snapshot["prompts"][2]["text"].partition("\n[explanation]\n")[2]
            system += "\nOutput JSON schema:\n" + _json(assessment.ASSESSMENT_SCHEMA)
        saved_guardrails = (snapshot["prompts"][3]["text"] if len(snapshot["prompts"]) > 3
                            else load_prompt("investigation/explanation_guardrails.txt"))
        system += "\n" + saved_guardrails
    def build(prepared_context, views):
        question_context = {"question": context.get("question", "Explain the saved evidence."),
                            "collection_notice": context.get("collection_notice", "")}
        previous = context.get("previous_user_messages")
        if previous:
            question_context["previous_user_messages"] = json.loads(bounded_json(previous, 1024))
        payload = {"question_context": question_context, "execution_summary": execution["summary"],
                   "evidence": [json.loads(view["text"]) for view in views]}
        if prepared_context is not None:
            payload["incident_context"] = prepared_context
        if context.get("assessment") is not None:
            prior = assessment.model_assessment(context["assessment"], aliases)
            visible = set(_visible_labels(prepared_context, views))
            for field in ("observations", "hypotheses", "contradictions", "conclusion"):
                claims = [prior[field]] if field == "conclusion" else prior[field]
                for claim in claims:
                    refs = claim["references"]
                    claim["references"] = [label for label in refs if label in visible]
                    if len(refs) != len(claim["references"]):
                        claim["unavailable_reference_count"] = len(refs) - len(claim["references"])
                        claim["notice"] = "Prior claim; some supporting evidence is omitted from this input."
            payload["prior_assessment"] = json.loads(bounded_json(
                prior, min(1536, config.LH_LLM_TOOL_MAX_RESULT_CHARS)))
        return [{"role": "system", "content": system},
                {"role": "user", "content": _json(payload)}]
    messages, preparation = _prepare_model_inputs(
        snapshot, events, aliases, build, [],
        context.get("reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH)
        - context.get("reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS),
        model=context.get("reasoning_model", config.LH_LLM_REASONING_MODEL),
        context_length=context.get("reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH),
        max_tokens=context.get("reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS),
        correlation_reports=context.get("raw_correlation_reports"))
    context["model_evidence_labels"] = preparation["info"]["visible_evidence_labels"]
    context["context_preparation"] = preparation["info"]
    if invocation_id:
        _record_prepared_inputs(execution["request_id"], invocation_id, preparation, snapshot,
                                stage="explanation",
                                redact_evidence=execution.get("evidence_redaction_enabled", True))
    return messages


def _explanation_context(request_id, state):
    questions = [message.get("content", "") for message in state["messages"]
                 if message.get("role") == "user"]
    context = redact({"question": questions[-1] if questions else "Explain the collected evidence.",
                      "previous_user_messages": questions[-5:-1],
                      "collection_notice": state.get("collection_notice", "")})
    if state.get("legacy_investigation"):
        context["question"] = redact(state["original_question"])
        context["investigation_context"] = state["legacy_investigation"]
    if state.get("investigation_context"):
        context["question"] = redact(state["original_question"])
        context["investigation_context"] = state["investigation_context"]
        context["assessment"] = state.get("assessment", assessment.partial("Investigation ended without a finish assessment."))
        context["evidence_references"] = store.assessment_references(request_id, state["investigation_context"])
        state["evidence_aliases"] = assessment.assign_aliases(
            context["evidence_references"], state.get("evidence_aliases")
        )
        context["evidence_aliases"] = state["evidence_aliases"]
        context["loop_progress"] = state.get("loop_progress")
    context["raw_correlation_reports"] = state.get("raw_correlation_reports", [])
    context["mode"] = state.get("mode", "configured")
    context["model"] = state.get("model", config.LH_LLM_TOOL_MODEL)
    context["reasoning_model"] = state.get("reasoning_model", config.LH_LLM_REASONING_MODEL)
    context["rawlog_correlation_model"] = state.get("rawlog_correlation_model", context["reasoning_model"])
    context["rawlog_correlation_context_length"] = state.get("rawlog_correlation_context_length",
        state.get("reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH))
    context["rawlog_correlation_max_tokens"] = state.get("rawlog_correlation_max_tokens",
        state.get("reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS))
    context["rawlog_correlation_timeout_seconds"] = state.get("rawlog_correlation_timeout_seconds")
    context["reasoning_context_length"] = config.LH_LLM_REASONING_CONTEXT_LENGTH
    context["reasoning_max_tokens"] = config.LH_LLM_REASONING_MAX_TOKENS
    context["effective_limits"] = state.get("limits", {})
    context["loop_progress"] = state.get("loop_progress")
    return context


def _start_explanation(request_id, state, userid, *, deadline=None):
    if deadline is not None:
        state["remaining"] = max(0, deadline - time.monotonic())
    _publish_progress(request_id, state, "preparing_explanation")
    context = _explanation_context(request_id, state)
    origin = state.get("origin_software", "console")
    attempt = store.begin_explanation(
        request_id, userid, origin, config.LH_LLM_REASONING_TIMEOUT_SECONDS, context,
    )
    return _perform_explanation(request_id, attempt, origin)


def retry_explanation(request_id: str, userid: str, *,
                      origin_software: str, regenerate: bool = False,
                      reasoning_model: str | None = None) -> dict:
    """Explain stored evidence only. This path cannot call a collector or its dispatcher."""
    if not config.LH_LLM_TOOL_CALLING_ENABLED:
        raise ValueError("Collector assistant is disabled.")
    selected_reasoning_model = (
        rca_profiles.resolve_reasoning_model(reasoning_model)
        if reasoning_model is not None else None
    )
    attempt = store.begin_explanation(
        request_id, userid, origin_software, config.LH_LLM_REASONING_TIMEOUT_SECONDS,
        regenerate=regenerate, reasoning_model=selected_reasoning_model,
    )
    return _perform_explanation(request_id, attempt, origin_software)


def _perform_explanation(request_id, attempt, origin):
    started = time.monotonic()
    context = attempt["context"]
    explanation_deadline = _utc_deadline(config.LH_LLM_REASONING_TIMEOUT_SECONDS)
    store.update_progress(request_id, {"phase": "preparing_explanation", "phase_started_at": store.now(),
        "processing_deadline_at": None, "model_call_deadline_at": None,
        "explanation_deadline_at": explanation_deadline, "detail": "Explaining saved evidence; no collectors will run."})
    execution = store.execution_summary(request_id)
    target = {"name": "ai_explanation", "version": "1"}
    audit_id = store.record(
        request_id, target,
        redact({"attempt_id": attempt["attempt_id"], "attempt": attempt["attempts"],
                "investigation_model": context.get("model", config.LH_LLM_TOOL_MODEL),
                "model": context.get("reasoning_model", config.LH_LLM_REASONING_MODEL),
                "provider": config.LH_LLM_PROVIDER}),
        "EXPLANATION_RUNNING", "Generating explanation from saved evidence; no collectors will run.",
    )
    error = None
    metadata = {}
    invocation_id = store.begin_invocation(request_id,
        attempt["stage"],
        {**redact_audit_metadata(store.settings_snapshot()),
         "LH_LLM_REASONING_MODEL": context.get("reasoning_model", config.LH_LLM_REASONING_MODEL),
         "LH_LLM_REASONING_CONTEXT_LENGTH": context.get(
             "reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH),
         "LH_LLM_REASONING_MAX_TOKENS": context.get(
             "reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS),
         "model": context.get("reasoning_model", config.LH_LLM_REASONING_MODEL),
         "investigation_model": context.get("model", config.LH_LLM_TOOL_MODEL),
         "mode": context.get("mode", "configured"),
         "effective_limits": context.get("effective_limits", {})}, config.LH_LLM_PROVIDER, attempt["attempt_id"])
    try:
        if attempt["context"].get("investigation_context"):
            context = attempt["context"]
            references = context.get("evidence_references") or store.assessment_references(
                request_id, context["investigation_context"]
            )
            context["evidence_references"] = references
            context["evidence_aliases"] = assessment.assign_aliases(
                sorted(references), context.get("evidence_aliases")
            )
        messages = _explanation_messages(attempt["context"], execution, invocation_id)
        metadata["context_preparation"] = attempt["context"].get("context_preparation", {})
        timeout = config.LH_LLM_REASONING_TIMEOUT_SECONDS - (time.monotonic() - started)
        if timeout <= 0:
            raise TimeoutError("Explanation preparation exhausted its time budget.")
        store.invocation_dispatch(invocation_id, timeout)
        store.update_progress(request_id, {"phase": "waiting_for_explanation", "phase_started_at": store.now(),
            "explanation_deadline_at": explanation_deadline})
        schema = assessment.ASSESSMENT_SCHEMA if context.get("assessment") is not None else None
        response = str(redact(get_llm_client().explain_collector_evidence(
            messages, timeout=timeout, audit_callback=metadata.update, response_schema=schema,
            model=context.get("reasoning_model", config.LH_LLM_REASONING_MODEL),
            context_length=context.get("reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH),
            max_tokens=context.get("reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS))))
        if attempt["context"].get("assessment") is not None:
            value = response.strip()
            if value.startswith("```") and value.endswith("```"):
                value = value.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            references = store.assessment_references(request_id, attempt["context"]["investigation_context"])
            decision = assessment.validate_model_assessment(
                json.loads(value), attempt["context"].get("evidence_aliases", {}),
                {ref: kind for ref, kind in references.items()
                 if attempt["context"].get("evidence_aliases", {}).get(ref)
                 in attempt["context"].get("model_evidence_labels", [])}
            )
            citation_labels = store.assessment_citation_labels(
                request_id, attempt["context"].get("investigation_context"),
                attempt["context"].get("evidence_aliases"),
            )
            response = assessment.render(decision, citation_labels)
            if (attempt["context"].get("loop_progress") or {}).get("partial"):
                response = "PARTIAL INVESTIGATION — " + attempt["context"].get("collection_notice", "") + "\n\n" + response
    except Exception as exc:
        error = str(redact(str(exc)))
        hint = {"web": "Expand Collector evidence to view the results.",
                "console": "Click Show RCA Output to view the collected evidence."}.get(
                    origin, "Collected evidence is included in the execution details.")
        prefix = "Collector completed; AI response failed. " if execution["succeeded"] else "AI explanation failed. "
        response = prefix + hint + " Use Retry AI Explanation; collectors will not run again.\n" + error
        if attempt["context"].get("assessment"):
            citation_labels = store.assessment_citation_labels(
                request_id, attempt["context"].get("investigation_context"),
                attempt["context"].get("evidence_aliases"),
            )
            response += "\n\nSaved assessment (before explanation):\n" + assessment.render(
                attempt["context"]["assessment"], citation_labels,
            )
    store.finish_invocation(invocation_id, (time.monotonic() - started) * 1000, error, redact_audit_metadata(metadata))
    store.record(request_id, target, {}, "EXPLANATION_FAILED" if error else "EXPLANATION_COMPLETED",
                 error or response, call_id=audit_id)
    store.finish_explanation(request_id, attempt["attempt_id"], response, error)
    try:
        logger.info("Collector explanation: request_id=%s attempt=%s status=%s elapsed_seconds=%.2f",
                    request_id, attempt["attempts"], "FAILED" if error else "COMPLETED",
                    time.monotonic() - started)
    except Exception:
        pass
    return _reply(request_id, "FAILED" if error else "COMPLETED", response)


def _audited_tool_turn(request_id, messages, tools, timeout, require_tool,
                       evidence_call_ids, *, narration_correction=False, finish_recovery=False,
                       time_budget_finish=False,
                       redact_evidence=True, investigation=False, empty_response_recovery=False,
                       preparation=None, snapshot=None, request_settings=None, model=None,
                       response_schema=None):
    started = time.monotonic()
    stage = ("time_budget_finish" if time_budget_finish else
             "finish_recovery" if finish_recovery else
             "empty_response_recovery" if empty_response_recovery else
             "narration_correction" if narration_correction else
             "investigation_evaluation" if investigation else "discovery_tool_selection")
    invocation_id = store.begin_invocation(request_id, stage,
                                           {**redact_audit_metadata(store.settings_snapshot()),
                                            **({"LH_LLM_TOOL_MODEL": model} if model else {}),
                                            **(request_settings or {})},
                                           config.LH_LLM_PROVIDER)
    metadata, error = {}, None
    try:
        if preparation:
            metadata["context_preparation"] = preparation["info"]
            _record_prepared_inputs(request_id, invocation_id, preparation, snapshot,
                                    stage="time_budget_finalization" if time_budget_finish else "dispatcher",
                                    redact_evidence=redact_evidence)
        # Discovery/control replies do not have saved execution evidence.
        for message in messages:
            if message.get("role") != "tool":
                continue
            content = str(message.get("content", ""))
            call_id = evidence_call_ids.get(message.get("tool_call_id"))
            if preparation and any(v["event"]["call_id"] == call_id for v in preparation["views"]):
                continue
            original = store.saved_execution_evidence(request_id, call_id) if call_id else None
            try:
                knowledge = json.loads(original or "{}").get("kind") == "background_knowledge"
            except (ValueError, AttributeError):
                knowledge = False
            protected = redact_evidence or knowledge
            prepared = content if call_id and not protected else str(redact(content))
            details = evidence_metadata(original, prepared) if original is not None else {
                "source": "Discovery result or legacy tool result; no saved execution link"}
            if original is not None:
                details["sensitive_value_redaction_enabled"] = protected
                details["redacted"] = protected
            details["tool_call_reference"] = message.get("tool_call_id")
            store.record_evidence_view(request_id, call_id, invocation_id, "dispatcher_tool_input",
                                       original, prepared, None, details)
        remaining = timeout - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("Processing budget exhausted before model invocation.")
        store.invocation_dispatch(invocation_id, remaining)
        return get_llm_client().complete_tool_turn(messages, tools, timeout=remaining,
                                                   require_tool=require_tool, audit_callback=metadata.update,
                                                   model=model, response_schema=response_schema)
    except Exception as exc:
        error = str(redact(str(exc)))
        raise
    finally:
        store.finish_invocation(invocation_id, (time.monotonic() - started) * 1000, error, redact_audit_metadata(metadata))
