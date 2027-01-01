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
from loghawk.api.services import investigation_evidence_tools as evidence_tools
from loghawk.api.services import investigation_conclusion_review as conclusion_review
from loghawk.api.services import investigation_current_status as current_status
from loghawk.api.services.collector_evidence import bounded_json, compact_evidence, decision_evidence_view, evidence_metadata, prepare_model_evidence
from loghawk.builtin_tasks import builtin_task_registry as registry
from loghawk.builtin_tasks.loader import load_definitions
from loghawk.builtin_tasks.contracts import validate_arguments, validate_schema
from loghawk.llm import get_llm_client
from loghawk.llm.client import _chat_model, EmptyToolResponseError
from loghawk.prompts.resolver import load_prompt, metadata as prompt_set_metadata
from loghawk.api.services import prompt_set_store
from loghawk.skills import runtime as skill_runtime
from loghawk.skills.selection import snapshot_selections
from loghawk.api.services import skill_selection

logger = logging.getLogger(__name__)

AI_POLICIES = {"ai-assisted", "auto-approved"}
def _request_prompt(context, name):
    # Only pre-Prompt-Set requests may load uncaptured packaged instructions.
    if "prompt_set_snapshot" in context:
        snapshot = context["prompt_set_snapshot"]
        if not isinstance(snapshot, dict):
            raise ValueError("Saved Prompt Set is unavailable; no built-in prompt was substituted.")
        return load_prompt(name, snapshot)
    return load_prompt(name)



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
        "estimated_input_tokens", "original_estimated_input_tokens", "reserved_output_tokens", "input_budget_tokens", "context_length_tokens",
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
    definitions = load_definitions()
    for item in registry.list_tasks(task_kind="collector"):
        if not item["approved"] or not item["enabled"] or item.get("execution_policy") not in AI_POLICIES:
            continue
        definition = definitions.get(item["name"], {})
        if str(definition.get("version")) != str(item["version"]):
            continue
        result["builtin_" + item["name"].replace("-", "_")] = {
            "name": item["name"], "version": str(item["version"]), "kind": "builtin",
            "policy": item["execution_policy"], "schema": validate_schema(item["arguments_schema"]),
            "description": item["description"][:1000],
            "capabilities": list(definition.get("capabilities", [])),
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
            "description": (
                "Discover eligible collector contracts by name or capability only "
                "when the required contract has not already been supplied by "
                "server-resolved skills or discovery in this request. Reuse supplied "
                "IDs, versions and argument schemas; paginate using next_offset only "
                "when needed. For Prometheus obtain prometheus-query or "
                "prometheus-query-range as needed. This discovers collector contracts, "
                "not metrics or application outcomes. Metric discovery is disabled; "
                "use exact metrics from an applicable skill contract or saved evidence."
            ),
            "parameters": DISCOVERY_SCHEMA,
        }},
        {"type": "function", "function": {
            "name": "execute_collector",
            "description": (
                "Request execution using the exact collector ID, version and argument "
                "schema supplied by server-resolved skills or list_collectors in this "
                "request. A supplied skill contract does not need rediscovery. When "
                "current application outcomes are required, request a suitable outcome "
                "query before recording its attempted checkpoint. The server enforces "
                "argument review and execution-policy confirmation."
            ),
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


def _finalization_reserve(state):
    """A saved active-time reserve; general collector chat has no structured finish."""
    if not state.get("investigation_context"):
        return 0.0
    return float(state.get("finalization_reserve_seconds", min(
        config.LH_LLM_TOOL_FINALIZATION_RESERVE_SECONDS,
        config.LH_LLM_TOOL_TIMEOUT_SECONDS * 0.25)))


class _ModelTurnTimeout(TimeoutError):
    """Timeout raised by the model call itself, after dispatch."""


class _ModelToolParseError(RuntimeError):
    """Ollama failed to parse the model's tool call after dispatch."""


def _begin_structured_finish(request_id, state, userid, deadline, kind, reason):
    """Schedule one JSON assessment using focused saved evidence."""
    store.raise_if_stopped(request_id)
    state["structured_finish_pending"] = True
    state["finalization_details"] = {
        "kind": kind, "response_mode": "assessment_json",
        "input_strategy": "focused_saved_evidence", "reason": reason,
        "remaining_seconds": round(max(0, deadline - time.monotonic()), 3),
        "reserve_seconds": _finalization_reserve(state),
    }
    for key in ("next_turn_is_narration_correction", "next_turn_is_empty_recovery",
                "next_turn_is_finish_recovery"):
        state.pop(key, None)
    return _structured_final_assessment(request_id, state, userid, deadline)


def _begin_time_budget_finish(request_id, state, userid, deadline, reason):
    if (state.get("investigation_context") or {}).get("structured_finalization_version") == 1:
        return _begin_structured_finish(
            request_id, state, userid, deadline, "time_budget", reason)
    store.raise_if_stopped(request_id)
    state["time_budget_finish_pending"] = True
    state["finalization_details"] = {
        "reason": reason, "remaining_seconds": round(max(0, deadline - time.monotonic()), 3),
        "reserve_seconds": _finalization_reserve(state),
    }
    state.pop("next_turn_is_narration_correction", None)
    state.pop("next_turn_is_empty_recovery", None)
    return _structured_final_assessment(request_id, state, userid, deadline)


def _progress(state, *, reason=None):
    state["loop_progress"] = {
        "mode": state.get("mode", "configured"),
        "model": state.get("model", config.LH_LLM_TOOL_MODEL),
        "reasoning_model": state.get("reasoning_model", config.LH_LLM_REASONING_MODEL),
        "rawlog_correlation_model": state.get("rawlog_correlation_model",
            state.get("reasoning_model", config.LH_LLM_REASONING_MODEL)),
        "model_turns": state.get("model_turns", 0),
        "discovery_calls": state["discovery_calls"],
        "discovery_replays": state.get("discovery_replays", 0),
        "execution_requests": state["execution_requests"],
        "knowledge_searches": state.get("knowledge_searches", 0),
        **({"evidence_reads": state["evidence_reads"]} if "evidence_reads" in state else {}),
        "raw_correlation_calls": state.get("raw_correlation_calls", 0),
        "raw_correlation_remaining_seconds": round(max(0, state.get(
            "raw_correlation_remaining_seconds", 0)), 2),
        "current_check": state.get("current_check"),
        "finalization_reserve_seconds": _finalization_reserve(state),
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
    store.raise_if_stopped(request_id)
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
            if target.get("kind") == "builtin":
                _clear_prometheus_argument_recovery(state, target)
            state["evidence_references"][ref] = "collector result"
            assessment.assign_alias(ref, state.setdefault("evidence_aliases", {}))
        # Prepare from the stored original, without adding a second result envelope.
        original = event["evidence"] if event and event.get("evidence") else text
        text = prepare_model_evidence(original, config.LH_LLM_TOOL_MAX_RESULT_CHARS,
                                      state.get("evidence_aliases"))
    return text


def _read_investigation_evidence(request_id, state, name, payload, deadline):
    """Read from this request only. Replays reuse the audited result and its labels."""
    snapshot = state["investigation_context"]
    args = evidence_tools.arguments(name, payload)
    key = evidence_tools.fingerprint(name, args)
    cache = state.setdefault("evidence_read_cache", {})
    target = {"name": name, "version": "1"}
    if key in cache:
        event_id = cache[key]
        text = store.saved_execution_evidence(request_id, event_id)
        if not text:
            raise ValueError("The previous evidence read is unavailable.")
        store.record(request_id, target, redact(args), "COMPLETED",
                     _json({"original_event_id": event_id, "reused": True}), tool_type="evidence_replay")
        return event_id, text

    if not evidence_tools.available(state):
        raise ValueError("No evidence reads remain. Use previously returned records.")
    if _remaining(deadline) <= _finalization_reserve(state):
        raise ValueError("The remaining time is reserved for the final assessment.")
    text = evidence_tools.result(name, snapshot, args, state["evidence_aliases"],
                                 state.get("citable_evidence_labels", []))
    store.raise_if_stopped(request_id)
    event_id = store.record(request_id, target, redact(args), "COMPLETED", text, tool_type="evidence_read")
    cache[key] = event_id
    state["evidence_reads"] = state.get("evidence_reads", 0) + 1
    return event_id, text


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


def _current_check_enabled(state):
    return (state.get("investigation_context") or {}).get("current_check_enforcement_version") in {1, 2}


def _current_outcome_phase(state):
    """Apply exclusive current-outcome scheduling only when the snapshot permits it."""
    snapshot = state.get("investigation_context") or {}
    check = state.get("current_check") or {}
    return (snapshot.get("current_check_enforcement_version") == 2
            and snapshot.get("investigation_priority") != "historical_evidence"
            and check.get("required") is True and check.get("status") == "pending")


def _refresh_current_query_focus(request_id, state):
    """Focus pending current-outcome work under the captured scheduling policy."""
    snapshot = state.get("investigation_context") or {}
    focus = {"active": False}
    if snapshot.get("current_query_focus_version") == 1 and _current_outcome_phase(state):
        workflow = current_status.workflow_context(
            snapshot, state.get("current_check"),
            store.execution_summary(request_id)["events"], store.now())
        if snapshot.get("investigation_priority") == "historical_then_current":
            workflow = workflow or {}
            focus = {
                "active": True,
                "suggested_next_step": ("record_attempt" if workflow.get("qualifying_collector_call_ids")
                                        else "query_outcomes"),
                "discovery_call_ids": [item["call_id"] for item in workflow.get("recent_discoveries", [])],
            }
        elif workflow and workflow.get("recent_discoveries"):
            focus = {"active": True,
                     "suggested_next_step": workflow["suggested_next_step"],
                     "discovery_call_ids": [item["call_id"] for item in workflow["recent_discoveries"]]}
    state["current_query_focus"] = focus
    return focus


def _raw_correlation_independent(state):
    """Scheduling is captured separately from current-impact validation policy."""
    return (state.get("investigation_context") or {}).get("raw_correlation_scheduling_version") == 2


def _record_unstarted_raw_correlation(request_id, state):
    """Explain an unstarted analysis without inventing coverage or model usage."""
    snapshot = state.get("investigation_context") or {}
    if (not any(source.get("evidence_type") == "raw-logs" for source in snapshot.get("evidence", []))
            or state.get("raw_correlation_reports") or state.get("raw_correlation_calls", 0)
            or state.get("raw_correlation_skip_recorded")):
        return
    store.raise_if_stopped(request_id)
    if not snapshot.get("raw_correlation_prompt"):
        reason = "The saved request has no raw-log correlation prompt; start a new RCA request."
    elif (not _raw_correlation_independent(state)
          and snapshot.get("current_check_enforcement_version") == 2
          and (state.get("current_check") is None or _current_outcome_phase(state))):
        reason = "This saved scheduling policy deferred historical raw-log analysis until the current checkpoint was classified and addressed. It remained unresolved at finalization."
    elif state.get("remaining", 0) <= _finalization_reserve(state):
        reason = "Finalization began before initial raw-log analysis could start because investigation working time had reached its finalization reserve."
    elif state.get("raw_correlation_remaining_seconds", 0) <= 0:
        reason = "The separate raw-log correlation time budget was exhausted before initial analysis."
    elif state.get("raw_correlation_calls", 0) >= _limit(state, "MAX_RAW_CORRELATION_CALLS"):
        reason = "The raw-log correlation call allowance was exhausted before initial analysis."
    elif state.get("model_turns", 0) >= _limit(state, "MAX_MODEL_TURNS") - 1:
        reason = "The remaining investigation model turn was reserved for final assessment before initial raw-log analysis could start."
    elif state.get("raw_correlation_initialized"):
        reason = "Automatic raw-log preparation did not produce a saved report before finalization; inspect the investigation stop reason."
    else:
        reason = "The investigation entered final assessment before initial raw-log analysis was scheduled."
    report = {
        "model": state.get("rawlog_correlation_model", config.LH_LLM_RAWLOG_CORRELATION_MODEL),
        "status": "SKIPPED", "assessment": None, "supporting_records": [],
        "correlations": [], "coverage": {"selection_performed": False}, "windows": [],
        "next_cursor": None, "notice": reason,
        "correlation_limitations": ["This skipped step did not select or examine raw records; eligible coverage was not evaluated."],
        "scheduling_version": snapshot.get("raw_correlation_scheduling_version", 1),
    }
    event_id = store.record(request_id, {"name": "analyze_raw_logs", "version": "1"}, {},
                            "SKIPPED", _json(report), tool_type="raw_correlation")
    report["call_id"] = event_id
    state.setdefault("raw_correlation_reports", []).append(report)
    state["raw_correlation_skip_recorded"] = True


def _current_check_gap(state):
    if not _current_check_enabled(state):
        return ""
    check = state.get("current_check")
    if check is None:
        return "Current application check was not classified before finalization; current impact remains unverified."
    if check.get("required") and check.get("status") not in {"attempted"}:
        detail = (check.get("skip_reason") + ": " + check.get("reason", "")[:750]) if check.get("status") == "skipped" else "Required application-outcome collection is still pending."
        return "Current application check incomplete: " + detail + " Current impact remains unverified."
    return ""


def _reconcile_current_check(request_id, state):
    """Record existing qualifying collection without interpreting application health."""
    if not _current_check_enabled(state):
        return
    previous = state.get("current_check")
    if (not previous or not previous.get("required")
            or previous.get("status") != "pending"):
        return
    recorded = store.execution_summary(request_id)
    timestamp = store.now()
    snapshot = state["investigation_context"]
    ids = current_status.qualifying_collection_calls(
        snapshot, previous, recorded["events"], timestamp)
    if not ids:
        return
    checkpoint = current_status.validate_check({
        "required": True, "status": "attempted",
        "reason": "Qualifying collector executions were already recorded before finalization.",
        "collector_call_ids": ids[-20:], "skip_reason": "none",
    }, previous, snapshot, recorded["events"], limits=state["limits"], counts=state,
       remaining_seconds=0, now=timestamp)
    checkpoint = _audit_copy(checkpoint, state.get("redact_evidence", True))
    reconciliation = {
        "recorded_by": "server_reconciliation", "reconciled_at": timestamp,
        "reason": checkpoint["reason"], "application_status_interpreted": False,
        "qualifying_call_count": len(ids), "omitted_call_count": max(0, len(ids) - 20),
    }
    store.record(request_id, {"name": "record_current_check"}, checkpoint, "COMPLETED",
                 _json({"checkpoint": checkpoint, "reconciliation": reconciliation,
                        "notice": "Existing collection recorded by the server. "
                                  "Application status still requires evidence interpretation."}),
                 tool_type="current_check")
    state["current_check"] = checkpoint


def _record_runbook_requirement(request_id, state, value):
    """Audit the model's declaration of user scope, not incident evidence."""
    requirement = validate_arguments(assessment.RUNBOOK_SEARCH_SCHEMA, value)
    previous = state.get("runbook_search_requirement")
    if previous and previous["requested"] and not requirement["requested"]:
        raise ValueError("A declared user-requested runbook search cannot be downgraded "
                         "to bypass it. Search or retain the unperformed-search limitation.")
    requirement = _audit_copy(requirement, state.get("redact_evidence", True))
    if requirement != previous:
        store.record(request_id, {"name": "Runbook search requirement"}, requirement,
                     "COMPLETED", "Model-declared user scope; this is not evidence or a search execution.",
                     tool_type="control")
    state["runbook_search_requirement"] = requirement


def _finish_requested_runbook_search(request_id, state, decision, *, forced=False):
    requirement = state.get("runbook_search_requirement")
    if not requirement or not requirement.get("requested"):
        return decision
    saved = state.get("requested_rag_saved_assessment")
    if forced and saved and not decision.get("observations"):
        limitations = decision.get("missing_evidence", [])
        decision = deepcopy(saved)
        for limitation in limitations:
            if limitation not in decision["missing_evidence"] and len(decision["missing_evidence"]) < 10:
                decision["missing_evidence"].append(limitation)
    events = store.execution_summary(request_id)["events"]
    attempts = [event for event in events if event.get("tool_type") == "knowledge_search"
                and event.get("status") in {"COMPLETED", "FAILED"}]
    if attempts:
        if all(event.get("status") == "FAILED" for event in attempts):
            gap = "Requested runbook search was attempted but failed; no retrieved guidance was established."
            if gap not in decision["missing_evidence"]:
                decision["missing_evidence"] = [*decision["missing_evidence"][:9], gap]
        return decision
    useful = (not forced and not state.get("no_progress_finalization")
              and not state.get("finish_recovery_pending")
              and not state.get("time_budget_finish_pending")
              and state.get("model_turns", 0) <= _limit(state, "MAX_MODEL_TURNS") - 2
              and state.get("knowledge_searches", 0) < _limit(state, "MAX_RAG_SEARCHES")
              and state.get("remaining", 0) > _finalization_reserve(state))
    if useful and not state.get("requested_rag_finish_feedback"):
        state["requested_rag_finish_feedback"] = True
        state["requested_rag_saved_assessment"] = deepcopy(decision)
        raise ValueError(_request_prompt(state, "collector_tools/requested_rag_recovery.txt").strip())
    gap = ("Requested runbook search was not performed; the assessment uses collected "
           "incident evidence without retrieved runbook guidance.")
    if gap not in decision["missing_evidence"]:
        decision["missing_evidence"] = [*decision["missing_evidence"][:9], gap]
    prior = state.get("collection_notice", "")
    if gap not in prior:
        state["collection_notice"] = (prior + " " + gap).strip()
    if not state.get("requested_rag_gap_recorded"):
        store.record(request_id, {"name": "Requested runbook search"}, requirement, "PARTIAL",
                     _json({"gap": gap, "forced_finalization": forced,
                            "correction_offered": bool(state.get("requested_rag_finish_feedback")),
                            "searches_executed": 0}), tool_type="control")
        state["requested_rag_gap_recorded"] = True
    return decision


def _assessment_array_feedback(payload):
    """Identify both string-array errors together without echoing model content."""
    if not isinstance(payload, dict):
        return ""
    invalid = []
    for field in ("missing_evidence", "next_steps"):
        items = payload.get(field)
        if not isinstance(items, list) or any(not isinstance(item, str) for item in items):
            invalid.append(field)
    if not invalid:
        return ""
    return "\nAssessment format correction:\n" + _json({
        "invalid_fields": invalid,
        "expected": "Arrays of plain strings. Use [] when empty.",
        "format_example": {"missing_evidence": ["Evidence gap"], "next_steps": ["Follow-up action"]},
        "retry": "Resubmit the complete finish_investigation arguments with these fields corrected.",
    })


def _finish_current_check(request_id, state, decision, *, forced=False):
    """Preserve the assessment and reconcile collection before reporting a gap."""
    _reconcile_current_check(request_id, state)
    gap = _current_check_gap(state)
    if not gap:
        return _finish_requested_runbook_search(request_id, state, decision, forced=forced)
    useful = (state.get("model_turns", 0) < _limit(state, "MAX_MODEL_TURNS") - 1
              and state["execution_requests"] < _limit(state, "MAX_EXECUTION_REQUESTS")
              and state.get("remaining", 0) > 0 and not state.get("finish_recovery_pending"))
    pending = (state.get("current_check") or {}).get("status") != "skipped"
    if not forced and pending and useful and not state.get("current_check_finish_feedback"):
        state["current_check_finish_feedback"] = True
        raise ValueError("Current application check is unfinished. Use record_current_check to classify the request, then attempt recent application-outcome collection when required, or record a specific supported skip reason. Discovery/readiness/configuration alone do not satisfy this check. " + gap)
    prior = state.get("collection_notice", "")
    if gap not in prior:
        state["collection_notice"] = (prior + " " + gap).strip()
    if gap not in decision["missing_evidence"] and len(decision["missing_evidence"]) < 10:
        decision["missing_evidence"].append(gap)
    if not state.get("current_check_gap_recorded"):
        state["current_check_gap_recorded"] = True
        store.record(request_id, {"name": "record_current_check"}, {}, "PARTIAL",
                     _json({"checkpoint": state.get("current_check"), "gap": gap,
                            "forced_finalization": forced}), tool_type="current_check")
    return _finish_requested_runbook_search(request_id, state, decision, forced=forced)


def _discovery_progress(state):
    """Only accepted work or a checkpoint status change releases discovery recovery."""
    return [state.get("execution_requests", 0), len(state.get("knowledge_fingerprints", [])),
            state.get("raw_correlation_calls", 0),
            (state.get("current_check") or {}).get("status")]


def _investigation_progress_marker(state):
    """Track accepted work and newly supplied contracts, not tool-call syntax."""
    return _discovery_progress(state) + [
        *([state["evidence_reads"]] if "evidence_reads" in state else []),
        [[key, str(target.get("version", ""))]
         for key, target in sorted(state.get("catalog", {}).items())]]


def _discovery_recovery_active(state):
    marker = state.get("discovery_recovery_marker")
    return marker is not None and marker == _discovery_progress(state)


def _no_progress_recovery_active(state):
    return (state.get("no_progress_recovery") or {}).get("status") in {"offered", "attempted"}


def _offer_no_progress_recovery(request_id, state, deadline):
    """Offer at most one normal-budget tool turn; AI still chooses the action."""
    snapshot = state.get("investigation_context") or {}
    if snapshot.get("no_progress_recovery_version") != 1 or state.get("no_progress_recovery"):
        return False
    prompt = snapshot.get("no_progress_recovery_prompt") or {}
    section = str(prompt.get("text", "")).partition("[no_progress_recovery]")[2].strip()
    actions = sorted({tool["function"]["name"] for tool in _available_tools(state)}
                     - {"finish_investigation"})
    if (state.get("current_check") or {}).get("status") in {"attempted", "not_required"}:
        actions = [name for name in actions if name != "record_current_check"]
    reason = None
    if not section:
        reason = "No captured no-progress recovery instructions are available."
    elif state.get("model_turns", 0) > _limit(state, "MAX_MODEL_TURNS") - 2:
        reason = "Insufficient model turns for recovery plus finalization."
    elif _remaining(deadline) <= _finalization_reserve(state):
        reason = "No working time remains outside the finalization reserve."
    elif not actions:
        reason = "No remaining work action is offered under the existing budgets and scheduling."
    recovery = {
        "status": "skipped" if reason else "offered",
        "max_attempts": 1, "available_actions": actions,
        "stalled_turns": state.get("no_progress_turns", 0),
        "reason": reason or "Three turns made no accepted progress; offer one useful next action.",
    }
    state["no_progress_recovery"] = recovery
    if reason is None:
        state["no_progress_recovery_marker"] = deepcopy(_investigation_progress_marker(state))
        for key in ("next_turn_is_narration_correction", "next_turn_is_empty_recovery"):
            state.pop(key, None)
    store.record(request_id, {"name": "No-progress recovery opportunity"}, {}, "COMPLETED",
                 _json({**recovery, "notice": "Control decision only; no tool has run."}),
                 tool_type="control")
    return reason is None


def _available_tools(state):
    enabled = _current_check_enabled(state)
    investigation_tools = assessment.tools(include_current_check=enabled)
    if (enabled and state.get("current_check") is None and not state.get("finish_recovery_pending")
            and state.get("model_turns", 0) < _limit(state, "MAX_MODEL_TURNS") - 1):
        return [tool for tool in investigation_tools if tool["function"]["name"] == "record_current_check"]
    if state.get("investigation_context") and state.get("finish_recovery_pending"):
        return [tool for tool in investigation_tools
                if tool["function"]["name"] == "finish_investigation"]
    tools = _dispatcher_tools()
    if (state["discovery_calls"] >= _limit(state, "MAX_DISCOVERY_CALLS")
            or _discovery_recovery_active(state)):
        tools = [tool for tool in tools if tool["function"]["name"] != "list_collectors"]
    if state["execution_requests"] >= _limit(state, "MAX_EXECUTION_REQUESTS"):
        tools = [tool for tool in tools if tool["function"]["name"] != "execute_collector"]
    if not state["catalog"]:
        tools = [tool for tool in tools if tool["function"]["name"] == "list_collectors"]
    if state.get("investigation_context"):
        extra = investigation_tools
        if evidence_tools.available(state) and not _current_outcome_phase(state):
            extra.extend(evidence_tools.tools())
        if state.get("knowledge_searches", 0) >= _limit(state, "MAX_RAG_SEARCHES"):
            extra = [tool for tool in extra if tool["function"]["name"] != "search_knowledge"]
        raw_sources = any(source.get("evidence_type") == "raw-logs"
                          for source in state["investigation_context"].get("evidence", []))
        if (not raw_sources or state.get("raw_correlation_calls", 0) >= _limit(state, "MAX_RAW_CORRELATION_CALLS")
                or state.get("raw_correlation_remaining_seconds", 0) <= 0):
            extra = [tool for tool in extra if tool["function"]["name"] != "analyze_raw_logs"]
        if _current_outcome_phase(state):
            allowed = {"record_current_check", "finish_investigation"}
            if state["investigation_context"].get("investigation_priority") == "historical_then_current":
                # The initial automatic pass is independent. Resume additional raw
                # analysis after the checkpoint; allow RAG to obtain missing inputs.
                allowed.add("search_knowledge")
            elif (_raw_correlation_independent(state)
                    and not state.get("current_query_focus", {}).get("active")):
                allowed.add("analyze_raw_logs")
            extra = [tool for tool in extra if tool["function"]["name"] in allowed]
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


def _builtin_discovery_problems(definition):
    """Expose eligibility reasons, never hidden contracts, credentials or run details."""
    saved = registry.get_task(definition["name"])
    if saved is None:
        return ["No registration exists for this installed built-in collector."]
    problems = []
    if not saved.get("approved"):
        problems.append("Collector is not approved.")
    if not saved.get("enabled"):
        problems.append("Collector is disabled.")
    if saved.get("execution_policy") not in AI_POLICIES:
        problems.append("Execution policy does not permit AI collector requests.")
    for field in ("version", "task_kind", "artifact_type"):
        if str(saved.get(field)) != str(definition.get(field)):
            problems.append("Installed and registered " + field + " do not match.")
    if saved.get("arguments_schema") != definition.get("arguments_schema"):
        problems.append("Installed and registered argument schemas do not match.")
    return problems


def _discover(state, arguments):
    candidates = catalog()
    query = arguments["query"].strip().lower()
    terms = set(re.findall(r"\w+", query))
    definition = load_definitions().get(query)
    exact_builtin = definition if definition and definition.get("task_kind") == "collector" else None
    def score(key):
        target = candidates[key]
        return len(terms & set(re.findall(r"\w+", (target["name"] + " " + target["description"]).lower())))
    keys = sorted((key for key in candidates if not terms or score(key)),
                  key=lambda key: (-score(key), candidates[key]["name"].lower(), key))
    availability = None
    if exact_builtin is not None:
        problems = _builtin_discovery_problems(exact_builtin)
        keys = [key for key, target in candidates.items()
                if target["kind"] == "builtin" and target["name"] == query and not problems]
        if not keys and not problems:
            problems = ["The installed collector is not present in the eligible AI catalog."]
        availability = {"status": "UNAVAILABLE" if problems else "ELIGIBLE", "reasons": problems}
    metric_name_query = bool(re.fullmatch(r"[a-z_:][a-z0-9_:]*", query)
                             and ("_" in query or ":" in query))
    metric_metadata_query = bool(
        terms & {"metric", "metrics"}
        and terms & {"names", "labels", "types", "discover", "available", "list"})
    if exact_builtin is None and (metric_name_query or metric_metadata_query) and not any(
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
    if exact_builtin is not None:
        result.update(requested_collector=query, availability=availability)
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


def _deduplicate_skill_discovery_contracts(messages, discovery_ids, skill_data):
    """Remove only schemas already supplied by an identical activated skill contract."""
    supplied = {
        item["collector_id"]: item
        for item in (skill_data or {}).get("resolved_collector_contracts", [])
    }
    removed = 0
    for message in messages:
        if message.get("role") != "tool" or message.get("tool_call_id") not in discovery_ids:
            continue
        try:
            payload = json.loads(message["content"])
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("collectors"), list):
            continue
        changed = False
        for item in payload["collectors"]:
            if not isinstance(item, dict) or not isinstance(item.get("arguments_schema"), dict):
                continue
            contract = supplied.get(item.get("collector_id"))
            if contract is None or any(item.get(field) != contract.get(field) for field in
                                       ("version", "execution_policy", "arguments_schema")):
                continue
            item.pop("arguments_schema")
            item["argument_schema_source"] = "activated_skill_contract"
            changed = True
            removed += 1
        if changed:
            message["content"] = _json(payload)
    return removed


def _discovery_outline(text):
    """Keep collector identities while omitting contracts from an older model view."""
    try:
        result = json.loads(text)
    except (TypeError, ValueError):
        return None
    if not isinstance(result, dict) or not isinstance(result.get("collectors"), list):
        return None
    collectors = [{"collector_id": item.get("collector_id"), "name": item.get("name"),
                   "version": item.get("version")}
                  for item in result["collectors"] if isinstance(item, dict)]
    outline = {"collectors": collectors, "total_matches": result.get("total_matches"),
               "next_offset": result.get("next_offset"), "argument_schemas_omitted": True,
               "notice": "Older discovery contracts were condensed for this model turn. "
                         "Discover a focused collector again if its argument schema is needed."}
    for field in ("requested_collector", "availability"):
        if field in result:
            outline[field] = result[field]
    return _json(outline)


def _prometheus_argument_feedback(state, target, payload, error):
    """Describe a rejection; never repair or execute its arguments."""
    snapshot = state.get("investigation_context") or {}
    prompt = snapshot.get("prometheus_argument_recovery_prompt")
    names = {"prometheus-discover", "prometheus-query", "prometheus-query-range"}
    if (not isinstance(prompt, dict) or not isinstance(prompt.get("text"), str)
            or not target or target.get("kind") != "builtin"
            or target.get("name") not in names):
        return None
    arguments = payload.get("arguments") if isinstance(payload, dict) else None
    arguments = arguments if isinstance(arguments, dict) else {}
    operation = arguments.get("operation")
    if operation not in {"metric_names", "scoped_metric_names", "metric_details"}:
        operation = "query" if target["name"] != "prometheus-discover" else "unknown"
    category = (
        "duplicate_labels" if error.startswith("Repeated label names:") else
        "recent_scope" if error.startswith("Current-check")
            or "without historical offset/@" in error else
        "duplicate_request" if error.startswith("Duplicate collector/version/arguments") else
        "invalid_promql" if error.startswith("Invalid PromQL expression:") else
        "operation_fields" if error.startswith("prometheus-discover ") else
        "schema_or_contract"
    )
    key = target["name"] + ":" + operation + ":" + category
    counts = state.setdefault("prometheus_argument_rejection_counts", {})
    counts[key] = counts.get(key, 0) + 1
    schema = target["schema"]
    required = set(schema.get("required", []))
    forbidden = []
    if target["name"] == "prometheus-discover":
        required.update({
            "metric_names": ["metric_prefix"],
            "scoped_metric_names": ["label_filters"],
            "metric_details": ["metric_name"],
        }.get(operation, []))
        forbidden = {
            "metric_names": ["metric_name", "label_filters"],
            "scoped_metric_names": ["metric_name", "metric_prefix"],
            "metric_details": ["metric_prefix"],
        }.get(operation, [])
    feedback = {
        "status": "REJECTED",
        "collector_started": False,
        "collector": target["name"],
        "version": target["version"],
        "operation": operation,
        "category": category,
        "same_category_rejections": counts[key],
        "repeated": counts[key] >= 2,
        "validation_error": error[:2000],
        "schema_fields": sorted(schema.get("properties", {})),
        "required_fields": sorted(required),
        "forbidden_fields_for_operation": forbidden,
    }
    if _current_outcome_phase(state):
        required.update({"start_time", "end_time"}
                        if target["name"] == "prometheus-discover" else [])
        feedback["required_fields"] = sorted(required)
        workflow = current_status.workflow_context(
            snapshot, state.get("current_check"), [], store.now())
        if workflow:
            feedback["suggested_recent_window"] = workflow["suggested_recent_window"]
    feedback = _audit_copy(feedback, state.get("redact_evidence", True))
    state["prometheus_argument_recovery"] = feedback
    return feedback


def _clear_prometheus_argument_recovery(state, target):
    """Clear guidance after this collector completes successfully."""
    name = target.get("name")
    recovery = state.get("prometheus_argument_recovery")
    if recovery and recovery.get("collector") == name:
        state.pop("prometheus_argument_recovery", None)
    counts = state.get("prometheus_argument_rejection_counts", {})
    for key in list(counts):
        if key.startswith(str(name) + ":"):
            del counts[key]


def _validated_execution_arguments(target, arguments):
    """Reject invalid operation combinations before launching a collector."""
    checked = validate_arguments(target["schema"], arguments)
    if target["kind"] != "builtin":
        return checked
    name = target["name"]
    if name == "prometheus-discover":
        operation = checked["operation"]
        labels = [item["label"] for item in checked.get("label_filters", [])]
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        multiservice = str(target.get("version")) == "3"
        if duplicates and not multiservice:
            raise ValueError(
                "Repeated label names: " + ", ".join(duplicates) + ". "
                "Filters are combined with AND; each label may appear once. "
                "Use separate calls for different service values, or one "
                "shared scope supported by observed labels. No collector ran."
            )
        groups = {}
        if multiservice:
            for item in checked.get("label_filters", []):
                groups.setdefault(item["label"], set()).add(item["value"])
            if "__name__" in groups:
                raise ValueError("prometheus-discover label_filters cannot override __name__; use metric_name.")
            if "label_filters" in checked:
                checked["label_filters"] = [
                    {"label": label, "value": value}
                    for label in sorted(groups)
                    for value in sorted(groups[label])
                ]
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
        elif operation == "scoped_metric_names":
            filters = checked.get("label_filters", [])
            nonempty_scope = (
                any(all(value != "" for value in values) for values in groups.values())
                if multiservice else any(item["value"] for item in filters))
            if ("metric_name" in checked or "metric_prefix" in checked or not filters
                    or not nonempty_scope
                    or any(item["label"] == "__name__" for item in filters)):
                if multiservice:
                    raise ValueError("prometheus-discover scoped_metric_names requires exact label_filters with at least one label group whose alternatives are all nonempty; omit metric_name/metric_prefix and do not filter __name__.")
                raise ValueError("prometheus-discover scoped_metric_names requires unique exact label_filters with at least one nonempty value; omit metric_name/metric_prefix and do not filter __name__.")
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
                "prometheus-discover is not PromQL and metric discovery is disabled. "
                "Use exact metric names, types and labels from an applicable skill contract "
                "or saved evidence with an eligible query collector. Report missing metric "
                "information rather than inventing names or requesting metric discovery."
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

    def __init__(self, message, preparation=None):
        super().__init__(message)
        self.preparation = preparation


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


def _prepared_correlations(reports, aliases, limit, *, chains_only=False):
    """Prioritize whole AI-selected chains; every admitted claim keeps its rows."""
    result = {"reports": [], "omitted_chains": 0, "omitted_claims": 0,
              "omitted_reports": len(reports), "omitted_gap_items": 0,
              "notice": "AI interpretations are provisional. Omitted chains or records are unreviewed in this view, not absent from saved evidence. Coverage describes saved raw records, not all infrastructure logs."}
    size = lambda value: len(_json(value))
    prepared = []
    for index, report in enumerate(reports, 1):
        decision = report.get("assessment")
        chains = raw_correlation.correlation_packets(report)
        claims = raw_correlation.claim_packets(decision, report.get("supporting_records", [])) if decision else []
        gaps = {field: list((decision or {}).get(field, [])) for field in ("missing_evidence", "next_steps")}
        gaps["correlation_limitations"] = list(report.get("correlation_limitations", []))
        gap_count = sum(len(values) for values in gaps.values())
        result["omitted_chains"] += len(chains)
        result["omitted_claims"] += len(claims)
        result["omitted_gap_items"] += gap_count
        coverage = {key: value for key, value in report.get("coverage", {}).items()
                    if isinstance(value, (int, float, bool, str))}
        coverage["excluded_incident_windows"] = len(report.get("coverage", {}).get("excluded_incident_windows", []))
        item = {"analysis": index, "model": report.get("model"), "status": report.get("status"),
                "windows": report.get("windows", []), "coverage": coverage,
                "next_cursor": report.get("next_cursor"),
                "correlations": [], "findings": [], "supporting_records": [],
                "missing_evidence": [], "correlation_limitations": [], "next_steps": [],
                "omitted_chains": len(chains), "omitted_claims": len(claims),
                "omitted_gap_items": gap_count}
        if "validation_scope" in report:
            item["validation_scope"] = deepcopy(report["validation_scope"])
        if report.get("continuation_policy_version") == 1:
            for field in ("model_invoked", "selection_outcome",
                          "linked_incident_windows", "continuation_arguments"):
                if field in report:
                    item[field] = deepcopy(report[field])
        for field in ("error", "notice"):
            if report.get(field):
                item[field] = str(report[field])[:500]
                if len(str(report[field])) > 500:
                    item[field + "_omitted_chars"] = len(str(report[field])) - 500
        prepared.append({"item": item, "chains": chains, "claims": claims, "gaps": gaps})

    def admit(item, field=None, candidate=None, records=(), counter=None):
        # Mutate and restore only projection lists, never saved report/raw rows.
        is_new = not any(existing is item for existing in result["reports"])
        if is_new:
            result["reports"].append(item)
            result["omitted_reports"] -= 1
        previous_rows = item["supporting_records"]
        if field:
            item[field].append(candidate)
        if counter:
            result[counter] -= 1
            item[counter] -= 1
        if records:
            by_label = {row["evidence_ref"]: row for row in previous_rows}
            for row in records:
                visible = _raw_model_context(row, aliases)
                by_label[visible["evidence_ref"]] = visible
            item["supporting_records"] = list(by_label.values())
        if size(result) <= limit:
            return True
        if field:
            item[field].pop()
        if counter:
            result[counter] += 1
            item[counter] += 1
        item["supporting_records"] = previous_rows
        if is_new:
            result["reports"].pop()
            result["omitted_reports"] += 1
        return False

    def rounds(field):
        # Round robin avoids exhausting the budget on the first analysis.
        for position in range(max((len(entry[field]) for entry in prepared), default=0)):
            for entry in prepared:
                if position < len(entry[field]):
                    yield entry["item"], entry[field][position]

    # Admit all possible complete chains before general status summaries.
    # A report's windows, coverage, status and omission counts travel with it.
    for item, packet in rounds("chains"):
        chain = packet["chain"]
        candidate = {**chain, "events": [
            {**event, "reference": aliases[event["reference"]]} for event in chain["events"]]}
        admit(item, "correlations", candidate, packet["records"], "omitted_chains")
    if chains_only:
        for entry in prepared:
            admit(entry["item"])
        result["reports"].sort(key=lambda item: item["analysis"])
        return result
    # Preserve material gaps before supplementary claims; next steps are last.
    for field in ("missing_evidence", "correlation_limitations"):
        for entry in prepared:
            for text in entry["gaps"][field]:
                admit(entry["item"], field, text, counter="omitted_gap_items")
    for item, packet in rounds("claims"):
        claim = packet["claim"]
        candidate = {"section": packet["section"], "text": claim["text"],
                     "references": [aliases[ref] for ref in claim["references"]]}
        admit(item, "findings", candidate, packet["records"], "omitted_claims")
    for entry in prepared:
        for text in entry["gaps"]["next_steps"]:
            admit(entry["item"], "next_steps", text, counter="omitted_gap_items")
    # Even analyses whose packets do not fit can contribute bounded coverage.
    for entry in prepared:
        admit(entry["item"])
    result["reports"].sort(key=lambda item: item["analysis"])
    return result


def _correlation_tool_reply(report, aliases):
    """The full report is added once through prepared context, not repeated in chat."""
    reply = {"kind": "raw_log_correlation", "status": report.get("status"),
                  "coverage": _raw_model_context(report.get("coverage"), aliases), "next_cursor": report.get("next_cursor"),
                  "error": report.get("error"),
                  "notice": report.get("notice", "See raw_log_correlation in the prepared incident context for findings and supporting raw events.")}
    if report.get("continuation_policy_version") == 1:
        reply["windows"] = report.get("windows", [])
        for field in ("model_invoked", "selection_outcome",
                      "linked_incident_windows", "continuation_arguments"):
            if field in report:
                reply[field] = report[field]
    if "validation_scope" in report:
        reply["validation_scope"] = report["validation_scope"]
    return _json(reply)


def _correct_raw_chain(request_id, state, report, parsed, raw_response,
                       validated, supplied, model, context_length,
                       max_tokens, deadline, analysis_started):
    """Attempt one audited correction using only records the AI already cited."""
    snapshot = state["investigation_context"]
    aliases = state["evidence_aliases"]
    policy = snapshot.get("raw_correlation_correction_policy") or {}
    prompt = snapshot.get("raw_correlation_correction_prompt") or {}
    correction = {"status": "SKIPPED", "attempts": 0,
                  "initial_validation_issues": _audit_copy(
                      validated["validation_issues"], state.get("redact_evidence", True))}
    report["correction"] = correction

    def remaining_timeout():
        return min(
            config.LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS,
            state["raw_correlation_remaining_seconds"] - (time.monotonic() - analysis_started),
            deadline - time.monotonic() - _finalization_reserve(state))

    if policy.get("version") != 1 or policy.get("max_calls_per_batch") != 1 or not prompt.get("text"):
        correction["reason"] = "The saved request has no supported correction policy and prompt."
        return validated
    store.raise_if_stopped(request_id)
    if state.get("raw_correlation_calls", 0) >= _limit(state, "MAX_RAW_CORRELATION_CALLS"):
        correction["reason"] = "No raw-log model-call capacity remains."
        return validated
    if remaining_timeout() <= 0:
        correction["reason"] = "No raw-log working time remains after retaining finalization time."
        return validated
    context = raw_correlation.correction_context(parsed, aliases, supplied)
    if context is None:
        correction["reason"] = "No usable single rejected chain cites at least two available original records."
        return validated
    context.update(windows=report["windows"], original_batch_coverage=report["coverage"],
                   initial_validation_issues=correction["initial_validation_issues"],
                   selection_scope="originally_cited_records_only")
    data = _raw_model_context(context, aliases)
    data["event_index"] = raw_correlation.event_index(data["records"])
    labels = [row["evidence_ref"] for row in data["records"]]
    schema = raw_correlation.response_schema(4, allowed_labels=labels)
    raw_skill_instructions, raw_skill_data = skill_runtime.raw_log_model_context(state.get("rawlog_skills_snapshot"))
    skill_suffix = "\n" + raw_skill_instructions if raw_skill_instructions else ""
    system = prompt["text"] + skill_suffix + "\nOutput JSON schema:\n" + _json(schema)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": _json(data)}]
    budget = context_length - max_tokens
    estimated = _input_tokens(messages, [], model)
    if estimated > budget:
        correction["reason"] = "The complete correction input exceeds its model input budget."
        return validated
    if remaining_timeout() <= 0:
        correction["reason"] = "Correction preparation exhausted remaining working time."
        return validated
    protected = str(_audit_copy(raw_response, state.get("redact_evidence", True)))
    preview = protected[:8000]
    correction["initial_output_diagnostics"] = {
        "preview": preview, "protected_output_chars": len(protected),
        "retained_chars": len(preview), "omitted_chars": len(protected) - len(preview),
        "truncated": len(protected) > len(preview),
        "protected_output_sha256": sha256(protected.encode("utf-8")).hexdigest(),
        "sensitive_value_redaction_enabled": state.get("redact_evidence", True)}
    correction["input_record_count"] = len(context["records"])
    correction["status"] = "PREPARING"
    invocation_id = None
    metadata = {}
    error = None
    corrected_response = None
    started = time.monotonic()
    try:
        info = {"policy_version": "rca-raw-correction-v1", "purpose": "correction",
                "estimated_input_tokens": estimated, "reserved_output_tokens": max_tokens,
                "input_budget_tokens": budget, "context_length_tokens": context_length,
                "selection_scope": "originally_cited_records_only",
                "input_record_count": len(context["records"]),
                "original_batch_coverage": report["coverage"], "windows": report["windows"],
                "visible_evidence_labels": labels,
                "system_prompt_sha256": sha256(system.encode("utf-8")).hexdigest()}
        if raw_skill_data is not None:
            info["raw_log_skill_context"] = {**raw_skill_data, "instruction_chars": len(raw_skill_instructions)}
        metadata["context_preparation"] = info
        invocation_id = store.begin_invocation(request_id, "raw_log_correlation", {
            **redact_audit_metadata(store.settings_snapshot()),
            "model": model, "investigation_model": state.get("model"),
            "purpose": "correction", "tool_call_id": report["call_id"],
            "rawlog_correlation_model": model,
            "LH_LLM_RAWLOG_CORRELATION_MODEL": model,
            "LH_LLM_RAWLOG_CORRELATION_CONTEXT_LENGTH": context_length,
            "LH_LLM_RAWLOG_CORRELATION_MAX_TOKENS": max_tokens,
            "LH_LLM_RAWLOG_CORRELATION_TIMEOUT_SECONDS": state.get("rawlog_correlation_timeout_seconds"),
            "mode": state.get("mode"), "effective_limits": state["limits"],
            "correction_policy": policy,
            "finalization_reserve_seconds": _finalization_reserve(state),
        }, config.LH_LLM_PROVIDER)
        correction["invocation_id"] = invocation_id
        store.record_evidence_view(request_id, report["call_id"], invocation_id,
            "raw_log_correlation_input", _json(context), messages[-1]["content"],
            len(messages[-1]["content"]), info)
        timeout = remaining_timeout()
        if timeout <= 0:
            raise TimeoutError("Correction preparation exhausted remaining working time.")
        correction["timeout_seconds"] = timeout
        state["raw_correlation_calls"] = state.get("raw_correlation_calls", 0) + 1
        correction["attempts"] = 1
        correction["status"] = "RUNNING"
        store.invocation_dispatch(invocation_id, timeout)
        _publish_progress(request_id, state, "waiting_for_raw_correlation", deadline=deadline,
                          model_timeout=timeout, raw_timeout=max(0,
                              state["raw_correlation_remaining_seconds"]
                              - (time.monotonic() - analysis_started)),
                          detail="Correcting an invalid raw-log chain using its cited original records.")
        dispatched = time.monotonic()
        corrected_response = get_llm_client().explain_collector_evidence(
            messages, timeout=timeout, audit_callback=metadata.update,
            response_schema=schema, model=model, context_length=context_length,
            max_tokens=max_tokens, cancel_check=lambda: store.raise_if_stopped(request_id))
        store.raise_if_stopped(request_id)
        if time.monotonic() - dispatched > timeout or remaining_timeout() <= 0:
            raise TimeoutError("Raw-log correction exceeded its remaining call or working-time budget.")
        value = str(redact(corrected_response)).strip()
        if value.startswith("```") and value.endswith("```"):
            value = value.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        corrected = raw_correlation.validate_response_parts(
            json.loads(value), aliases, context["records"], 4)
        correction["validation_issues"] = _audit_copy(
            corrected["validation_issues"], state.get("redact_evidence", True))
        correction["validated_chain_count"] = len(corrected["correlations"])
        if corrected["correlations"]:
            correction["status"] = "COMPLETED"
            return corrected
        error = "The correction produced no valid identifier chain; the original partial result is retained."
        correction.update(status="NO_VALID_CHAIN", reason=error)
    except store.RequestStopped:
        error = "Stopped by user."
        correction.update(status="CANCELLED", reason=error)
        raise
    except Exception as exc:
        error = str(_audit_copy(str(exc), state.get("redact_evidence", True)))
        correction.update(status="FAILED", reason=error)
    finally:
        elapsed = time.monotonic() - started
        correction["duration_seconds"] = round(elapsed, 3)
        if corrected_response is not None:
            protected = str(_audit_copy(str(corrected_response), state.get("redact_evidence", True)))
            preview = protected[:8000]
            correction["output_diagnostics"] = {
                "preview": preview, "protected_output_chars": len(protected),
                "retained_chars": len(preview), "omitted_chars": len(protected) - len(preview),
                "truncated": len(protected) > len(preview),
                "protected_output_sha256": sha256(protected.encode("utf-8")).hexdigest(),
                "sensitive_value_redaction_enabled": state.get("redact_evidence", True)}
        if invocation_id:
            store.finish_invocation(invocation_id, elapsed * 1000, error,
                                    redact_audit_metadata(metadata))
    return validated


def _raw_continuation_feedback(state, arguments):
    """Describe an invalid continuation without changing or executing its arguments."""
    snapshot = state.get("investigation_context") or {}
    if (snapshot.get("raw_continuation_recovery_version") != 1
            or not isinstance(arguments, dict) or len(arguments) <= 1):
        return None
    continuation = arguments.get("continuation")
    if (not isinstance(continuation, str)
            or continuation not in state.get("raw_correlation_continuations", {})):
        return None
    counts = state.setdefault("raw_continuation_rejection_counts", {})
    counts[continuation] = counts.get(continuation, 0) + 1
    return {
        "category": "continuation_with_extra_fields", "collector_started": False,
        "required_arguments": {"continuation": continuation},
        "forbidden_fields": sorted(key for key in arguments if key != "continuation"),
        "same_error_count": counts[continuation],
        "repeated": counts[continuation] > 1,
        "instruction": (
            "Repeated invalid continuation: do not resend incident_labels, windows or any other field. "
            if counts[continuation] > 1 else "") +
            "Send required_arguments exactly. The saved continuation already identifies "
            "the source selection and time window. No raw-log model call was started.",
    }


def _analyze_raw_logs(request_id, state, arguments, deadline):
    """Analyze immutable raw evidence with one bounded, audited reasoning invocation."""
    snapshot = state["investigation_context"]
    aliases = state["evidence_aliases"]
    if _refresh_current_query_focus(request_id, state)["active"]:
        raise ValueError("Current-query focus is active: use a supplied eligible application-outcome "
                         "collector contract, or discover a missing contract, and collect recent outcomes "
                         "or record a supported blocker. Additional attached raw-log analysis is temporarily "
                         "deferred; no raw-log model call was started.")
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
        state.get("raw_continuation_rejection_counts", {}).pop(checked["continuation"], None)
    scope = raw_correlation.define_windows(snapshot, aliases, scope_args)
    fingerprint = raw_correlation.scope_fingerprint(snapshot, scope)
    if "continuation" in checked and saved["fingerprint"] != fingerprint:
        raise ValueError("The continuation does not match the saved evidence and windows.")
    batch_key = fingerprint + ":" + str(cursor)
    semantic_key = raw_correlation.semantic_selection_key(snapshot, scope, cursor)
    previous = state.get("raw_correlation_results", {}).get(batch_key)
    if previous is None:
        previous = state.get("raw_correlation_semantic_results", {}).get(semantic_key)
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
    raw_response = None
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
    if snapshot.get("raw_correlation_continuation_policy_version") == 1:
        report["continuation_policy_version"] = 1
        report["model_invoked"] = False
    try:
        selection = raw_correlation.select_records(snapshot, aliases, scope)
        report["coverage"] = selection["coverage"]
        prompt = snapshot.get("raw_correlation_prompt")
        if not isinstance(prompt, dict) or not isinstance(prompt.get("text"), str):
            raise ValueError("This saved request has no raw-log correlation prompt. Start a new RCA request.")
        format_version = snapshot.get("raw_correlation_format_version", 1)
        schema = raw_correlation.response_schema(format_version)
        report["format_version"] = format_version
        raw_skill_instructions, raw_skill_data = skill_runtime.raw_log_model_context(state.get("rawlog_skills_snapshot"))
        skill_suffix = "\n" + raw_skill_instructions if raw_skill_instructions else ""
        system = prompt["text"] + skill_suffix + "\nOutput JSON schema:\n" + _json(schema)
        prior = _prepared_correlations(state.get("raw_correlation_reports", []), aliases,
                                       max(768, min(6000, budget)))
        # Reserve most of the input budget for new original events.
        while _input_tokens([{"role": "system", "content": system},
                             {"role": "user", "content": _json({"prior_analysis": prior})}], [], model) > budget // 2:
            if not prior.get("reports"):
                break  # The complete-message budget below decides whether events fit.
            prior = {
                **prior, "reports": [],
                "omitted_reports": len(state.get("raw_correlation_reports", [])),
                "omitted_chains": prior.get("omitted_chains", 0) + sum(
                    len(item.get("correlations", [])) for item in prior.get("reports", [])),
                "omitted_claims": prior.get("omitted_claims", 0) + sum(
                    len(item.get("findings", [])) for item in prior.get("reports", [])),
                "omitted_gap_items": prior.get("omitted_gap_items", 0) + sum(
                    len(item.get(field, [])) for item in prior.get("reports", [])
                    for field in ("missing_evidence", "correlation_limitations", "next_steps")),
                "notice": "Earlier AI findings and chains omitted to preserve room for raw events; saved evidence is retained.",
            }
        carried = [row for item in prior.get("reports", []) for row in item["supporting_records"]]
        reverse_aliases = {label: ref for ref, label in aliases.items()}
        carried_canonical = [{**row, "evidence_ref": reverse_aliases[row["evidence_ref"]]} for row in carried]
        def schema_for(payload):
            labels = [aliases[row["evidence_ref"]] for row in payload["records"]]
            labels.extend(row["evidence_ref"] for row in carried)
            return raw_correlation.response_schema(format_version, allowed_labels=labels)
        def messages(payload):
            data = _raw_model_context(payload, aliases)
            data["prior_analysis"] = prior
            if format_version == 4:
                data["event_index"] = raw_correlation.event_index(data["records"])
            constrained_system = prompt["text"] + skill_suffix + "\nOutput JSON schema:\n" + _json(schema_for(payload))
            return [{"role": "system", "content": constrained_system}, {"role": "user", "content": _json(data)}]
        def fits(payload):
            remaining = min(_remaining(deadline), state["raw_correlation_remaining_seconds"] - (time.monotonic() - started))
            if remaining <= 0:
                raise TimeoutError("Raw-log preparation exhausted its shared budget or investigation working time; the finalization reserve is retained.")
            return _input_tokens(messages(payload), [], model) <= budget
        batch = raw_correlation.make_batch(selection, cursor, fits)
        report["coverage"] = batch["coverage"]
        if not batch["records"]:
            report["status"] = "COMPLETED"
            report["notice"] = ("No raw records were supplied to AI. Review excluded windows, timestamps and oversized-record counts.")
            if report.get("continuation_policy_version") == 1:
                report["status"] = "PARTIAL"
                report["linked_incident_windows"] = scope["incident_windows"]
                if selection["coverage"]["eligible_records"] == 0:
                    report["selection_outcome"] = "no_eligible_records"
                    report["notice"] = (
                        "No selected saved raw records match the requested windows. "
                        "No correlation model was invoked. Compare the requested windows "
                        "with linked_incident_windows and earlier report continuations. "
                        "Changing the window cannot fetch current logs. This result "
                        "does not establish that infrastructure logs or errors are absent.")
                else:
                    report["selection_outcome"] = "no_admitted_records"
                    report["notice"] = (
                        "Eligible saved raw records exist, but no complete record was "
                        "admitted within the input budget. No correlation model was "
                        "invoked. Review oversized-record counts and any continuation; "
                        "do not interpret this as absent logs or successful correlation.")
        else:
            schema = schema_for(batch)
            model_messages = messages(batch)
            system = model_messages[0]["content"]
            info = {"policy_version": f"rca-raw-correlation-v{format_version}",
                    "estimated_input_tokens": _input_tokens(model_messages, [], model),
                    "reserved_output_tokens": max_tokens, "input_budget_tokens": budget,
                    "context_length_tokens": context_length,
                    "coverage": batch["coverage"], "windows": batch["windows"],
                    "visible_evidence_labels": [aliases[row["evidence_ref"]] for row in batch["records"]]
                        + [row["evidence_ref"] for row in carried],
                    "system_prompt_sha256": sha256(system.encode("utf-8")).hexdigest(),
                    "preparation_ms": round((time.monotonic() - started) * 1000, 3)}
            if raw_skill_data is not None:
                info["raw_log_skill_context"] = {**raw_skill_data, "instruction_chars": len(raw_skill_instructions)}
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
                "finalization_reserve_seconds": _finalization_reserve(state),
            }, config.LH_LLM_PROVIDER)
            store.record_evidence_view(request_id, event_id, invocation_id, "raw_log_correlation_input",
                _json(selection), model_messages[-1]["content"], len(model_messages[-1]["content"]), info)
            timeout = min(_remaining(deadline) - _finalization_reserve(state),
                          state["raw_correlation_remaining_seconds"] - (time.monotonic() - started),
                          config.LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS)
            if timeout <= 0:
                raise TimeoutError("Raw-log preparation exhausted its shared budget or investigation working time; the finalization reserve is retained.")
            state["raw_correlation_calls"] = state.get("raw_correlation_calls", 0) + 1
            store.invocation_dispatch(invocation_id, timeout)
            _publish_progress(request_id, state, "waiting_for_raw_correlation", deadline=deadline,
                              model_timeout=timeout, raw_timeout=max(0,
                                  state["raw_correlation_remaining_seconds"] - (time.monotonic() - started)))
            if report.get("continuation_policy_version") == 1:
                report["model_invoked"] = True
            response = get_llm_client().explain_collector_evidence(
                model_messages, timeout=timeout, audit_callback=metadata.update,
                response_schema=schema, model=model,
                context_length=context_length, max_tokens=max_tokens,
                cancel_check=lambda: store.raise_if_stopped(request_id))
            raw_response = str(response)
            # Count bounded late responses as failures; they must not evade request deadlines.
            if time.monotonic() - started > state["raw_correlation_remaining_seconds"]:
                raise TimeoutError("Raw-log correlation exhausted its shared time budget.")
            _remaining(deadline)
            value = str(redact(response)).strip()
            if value.startswith("```") and value.endswith("```"):
                value = value.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            supplied = batch["records"] + carried_canonical
            parsed = json.loads(value)
            validated = raw_correlation.validate_response_parts(
                parsed, aliases, supplied, format_version)
            if (format_version == 4 and not validated["correlations"]
                    and any(issue["location"].startswith("correlations")
                            for issue in validated["validation_issues"])
                    and snapshot.get("raw_correlation_correction_policy", {}).get("version") == 1):
                store.finish_invocation(
                    invocation_id, (time.monotonic() - started) * 1000,
                    None, redact_audit_metadata(metadata))
                invocation_id = None
                validated = _correct_raw_chain(
                    request_id, state, report, parsed, raw_response,
                    validated, supplied, model, context_length,
                    max_tokens, deadline, started)
            decision = validated["assessment"]
            refs = set()
            if decision is not None:  # Formats 1/2 retain their saved assessment contract.
                refs = {ref for field in ("observations", "hypotheses", "contradictions", "conclusion")
                        for claim in ([decision[field]] if field == "conclusion" else decision[field])
                        for ref in claim["references"]}
            refs.update(event["reference"] for chain in validated["correlations"] for event in chain["events"])
            by_ref = {row["evidence_ref"]: row for row in supplied if row["evidence_ref"] in refs}
            issues = validated["validation_issues"]
            report.update(status="PARTIAL" if issues else "COMPLETED", assessment=decision,
                          validation_issues=issues,
                          correlations=validated["correlations"],
                          correlation_limitations=validated["correlation_limitations"],
                          supporting_records=list(by_ref.values()))
            if issues:
                correction_notice = (
                    "A bounded correction was attempted; review correction details."
                    if report.get("correction", {}).get("attempts") else
                    "No model retry was made.")
                report["notice"] = (f"Excluded {len(issues)} invalid model components; valid findings and chains are retained. "
                                    "Review validation_issues in RCA History. " + correction_notice)
            elif format_version in {3, 4}:
                report["notice"] = ("Chain-only raw-log analysis: the reasoning stage writes the assessment from "
                                    "validated links and supporting original records. Identifier validation does not prove causal interpretation; review coverage and uncertainties.")
        # Continuations are request-owned capabilities; a model cannot choose an arbitrary offset.
        if batch["next_cursor"] is not None:
            next_cursor = "C" + str(len(state.setdefault("raw_correlation_continuations", {})) + 1)
            state["raw_correlation_continuations"][next_cursor] = {
                "arguments": scope_args, "cursor": batch["next_cursor"], "fingerprint": fingerprint}
            report["next_cursor"] = next_cursor
            if report.get("continuation_policy_version") == 1:
                report["continuation_arguments"] = {"continuation": next_cursor}
    except store.RequestStopped:
        report.update(status="CANCELLED", error="Stopped by user.", notice="Raw-log analysis stopped; saved inputs remain available.")
        raise
    except Exception as exc:
        report["error"] = str(redact(str(exc)))
        report["notice"] = "Raw-log analysis failed; saved input records remain available. No collector was run."
    finally:
        if raw_response is not None and (report.get("validation_issues") or report.get("error")):
            protected = str(_audit_copy(raw_response, state.get("redact_evidence", True)))
            preview = protected[:8000]
            report["rejected_output_diagnostics"] = {
                "preview": preview, "protected_output_chars": len(protected),
                "retained_chars": len(preview), "omitted_chars": len(protected) - len(preview),
                "truncated": len(protected) > len(preview),
                "protected_output_sha256": sha256(protected.encode("utf-8")).hexdigest(),
                "sensitive_value_redaction_enabled": state.get("redact_evidence", True)}
        # Validation errors can contain model-provided text and follow the same audit policy.
        if report.get("validation_issues"):
            report["validation_issues"] = _audit_copy(report["validation_issues"], state.get("redact_evidence", True))
        elapsed = time.monotonic() - started
        state["raw_correlation_remaining_seconds"] = max(
            0, state["raw_correlation_remaining_seconds"] - elapsed)
        report["duration_seconds"] = round(elapsed, 3)
        if invocation_id:
            store.finish_invocation(invocation_id, elapsed * 1000, report.get("error"),
                                    redact_audit_metadata(metadata))
        if snapshot.get("raw_correlation_interpretation_policy_version") == 1:
            chains = report.get("correlations")
            checked = (
                report.get("format_version") in {2, 3, 4}
                and isinstance(chains, list))
            report["validation_scope"] = {
                "identifier_checks": (
                    "PASSED" if checked and chains else
                    "NO_VALID_CHAIN" if checked else "NOT_EVALUATED"),
                "validated_chain_count": len(chains) if checked else 0,
                "causal_interpretation_verified": False,
                "limitation_claims_verified": False,
            }
        store.record(request_id, {"name": "analyze_raw_logs"}, {}, report["status"],
                     _json(report), call_id=event_id, tool_type="raw_correlation")
        state.setdefault("raw_correlation_results", {})[batch_key] = len(state.setdefault("raw_correlation_reports", []))
        state.setdefault("raw_correlation_semantic_results", {})[semantic_key] = len(state["raw_correlation_reports"])
        state["raw_correlation_reports"].append(report)
        if not store.is_stopped(request_id):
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
        if view.get("event", {}).get("tool_type") == "evidence_read":
            # Only the outer record envelopes are server-authored. File fields
            # may themselves contain arbitrary IDs or citation-shaped strings.
            for record in payload.get("records", []):
                add(record)
            continue
        add(payload)
        for chunk in payload.get("chunks", []):
            add(chunk)
            for duplicate in chunk.get("duplicate_sources", []) if isinstance(chunk, dict) else []:
                add(duplicate)
    return sorted(labels)


def _correlation_keys(view):
    keys = set()
    for report in view.get("reports", []):
        occurrences = {}
        for chain in report.get("correlations", []):
            text = _json(chain)
            occurrences[text] = occurrences.get(text, 0) + 1
            keys.add((report["analysis"], text, occurrences[text]))
    return keys


def _decision_minimums(snapshot, events, aliases, reports, ceiling, correlation_limit):
    """Project saved evidence without ranking services or choosing a diagnosis."""
    candidates = set(current_status.decision_collection_calls(snapshot, events, store.now()))
    views, audit = {}, {"version": 1, "scope": "saved_evidence_only", "application_results": {}}
    for event in events:
        key = event["call_id"]
        if key not in candidates:
            continue
        text = decision_evidence_view(event["evidence"], ceiling, aliases, call_id=key)
        audit["application_results"][key] = {
            "evidence_label": (aliases or {}).get("collector:" + key),
            "protected": text is not None,
            "minimum_chars": len(text) if text is not None else None,
            "reason": ("All saved data retained, or matrix sampled with every series/label retained."
                       if text is not None else
                       "No complete bounded result/all-series matrix projection fits the configured result ceiling."),
        }
        if text is not None:
            views[key] = text
    core = (_prepared_correlations(reports, aliases, correlation_limit, chains_only=True)
            if reports else None)
    keys = _correlation_keys(core) if core else set()
    available = sum(len(report.get("correlations", [])) for report in reports or [])
    protected_count = sum(len(item.get("correlations", []))
                          for item in (core or {}).get("reports", []))
    audit["raw_log_chains"] = {
        "available": available, "protected": protected_count,
        "outside_protected_core": available - protected_count,
        "minimum_chars": len(_json(core)) if keys else 0,
        "supporting_evidence_labels": sorted({row["evidence_ref"]
            for item in (core or {}).get("reports", [])
            for row in item.get("supporting_records", [])}),
        "selection": "Existing round-robin order of AI-selected complete chains within the configured ceiling.",
    }
    return views, core if keys else None, audit


def _fit_evidence_type_guidance(snapshot, context, views, make_messages, messages,
                                estimated, tools, budget, model):
    """Use only spare input tokens. Never shrink evidence to fit authored advice."""
    visible = {item["evidence_id"] for item in context.get("evidence", []) if item.get("evidence_id")}
    for view in views:
        if view["event"].get("tool_type") == "evidence_read":
            # Only server-authored envelopes can scope guidance, never nested file fields.
            page = json.loads(view["text"])
            for key in ("sources", "records"):
                visible.update(row["evidence_id"] for row in page.get(key, []) if row.get("evidence_id"))

    entries = investigation_context.evidence_type_guidance(snapshot, visible)
    # Try the full set first. If necessary, fit a prefix of the shortest complete
    # entries so one long definition cannot prevent smaller revisions from fitting.
    entries.sort(key=lambda entry: len(_json(entry)))
    low, high = 0, len(entries)
    count = high
    while low < high and estimated < budget:
        candidate = make_messages(context, views, guidance=entries[:count])
        cost = _input_tokens(candidate, tools, model)
        if cost <= budget:
            messages, estimated, low = candidate, cost, count
        else:
            high = count - 1
        count = (low + high + 1) // 2

    included = [item["applies_to"] for item in entries[:low]]
    omitted = [item["applies_to"] for item in entries[low:]]
    metadata = {
        "included_revisions": len(included), "included_source_groups": included,
        "omitted_revisions": len(omitted), "omitted_for_budget": omitted,
        "unavailable_sources": sorted(visible.difference(*included, *omitted)),
    }
    return messages, estimated, entries[:low], metadata


def _prepare_model_inputs(snapshot, events, aliases, make_messages, tools, budget, drop_history=None,
                          model=None, context_length=None, max_tokens=None, correlation_reports=None,
                          shrink_ledger=None, shrink_discovery=None, shrink_rejections=None,
                          shrink_reasoning=None):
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
    for event in events:
        if event.get("tool_type") == "evidence_read":
            key = event["call_id"]
            limits[key] = min(ceiling, (snapshot or {}).get("evidence_tools", {}).get("max_result_chars", ceiling))
            # A saved read can collapse to an explicit omission before losing
            # required application measurements or validated correlation chains.
            floors[key] = min(limits[key], 64)
            weights[key] = 1
    if snapshot:
        limits["context"] = ceiling
        weights["context"] = 4
        floors["context"] = min(ceiling, 1536)
    if snapshot and correlation_reports:
        limits["correlation"] = max(ceiling, min(24000, budget * 2))
        weights["correlation"] = 6
        floors["correlation"] = min(limits["correlation"], 1536)
    retention_enabled = (snapshot or {}).get("decision_evidence_retention_version") == 1
    protected_views, correlation_core, retention = {}, None, None
    if retention_enabled:
        protected_views, correlation_core, retention = _decision_minimums(
            snapshot, events, aliases, correlation_reports, ceiling, limits.get("correlation", 0))
        for key, text in protected_views.items():
            floors[key] = max(floors[key], len(text))
        if correlation_core:
            floors["correlation"] = max(floors["correlation"], len(_json(correlation_core)))
    original_estimate = None
    reductions = []
    while True:
        prepared_context = investigation_context.prepared(snapshot, limits["context"], aliases) if snapshot else None
        context_size = len(_json(prepared_context)) if prepared_context else 0
        if prepared_context is not None and correlation_reports:
            prepared_context["raw_log_correlation"] = _prepared_correlations(
                correlation_reports, aliases, limits["correlation"])
            if (correlation_core and not _correlation_keys(correlation_core).issubset(
                    _correlation_keys(prepared_context["raw_log_correlation"]))):
                prepared_context["raw_log_correlation"] = deepcopy(correlation_core)
        views = []
        for event in events:
            key = event["call_id"]
            if key in protected_views:
                text = protected_views[key]
            elif event.get("tool_type") == "evidence_read":
                text = evidence_tools.model_view(event["evidence"], limits[key])
            else:
                text = prepare_model_evidence(event["evidence"], limits[key], aliases)
            views.append({"event": event, "limit": limits[key], "text": text})
        duplicates = _deduplicate_prepared_knowledge(views)
        messages = make_messages(prepared_context, views)
        estimated = _input_tokens(messages, tools, model)
        if original_estimate is None:
            original_estimate = estimated
        if reductions and "estimated_after" not in reductions[-1]:
            reductions[-1]["estimated_after"] = estimated
        reduction_audit = {
            "original_estimated_input_tokens": original_estimate,
            "estimated_input_tokens": estimated, "input_budget_tokens": budget,
            "reserved_output_tokens": max_tokens, "context_length_tokens": context_length,
            "reduction_steps": deepcopy(reductions),
        }
        if retention is not None:
            reduction_audit["decision_evidence_retention"] = retention
        if estimated <= budget:
            guidance = []
            if (snapshot or {}).get("evidence_type_guidance_version") == 1:
                messages, estimated, guidance, coverage = _fit_evidence_type_guidance(
                    snapshot, prepared_context, views, make_messages, messages,
                    estimated, tools, budget, model)
                reduction_audit["evidence_type_guidance"] = coverage
                reduction_audit["estimated_input_tokens"] = estimated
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
            info.update(reduction_audit)
            preparation = {"context": prepared_context, "views": views, "info": info}
            if guidance:
                preparation["guidance_input"] = _json({"evidence_type_guidance": guidance})
            return messages, preparation
        # Drop complete old conversation turns before reducing evidence detail.
        if drop_history and drop_history():
            reductions.append({"kind": "conversation_history", "estimated_input_tokens": estimated})
            continue
        if shrink_reasoning and shrink_reasoning():
            reductions.append({"kind": "reasoning_history", "estimated_input_tokens": estimated})
            continue
        if shrink_rejections and shrink_rejections():
            reductions.append({"kind": "rejected_history", "estimated_input_tokens": estimated})
            continue
        # Discovery contracts are request metadata; preserve incident evidence first.
        if shrink_discovery and shrink_discovery():
            reductions.append({"kind": "collector_contracts", "estimated_input_tokens": estimated})
            continue
        if retention_enabled and shrink_ledger and shrink_ledger():
            reductions.append({"kind": "outcome_ledger", "estimated_before": estimated})
            continue
        sizes = {v["event"]["call_id"]: len(v["text"]) for v in views}
        if prepared_context is not None:
            sizes["context"] = context_size
            if correlation_reports:
                sizes["correlation"] = len(_json(prepared_context["raw_log_correlation"]))
        candidates = [key for key in limits if limits[key] > floors[key] and sizes[key] > floors[key]]
        if not candidates:
            if shrink_ledger and shrink_ledger():
                reductions.append({"kind": "outcome_ledger", "estimated_before": estimated})
                continue
            protected_notice = (" Protected application results/chain packets were not removed."
                                if protected_views or correlation_core else "")
            raise ContextBudgetError(
                f"Estimated input {estimated} tokens exceeds the {budget}-token budget "
                "while retaining minimum evidence coverage. "
                f"Increase {context_setting} or narrow the investigation; saved evidence is retained."
                + protected_notice, preparation=reduction_audit
            )
        key = max(candidates, key=lambda item: (sizes[item] - floors[item]) / weights[item])
        previous_limit = limits[key]
        limits[key] = max(floors[key], min(limits[key] - 1, int(sizes[key] * 0.75)))
        reductions.append({"kind": "evidence_view", "source": key,
                           "from_chars": previous_limit, "to_chars": limits[key],
                           "estimated_before": estimated})


def _validate_tool_batch(calls, offered, state):
    """Validate the complete batch before any call enters execution processing."""
    if not isinstance(calls, list) or any(
            not isinstance(call, dict) or not isinstance(call.get("function"), dict)
            for call in calls):
        raise ValueError("Model returned malformed tool calls. None of this batch ran.")
    names = [call.get("function", {}).get("name") for call in calls]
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


def _record_tool_batch(request_id, calls, offered, state):
    """Capture bounded, privacy-controlled diagnostics before batch validation."""
    captured = []
    remaining_chars = 128000
    items = calls if isinstance(calls, list) else []
    for call in items[:100]:
        # Redact complete values before applying capture limits, including JSON
        # arguments delivered by the provider as serialized strings.
        function = call.get("function") if isinstance(call, dict) else None
        function = function if isinstance(function, dict) else {}
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (TypeError, ValueError):
                pass
        protected = _audit_copy({
            "tool_call_id": call.get("id") if isinstance(call, dict) else None,
            "name": function.get("name"), "arguments": arguments,
        }, state.get("redact_evidence", True))
        encoded = _json(protected)
        limit = min(32000, remaining_chars)
        if len(encoded) <= limit:
            captured.append(protected)
        else:
            captured.append({"name": str(protected.get("name", ""))[:256],
                             "tool_call_id": str(protected.get("tool_call_id", ""))[:256],
                             "capture_excerpt": encoded[:limit],
                             "metadata_limit_chars": 256,
                             "original_chars": len(encoded),
                             "retained_chars": limit, "truncated": True})
        remaining_chars -= min(len(encoded), limit)
        if remaining_chars <= 0:
            break
    arguments = {"requested_calls": captured, "requested_call_count": len(items),
                 "captured_call_count": len(captured),
                 "omitted_call_count": len(items) - len(captured),
                 "offered_tool_names": sorted(offered),
                 "capture_limit_chars": 128000, "per_call_limit_chars": 32000,
                 "sensitive_value_redaction_enabled": state.get("redact_evidence", True)}
    return store.record(request_id, {"name": "model_tool_batch"}, arguments, "RUNNING",
                        _json({"validation": {"status": "pending"}}), tool_type="tool_batch")


def _collector_outcome_ledger(events, *, redact_evidence):
    """Project server-recorded calls without copying collector prose or payloads."""
    rows = []
    for event in events:
        if (event.get("tool_type") != "collector"
                or event.get("status") not in {"COMPLETED", "FAILED", "REJECTED", "CANCELLED"}):
            continue
        row = {"collector": str(event.get("collector", "unknown"))[:80],
               "call_id": event["call_id"],
               "version": str(event.get("version", ""))[:32],
               "status": event["status"]}
        if event.get("run_id"):
            row["run_id"] = str(event["run_id"])[:64]
            if (event.get("status") in {"COMPLETED", "FAILED"}
                    and current_status._application_candidate(event)):
                row["checkpoint_reference"] = {"id_type": "call_id", "id": event["call_id"]}
                row["checkpoint_instruction"] = (
                    "Copy checkpoint_reference into collector_references. "
                    "Time and scope eligibility are still checked.")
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


def _older_rejected_batch(messages, rejected, recorded):
    """Find an older fully rejected batch with complete tool responses."""
    batches = []
    occurrences = {}
    for message in messages:
        for call in message.get("tool_calls") or []:
            key = call.get("id")
            occurrences[key] = occurrences.get(key, 0) + 1
    for index, message in enumerate(messages):
        calls = message.get("tool_calls") or []
        if (message.get("role") != "assistant" or not calls
                or message.get("content") or message.get("reasoning_content")):
            continue
        ids = [call.get("id") for call in calls]
        if len(set(ids)) != len(ids):
            continue
        if any(
            not isinstance(key, str) or occurrences.get(key) != 1
            or key not in rejected
            or recorded.get(rejected[key]["event_id"], {}).get("status") != "REJECTED"
            or recorded.get(rejected[key]["event_id"], {}).get("tool_type") != "collector"
            or call.get("function", {}).get("name") != "execute_collector"
            for key, call in zip(ids, calls)
        ):
            continue
        end = index + 1 + len(calls)
        replies = messages[index + 1:end]
        if (len(replies) != len(calls)
                or any(reply.get("role") != "tool" for reply in replies)
                or {reply.get("tool_call_id") for reply in replies} != set(ids)):
            continue
        batches.append((index, end, [rejected[key] for key in ids]))
    # Preserve the newest complete rejected batch.
    return batches[0] if len(batches) > 1 else None


def _older_tool_reasoning(messages, call_ids, rejected, recorded):
    """Find old reasoning whose complete tool batch has matching terminal audit."""
    batches = [(index, message) for index, message in enumerate(messages)
               if message.get("role") == "assistant" and message.get("tool_calls")]
    occurrences = {}
    for _, message in batches:
        for call in message["tool_calls"]:
            key = call.get("id")
            occurrences[key] = occurrences.get(key, 0) + 1
    # The newest tool batch stays verbatim, even if it is not yet complete.
    for index, message in batches[:-1]:
        reasoning = message.get("reasoning_content")
        if not isinstance(reasoning, str) or not reasoning:
            continue
        calls = message["tool_calls"]
        ids = [call.get("id") for call in calls]
        if (any(not isinstance(key, str) or not key or occurrences.get(key) != 1 for key in ids)
                or len(set(ids)) != len(ids)):
            continue
        replies = messages[index + 1:index + 1 + len(calls)]
        if (len(replies) != len(calls)
                or any(reply.get("role") != "tool" for reply in replies)
                or {reply.get("tool_call_id") for reply in replies} != set(ids)):
            continue
        audited = True
        for key, call in zip(ids, calls):
            event_id = call_ids.get(key) or rejected.get(key, {}).get("event_id")
            event = recorded.get(event_id, {})
            function = call.get("function", {}).get("name")
            expected_type = ("evidence_read" if function in evidence_tools.TOOL_NAMES else
                             {"execute_collector": "collector", "search_knowledge": "knowledge_search"}.get(function))
            if (expected_type is None or event.get("tool_type") != expected_type
                    or event.get("status") not in {"COMPLETED", "FAILED", "REJECTED", "CANCELLED"}):
                audited = False
                break
        if audited:
            return index
    return None


def _focused_recovery_context(state, tools, skill_data, recorded_events):
    """Rebuild actionable recovery metadata from server-owned request records."""
    offered = {tool["function"]["name"] for tool in tools}
    supplied = {item["collector_id"]: item
                for item in (skill_data or {}).get("resolved_collector_contracts", [])}
    contracts = []
    if "execute_collector" in offered:
        for key, target in state["catalog"].items():
            item = {"collector_id": key, "name": target["name"], "version": target["version"],
                    "execution_policy": target["policy"], "description": redact(target["description"]),
                    "arguments_schema": redact(target["schema"])}
            contract = supplied.get(key)
            if contract is not None and all(item[field] == contract.get(field) for field in
                                            ("version", "execution_policy", "arguments_schema")):
                continue
            contracts.append(item)
    rejected = [event for event in recorded_events if event.get("status") == "REJECTED"]
    recent_rejections = [{
        "call_id": event["call_id"], "tool": event["collector"],
        "reason": str(event.get("reason") or "")[:1600],
        "reason_truncated": len(str(event.get("reason") or "")) > 1600,
    } for event in rejected[-3:]]
    continuations = []
    if "analyze_raw_logs" in offered:
        consumed = state.get("raw_correlation_results", {})
        for identifier, selection in state.get("raw_correlation_continuations", {}).items():
            batch_key = selection["fingerprint"] + ":" + str(selection["cursor"])
            if batch_key not in consumed:
                continuations.append({"continuation": identifier})
    previous = [message.get("content", "") for message in
                state["investigation_context"].get("conversation", []) if message.get("role") == "user"][:-1]
    return _audit_copy({
        "additional_collector_contracts": contracts,
        "recent_rejections": recent_rejections,
        "older_rejections_omitted": max(0, len(rejected) - 3),
        "unused_raw_log_continuation_arguments": continuations,
        "previous_user_messages": json.loads(bounded_json(previous, 1024)),
        "notice": ("Saved tool outcomes and raw-log reports are supplied separately. "
                   "Choose one useful offered action; reuse existing results and contracts."),
    }, state.get("redact_evidence", True))


def _prepare_loop_inputs(request_id, state, tools):
    base = deepcopy(state["messages"])
    skill_instructions, skill_data = skill_runtime.model_context(
        state.get("skill_activation"), include_contracts=True)
    if skill_data is not None:
        skill_data = _audit_copy(skill_data, state.get("redact_evidence", True))
    discovery_ids = set(state.get("discovery_ids", []))
    skill_contract_duplicates_removed = _deduplicate_skill_discovery_contracts(
        base, discovery_ids, skill_data)
    discovery_compacted = 0
    snapshot = state.get("investigation_context")
    aliases = state.get("evidence_aliases") if snapshot else None
    call_ids = state.get("evidence_call_ids", {})
    present = {call_ids[m["tool_call_id"]] for m in base
               if m.get("role") == "tool" and m.get("tool_call_id") in call_ids}
    recorded_events = store.execution_summary(request_id)["events"]
    recorded_by_id = {event["call_id"]: event for event in recorded_events}
    focused_recovery = None
    recovery_history_messages_removed = 0
    if snapshot and _no_progress_recovery_active(state):
        focused_recovery = _focused_recovery_context(state, tools, skill_data, recorded_events)
        recovery_history_messages_removed = len(base) - 2
        base = [base[0], {"role": "user", "content": state["original_question"]}]
    rejected = state.get("rejected_execution_calls", {})
    rejection_counts = {}
    rejected_batches_compacted = 0
    rejected_requests_compacted = 0
    rejected_message_chars_removed = 0
    reasoning_batches_compacted = 0
    reasoning_chars_removed = 0

    def shrink_reasoning():
        nonlocal reasoning_batches_compacted, reasoning_chars_removed
        index = _older_tool_reasoning(base, call_ids, rejected, recorded_by_id)
        if index is None:
            return False
        # base is a deep copy; original state messages and audit records stay intact.
        reasoning_chars_removed += len(base[index].pop("reasoning_content"))
        reasoning_batches_compacted += 1
        return True

    def rejection_summary():
        if not rejected_requests_compacted:
            return None
        groups = [
            {"collector": collector, "category": category, "count": count}
            for (collector, category), count in sorted(rejection_counts.items())
        ]
        return {
            "compacted_batches": rejected_batches_compacted,
            "compacted_rejected_requests": rejected_requests_compacted,
            "categories": groups[:8],
            "category_groups_omitted": max(0, len(groups) - 8),
        }

    def rejection_text():
        summary = rejection_summary()
        return (
            "\nOlder rejected collector requests (recorded data; full audit retained):\n"
            + _json(summary)
        ) if summary else ""

    def shrink_rejections():
        nonlocal rejected_batches_compacted, rejected_requests_compacted
        nonlocal rejected_message_chars_removed
        batch = _older_rejected_batch(base, rejected, recorded_by_id)
        if batch is None:
            return False
        start, end, entries = batch
        previous_counts = rejection_counts.copy()
        previous_summary_chars = len(rejection_text())
        removed_chars = len(_json(base[start:end]))
        for entry in entries:
            key = (entry["collector"], entry["category"])
            rejection_counts[key] = rejection_counts.get(key, 0) + 1
        rejected_batches_compacted += 1
        rejected_requests_compacted += len(entries)
        added_summary_chars = len(rejection_text()) - previous_summary_chars
        if removed_chars <= added_summary_chars:
            rejection_counts.clear()
            rejection_counts.update(previous_counts)
            rejected_batches_compacted -= 1
            rejected_requests_compacted -= len(entries)
            return False
        del base[start:end]
        rejected_message_chars_removed += removed_chars
        return True
    workflow = None
    workflow_prompt = (snapshot or {}).get("current_outcome_workflow_prompt")
    if (_current_outcome_phase(state) and isinstance(workflow_prompt, dict)
            and isinstance(workflow_prompt.get("text"), str)):
        workflow = current_status.workflow_context(
            snapshot, state.get("current_check"), recorded_events, store.now())
        if workflow is not None:
            if snapshot.get("investigation_priority") == "historical_then_current":
                workflow["suggested_next_step"] = ("record_attempt" if workflow.get("qualifying_collector_call_ids")
                                                   else "query_outcomes")
            workflow = _audit_copy(workflow, state.get("redact_evidence", True))
    available = {event["call_id"]: event for event in recorded_events
                 if event["call_id"] in present and event.get("evidence")
                 and event.get("tool_type") in {"collector", "knowledge_search", "evidence_read"}}
    ordered_ids = list(dict.fromkeys(call_ids[m["tool_call_id"]] for m in base
                       if m.get("role") == "tool" and m.get("tool_call_id") in call_ids))
    events = [available[key] for key in ordered_ids if key in available]
    if focused_recovery is not None:
        events = [event for event in recorded_events if event.get("evidence")
                  and event.get("tool_type") in {"collector", "knowledge_search", "evidence_read"}]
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

    recovery = state.get("prometheus_argument_recovery")
    recovery_prompt = (snapshot or {}).get("prometheus_argument_recovery_prompt")
    if not (isinstance(recovery, dict) and isinstance(recovery_prompt, dict)
            and isinstance(recovery_prompt.get("text"), str)):
        recovery = None

    def build(prepared_context, views, guidance=None):
        # Rebuild before counting tokens, including after evidence reduction.
        for tool in tools:
            if snapshot and tool["function"]["name"] == "finish_investigation":
                tool["function"]["parameters"] = assessment.citation_schema(
                    assessment.FINISH_SCHEMA, _visible_labels(prepared_context, views))
        messages = deepcopy(base)
        if skill_data is not None:
            messages[0]["content"] += "\n" + skill_instructions
        if state.get("no_progress_finalization"):
            messages[0]["content"] += "\nInvestigation stop condition (server state): " + _json({
                "reason": state["no_progress_finalization"],
                "required_action": "finish_investigation",
                "collection_planning_available": False,
                "remaining_finalization_attempts": 1})
        if _no_progress_recovery_active(state):
            captured = (snapshot or {}).get("no_progress_recovery_prompt") or {}
            messages[0]["content"] += "\n" + captured["text"].partition("[no_progress_recovery]")[2].strip()
            messages[0]["content"] += "\nNo-progress recovery (server state): " + _json(
                state["no_progress_recovery"])
        if recovery is not None:
            messages[0]["content"] += "\n" + recovery_prompt["text"]
        if workflow is not None:
            messages[0]["content"] += "\n" + workflow_prompt["text"]
        focus_prompt = (snapshot or {}).get("current_query_focus_prompt")
        if (state.get("current_query_focus", {}).get("active")
                and isinstance(focus_prompt, dict) and isinstance(focus_prompt.get("text"), str)):
            messages[0]["content"] += "\n" + focus_prompt["text"]
        if _discovery_recovery_active(state):
            messages[0]["content"] += "\n" + _request_prompt(state, "collector_tools/discovery_recovery.txt")
        if snapshot:
            messages[0]["content"] += "\nCurrent server UTC time: " + store.now()
            messages[0]["content"] += "\nInvestigation scheduling (server state): " + _json({
                "investigation_priority": snapshot.get("investigation_priority", "current_outcomes"),
                "current_status_validation_required": _current_check_enabled(state),
            })
            if _current_check_enabled(state):
                messages[0]["content"] += "\nCurrent application checkpoint (recorded data): " + _json(state.get("current_check"))
            if _current_outcome_phase(state):
                messages[0]["content"] += "\nCurrent collection objective (server state): " + _json({
                    "phase": "current_application_outcomes",
                    "historical_work_deferred": not _raw_correlation_independent(state),
                    "historical_infrastructure_collection_deferred": True,
                    "raw_log_correlation_deferred_by_current_check": (
                        not _raw_correlation_independent(state)
                        or state.get("current_query_focus", {}).get("active", False)),
                    "current_query_focus": state.get("current_query_focus", {"active": False}),
                    "runbook_search_deferred": snapshot.get("investigation_priority") != "historical_then_current",
                    "server_utc": store.now()})
            messages[0]["content"] += "\nRemaining request budgets: " + _json({
                "model_turns_including_this": max(0, _limit(state, "MAX_MODEL_TURNS") - state.get("model_turns", 0)),
                "discovery_requests": max(0, _limit(state, "MAX_DISCOVERY_CALLS") - state["discovery_calls"]),
                "execution_requests": max(0, _limit(state, "MAX_EXECUTION_REQUESTS") - state["execution_requests"]),
                "rag_searches": max(0, _limit(state, "MAX_RAG_SEARCHES") - state.get("knowledge_searches", 0)),
                **({"evidence_reads": snapshot["evidence_tools"]["max_reads"] - state["evidence_reads"]}
                   if "evidence_reads" in state else {}),
                "raw_correlation_calls": max(0, _limit(state, "MAX_RAW_CORRELATION_CALLS") - state.get("raw_correlation_calls", 0)),
                "raw_correlation_seconds": round(state.get("raw_correlation_remaining_seconds", 0), 2),
                "finalization_reserve_seconds": _finalization_reserve(state),
            })
        by_id = {view["event"]["call_id"]: view["text"] for view in views}
        delivered = set()
        for message in reversed(messages):
            if message.get("role") != "tool":
                continue
            event_id = call_ids.get(message.get("tool_call_id"))
            if event_id in by_id:
                message["content"] = (by_id[event_id] if event_id not in delivered else
                                      '{"reused_in_later_response":true}')
                if recorded_by_id[event_id].get("tool_type") == "evidence_read":
                    delivered.add(event_id)
        if prepared_context is not None:
            latest = next(m for m in reversed(messages) if m["role"] == "user")
            # Old pending requests may already have an appended context preview.
            question = state.get("original_question", latest["content"].split(CONTEXT_MARKER)[0])
            latest["content"] = question + CONTEXT_MARKER + _json(prepared_context)
            if guidance:
                latest["content"] += "\n" + _json({"evidence_type_guidance": guidance})
        if focused_recovery is not None:
            latest = next(m for m in reversed(messages) if m["role"] == "user")
            latest["content"] += ("\nFocused recovery context (recorded data):\n" + _json(focused_recovery)
                                  + "\nSaved collector and knowledge evidence (data):\n"
                                  + _json([json.loads(view["text"]) for view in views]))
        ledger = ledger_text()
        if ledger:
            latest = next(m for m in reversed(messages) if m["role"] == "user")
            latest["content"] += ledger
        if workflow is not None:
            latest = next(m for m in reversed(messages) if m["role"] == "user")
            latest["content"] += (
                "\nCurrent application workflow (recorded data):\n" + _json(workflow))
        if recovery is not None:
            latest = next(m for m in reversed(messages) if m["role"] == "user")
            latest["content"] += (
                "\nPrometheus argument recovery (recorded data):\n"
                + _json(recovery))
        if skill_data is not None:
            latest = next(m for m in reversed(messages) if m["role"] == "user")
            latest["content"] += "\nActivated skill contracts (server supplied, not evidence):\n" + _json(skill_data)
        summary_text = rejection_text()
        if summary_text:
            latest = next(m for m in reversed(messages) if m["role"] == "user")
            latest["content"] += summary_text
        return messages
    budget = min(state["budget"], config.LH_LLM_TOOL_CONTEXT_LENGTH - config.LH_LLM_TOOL_MAX_TOKENS)
    try:
        messages, preparation = _prepare_model_inputs(
            snapshot, events, aliases, build, tools, budget,
            drop_history=lambda: _drop_oldest_turn(base),
            model=state.get("model"),
            correlation_reports=state.get("raw_correlation_reports"),
            shrink_ledger=shrink_ledger, shrink_discovery=shrink_discovery,
            shrink_rejections=shrink_rejections, shrink_reasoning=shrink_reasoning)
    except ContextBudgetError:
        # Optional schemas must not prevent an otherwise viable investigation turn.
        reduced = [t for t in tools if t["function"]["name"] not in evidence_tools.TOOL_NAMES]
        if not reduced or len(reduced) == len(tools):
            raise
        tools[:] = reduced
        messages, preparation = _prepare_loop_inputs(request_id, state, tools)
        preparation["info"]["evidence_tools_omitted"] = "input_budget"
        return messages, preparation
    preparation["info"]["skill_context"] = skill_runtime.input_metadata(
        state.get("skill_activation"), skill_instructions, skill_data)
    if skill_data is not None:
        preparation["skill_input"] = _json({"instructions": skill_instructions, "data": skill_data})
    preparation["info"]["reasoning_history_compaction"] = {
        "compacted_batches": reasoning_batches_compacted,
        "removed_reasoning_chars": reasoning_chars_removed,
    }
    preparation["info"]["investigation_priority"] = (snapshot or {}).get(
        "investigation_priority", "current_outcomes")
    preparation["info"]["current_query_focus"] = deepcopy(
        state.get("current_query_focus", {"active": False}))
    preparation["info"]["no_progress_turns"] = state.get("no_progress_turns", 0)
    preparation["info"]["no_progress_recovery"] = deepcopy(state.get("no_progress_recovery"))
    preparation["info"]["no_progress_finalization"] = state.get("no_progress_finalization")
    preparation["info"]["discovery_replies_compacted"] = discovery_compacted
    preparation["info"]["skill_contract_duplicates_removed"] = skill_contract_duplicates_removed
    if focused_recovery is not None:
        preparation["info"]["focused_recovery"] = {
            "planning_messages_removed": recovery_history_messages_removed,
            "saved_evidence_views": len(preparation["views"]),
            "additional_collector_contracts": len(focused_recovery["additional_collector_contracts"]),
            "recent_rejections": len(focused_recovery["recent_rejections"]),
            "unused_continuations": len(focused_recovery["unused_raw_log_continuation_arguments"]),
        }
        preparation["focused_recovery_input"] = _json(focused_recovery)
    preparation["info"]["discovery_recovery_active"] = _discovery_recovery_active(state)
    if _discovery_recovery_active(state):
        preparation["info"]["reused_discovery_tool_call_id"] = state.get("discovery_recovery_prior_call_id")
    if workflow is not None:
        preparation["info"]["current_outcome_workflow"] = workflow
    if recovery is not None:
        preparation["info"]["prometheus_argument_recovery"] = recovery
    preparation["info"]["rejected_history_compaction"] = {
        "compacted_batches": rejected_batches_compacted,
        "compacted_rejected_requests": rejected_requests_compacted,
        "removed_message_chars": rejected_message_chars_removed,
    }
    preparation["rejected_history_summary"] = rejection_text()
    preparation["outcome_ledger"] = ledger_text()
    preparation["outcome_ledger_source_count"] = ledger_source_count
    preparation["outcome_ledger_omitted_count"] = ledger_omitted
    return messages, preparation


def _record_prepared_inputs(request_id, invocation_id, preparation, snapshot, *, stage, redact_evidence):
    """Store the same serialized evidence supplied to the model, not a second preparation."""
    info = preparation["info"]
    context = preparation["context"]
    if preparation.get("guidance_input"):
        text = preparation["guidance_input"]
        store.record_evidence_view(
            request_id, None, invocation_id, stage + "_evidence_type_guidance_input",
            None, text, len(text),
            {"source": "Saved type guidance", "citable": False,
             **info["evidence_type_guidance"]})
    if preparation.get("finalization_input"):
        text = _audit_copy(preparation["finalization_input"], redact_evidence)
        store.record_evidence_view(
            request_id, None, invocation_id, stage + "_assessment_input",
            None, text, len(text),
            {"source": "focused final assessment payload",
             "finalization": info["finalization"],
             "sensitive_value_redaction_enabled": redact_evidence})
    if preparation.get("focused_recovery_input"):
        text = preparation["focused_recovery_input"]
        store.record_evidence_view(
            request_id, None, invocation_id, stage + "_recovery_input",
            None, text, len(text),
            {"source": "focused no-progress recovery metadata; not incident evidence",
             "focused_recovery": info["focused_recovery"],
             "sensitive_value_redaction_enabled": redact_evidence})
    if preparation.get("skill_input"):
        text = preparation["skill_input"]
        store.record_evidence_view(
            request_id, None, invocation_id, stage + "_skill_input", text, text, len(text),
            {"source": "activated skill instructions and contracts; not incident evidence",
             "skill_context": info["skill_context"]})
    rejected_summary = preparation.get("rejected_history_summary")
    if rejected_summary:
        store.record_evidence_view(
            request_id, None, invocation_id,
            stage + "_rejected_history_input",
            rejected_summary, rejected_summary, len(rejected_summary),
            {"source": "server-recorded rejected collector requests",
             "policy_version": PREPARATION_VERSION,
             "compaction": info["rejected_history_compaction"]})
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
        protected = event.get("tool_type") in {"knowledge_search", "evidence_read"} or redact_evidence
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
          request_id: str | None = None, skill_names: list[str] | None = None,
          prompt_set_id: str | None = None, prompt_set_revision_id: str | None = None,
          prompt_set_source_request_id: str | None = None,
          rawlog_correlation_skill_names: list[str] | None = None,
          skill_selections: list[dict] | None = None,
          rawlog_correlation_skill_selections: list[dict] | None = None) -> dict:
    if any(m.get("role") not in {"user", "assistant"} for m in messages):
        raise ValueError("Only user and assistant chat messages are accepted.")
    request_id = request_id or uuid4().hex
    try:
        selected_skill_snapshot, selected_raw_skills, skill_control = skill_selection.capture_for_request(
            {"userid": userid, "role": "User"}, request_id, origin_software, investigation_id,
            selections=skill_selections, rawlog_selections=rawlog_correlation_skill_selections,
            legacy_names=skill_names, rawlog_names=rawlog_correlation_skill_names)
    except store.RequestConflict:
        raise
    except ValueError as exc:
        raise ContextBudgetError("Skill selection could not be prepared: " + str(exc)) from exc
    selected_skill_names = [item["name"] for item in selected_skill_snapshot["skills"]]
    selected_raw_names = [item["name"] for item in selected_raw_skills["skills"]]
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
    try:
        selected_prompt_set = prompt_set_store.resolve_for_request(
            userid, set_id=prompt_set_id, revision_id=prompt_set_revision_id,
            source_request_id=prompt_set_source_request_id, request_id=request_id,
            origin_software=origin_software, investigation_id=investigation_id,
        )
    except ValueError as exc:
        raise ContextBudgetError("Prompt Set could not be prepared: " + str(exc)) from exc
    transcript = [{"role": "system", "content": load_prompt(
        "collector_tools/tool_loop.txt", selected_prompt_set)}, *history]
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
    state = {"messages": transcript, "catalog": {}, "skills_snapshot": selected_skill_snapshot,
             "prompt_set_snapshot": selected_prompt_set,
             "rawlog_skills_snapshot": selected_raw_skills,
             "discovery_calls": 0, "execution_requests": 0, "queue": [],
             "model_turns": 0, "knowledge_searches": 0, "requested_rag_policy_version": 1,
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
             "remaining": config.LH_LLM_TOOL_TIMEOUT_SECONDS, "budget": budget,
             "finalization_reserve_seconds": min(config.LH_LLM_TOOL_FINALIZATION_RESERVE_SECONDS,
                 config.LH_LLM_TOOL_TIMEOUT_SECONDS * 0.25) if investigation_id else 0}
    submission_hash = sha256(_json({"messages": messages, "review_arguments": review_arguments,
        "redact_evidence": redact_evidence, "investigation_id": investigation_id,
        "prompt_set_selection": {"id": prompt_set_id, "revision_id": prompt_set_revision_id,
                                 "source_request_id": prompt_set_source_request_id},
        "prompt_set_content_sha256": selected_prompt_set["content_sha256"],
        "mode": profile["mode"], "model": selected_model,
        "reasoning_model": selected_reasoning_model,
        "rawlog_correlation_model": selected_rawlog_model,
        **({"rawlog_correlation_skill_names": selected_raw_names,
            "rawlog_skill_hashes": [item["package_sha256"] for item in selected_raw_skills["skills"]]}
           if selected_raw_names else {}),
        **({"skill_names": selected_skill_names} if selected_skill_names else {}),
        **({"skill_selections": snapshot_selections(selected_skill_snapshot),
            "skill_hashes": [item["package_sha256"] for item in selected_skill_snapshot["skills"]]}
           if skill_selections is not None else {}),
        **({"rawlog_correlation_skill_selections": snapshot_selections(selected_raw_skills)}
           if rawlog_correlation_skill_selections is not None else {})}).encode("utf-8")).hexdigest()
    request_id = store.create(userid, origin_software, request_id=request_id, submission_hash=submission_hash)
    settings = redact_audit_metadata(store.settings_snapshot())
    settings.update({"review_arguments": review_arguments, "redact_evidence": redact_evidence,
                     "mode": profile["mode"], "model": selected_model,
                     "skill_names": selected_skill_names,
                     "active_skills": skill_runtime.skill_metadata(selected_skill_snapshot),
                     **({"skill_selections": snapshot_selections(selected_skill_snapshot)}
                        if selected_skill_snapshot.get("format_version") == 2 else {}),
                     **({"rawlog_correlation_skill_selections": snapshot_selections(selected_raw_skills)}
                        if selected_raw_skills.get("format_version") == 2 else {}),
                     "rawlog_correlation_skill_names": selected_raw_names,
                     "rawlog_correlation_skills": skill_runtime.skill_metadata(selected_raw_skills),
                     "prompt_set": prompt_set_metadata(selected_prompt_set),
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
                     "effective_limits": profile["limits"],
                     "finalization_reserve_seconds": state["finalization_reserve_seconds"]})
    store.initialize_history(request_id, str(redact(messages[-1].get("content", ""))), settings)
    store.record(request_id, {"name": "request_settings"},
                 {"review_arguments": review_arguments, "redact_evidence": redact_evidence,
                  "model": selected_model, "reasoning_model": selected_reasoning_model,
                  "rawlog_correlation_model": selected_rawlog_model},
                 "REQUEST_SETTINGS", "RCA request privacy and input-review preferences.")
    # One complete immutable control record per request. It is not collector
    # evidence and never enters the model evidence payload or token budget.
    store.record(request_id, {"name": "prompt_set_snapshot", "version": "1"},
                 prompt_set_metadata(selected_prompt_set), "COMPLETED",
                 _json(selected_prompt_set), tool_type="control")
    if skill_control is not None:
        store.record(request_id, {"name": "skill_selection_snapshot", "version": "1"},
                     {"investigation": skill_runtime.skill_metadata(selected_skill_snapshot),
                      "raw_log_correlation": skill_runtime.skill_metadata(selected_raw_skills)},
                     "COMPLETED", _json(skill_control), tool_type="control")
    if selected_raw_names:
        store.record(request_id, {"name": "raw_log_skill_snapshot", "version": "1"},
                     {"category": "raw_log_correlation", "selected_skills": skill_runtime.skill_metadata(selected_raw_skills)},
                     "COMPLETED", _json(selected_raw_skills), tool_type="control")
    _publish_progress(request_id, state, "preparing_context")
    if selected_skill_names:
        try:
            eligible = catalog()
            activation = skill_runtime.activate(selected_skill_snapshot, eligible)
            state["skill_activation"] = activation
            # These exact contracts were supplied by the server in this request.
            for collector_id in activation["metadata"]["collector_ids"]:
                state["catalog"][collector_id] = deepcopy(eligible[collector_id])
            store.record(request_id, {"name": "activate_skills", "version": "1"},
                         activation["metadata"], "COMPLETED", _json(activation),
                         tool_type="skill_activation")
        except (ValueError, TypeError) as exc:
            store.save(request_id, {}, "FAILED")
            return _reply(request_id, "FAILED", "Skill activation could not be prepared: " + str(redact(str(exc))))
    if investigation_id:
        try:
            snapshot = investigation_context.capture(
                investigation_id, userid, request_id, messages[-1].get("content", ""), redact,
                conversation=messages, skill_snapshot=selected_skill_snapshot,
                prompt_set_snapshot=selected_prompt_set,
            )
            state["investigation_context"] = snapshot
            if "evidence_tools" in snapshot:
                max_reads = snapshot["evidence_tools"]["max_reads"]
                state["limits"] = {**state["limits"], "MAX_EVIDENCE_READS": max_reads}
                state["evidence_reads"] = 0
                store.initialize_history(request_id, str(redact(messages[-1].get("content", ""))),
                                         {"effective_limits": state["limits"],
                                          "LH_LLM_TOOL_MAX_EVIDENCE_READS": max_reads})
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


def _stopped_reply(request_id):
    result = {"status": "CANCELLED", "request_id": request_id,
              "response": store.STOP_MESSAGE, "execution": store.execution_summary(request_id)}
    investigation = investigation_context.saved(request_id)
    if investigation:
        result["investigation_id"] = investigation["investigation_id"]
    explanation = store.explanation_info(request_id)
    if explanation:
        result["explanation"] = explanation
    return result


def _reply(request_id, status, response, pending=None):
    if store.is_stopped(request_id):
        return _stopped_reply(request_id)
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
        while True:
            store.raise_if_stopped(request_id)
            snapshot = state.get("investigation_context")
            if snapshot and state.get("structured_finish_pending"):
                return _structured_final_assessment(request_id, state, userid, deadline)
            priority_version = (snapshot or {}).get("current_check_enforcement_version") == 2
            independent_raw = _raw_correlation_independent(state)
            waiting_for_check = priority_version and not independent_raw and (
                state.get("current_check") is None or _current_outcome_phase(state))
            can_start_raw = not priority_version or (
                not state["queue"] and not state.get("finish_recovery_pending")
                and not state.get("time_budget_finish_pending")
                and state.get("model_turns", 0) < _limit(state, "MAX_MODEL_TURNS") - 1
                and _remaining(deadline) > _finalization_reserve(state))
            if independent_raw:
                can_start_raw = (can_start_raw
                    and state.get("raw_correlation_calls", 0) < _limit(state, "MAX_RAW_CORRELATION_CALLS")
                    and state.get("raw_correlation_remaining_seconds", 0) > 0)
            if (snapshot and not state.get("raw_correlation_initialized")
                    and not waiting_for_check and can_start_raw
                    and _remaining(deadline) > _finalization_reserve(state)):
                state["raw_correlation_initialized"] = True
                if (snapshot.get("raw_correlation_prompt") and any(
                        source.get("evidence_type") == "raw-logs" for source in snapshot.get("evidence", []))):
                    # Scheduling Version 2 analyzes attached historical logs independently
                    # of checkpoint classification/completion. Older snapshots retain ordering.
                    _analyze_raw_logs(request_id, state, {}, deadline)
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
                elif state.get("investigation_context") and function.get("name") in evidence_tools.TOOL_NAMES:
                    target = {"name": function["name"], "version": "1"}
                elif state.get("investigation_context") and function.get("name") in {"search_knowledge", "finish_investigation", "analyze_raw_logs", "record_current_check"}:
                    if function["name"] == "search_knowledge":
                        state["knowledge_searches"] += 1
                        if state["knowledge_searches"] > _limit(state, "MAX_RAG_SEARCHES"):
                            raise ValueError("Maximum knowledge searches reached.")
                elif function.get("name") != "stop_without_execution":
                    raise ValueError("Unknown tool; no further calls were executed.")
                raw = function.get("arguments", "{}")
                payload = None
                reference_audit = []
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
                        text = None
                        if previous is not None:
                            try:
                                saved = json.loads(previous["content"])
                            except (TypeError, ValueError):
                                saved = None
                            # Full replies are retained in request state; model-view
                            # compaction works on a copy. Never restore a pointer or
                            # an old outline as though it were a complete contract.
                            if (isinstance(saved, dict) and isinstance(saved.get("collectors"), list)
                                    and not saved.get("argument_schemas_omitted")
                                    and all(isinstance(item, dict) and isinstance(item.get("arguments_schema"), dict)
                                            for item in saved["collectors"])):
                                text = previous["content"]
                        replayed = text is not None
                        if text is None:
                            text = _discover(state, arguments)
                            state["discovery_replies"][discovery_key] = call["id"]
                        else:
                            # The request was counted on entry; a complete saved reply
                            # does not perform another catalog lookup.
                            state["discovery_calls"] -= 1
                            state["discovery_replays"] = state.get("discovery_replays", 0) + 1
                            saved = json.loads(text)
                            saved["discovery_reuse"] = {
                                "lookup_performed": False,
                                "notice": "Complete collector contracts are already supplied. "
                                          "Use them for the next relevant action; do not repeat this lookup.",
                            }
                            text = _json(saved)
                            _publish_progress(request_id, state, "preparing_model_input", deadline=deadline,
                                              detail="Saved collector contracts reused; no catalogue lookup occurred.")
                        if previous_id:
                            state["discovery_recovery_marker"] = _discovery_progress(state)
                            state["discovery_recovery_prior_call_id"] = previous_id
                        store.record(request_id, {"name": "list_collectors"}, redact(arguments), "COMPLETED", text,
                                     tool_type="discovery_replay" if replayed else "discovery")
                        state.setdefault("discovery_ids", []).append(call["id"])
                        state["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": text})
                        continue
                    if state.get("investigation_context") and function.get("name") in evidence_tools.TOOL_NAMES:
                        event_id, text = _read_investigation_evidence(
                            request_id, state, function["name"], payload, deadline)
                        state.setdefault("evidence_call_ids", {})[call["id"]] = event_id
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
                    if _current_check_enabled(state) and function.get("name") == "record_current_check":
                        recorded = store.execution_summary(request_id)
                        discoveries = (
                            store.current_check_discoveries(request_id)
                            if state["investigation_context"].get("current_check_skip_validation_version") == 1
                            and isinstance(payload, dict)
                            and payload.get("status") == "skipped"
                            and payload.get("skip_reason") == "no_eligible_collector"
                            else [])
                        checkpoint = current_status.validate_check(
                            payload, state.get("current_check"), state["investigation_context"],
                            recorded["events"], limits=state["limits"],
                            counts={**state, "discovery_calls": recorded["discovery_calls"]},
                            remaining_seconds=max(0, deadline - time.monotonic()), now=store.now(),
                            discoveries=discoveries, reference_audit=reference_audit)
                        checkpoint = _audit_copy(checkpoint, state.get("redact_evidence", True))
                        state["current_check"] = checkpoint
                        text = _json({"checkpoint": checkpoint,
                                      "reference_resolution": _audit_copy(
                                          reference_audit, state.get("redact_evidence", True)),
                                      "notice": "Recorded attempt/skip only; current impact still requires evidence interpretation."})
                        store.record(request_id, {"name": "record_current_check"}, checkpoint, "COMPLETED",
                                     text, tool_type="current_check")
                        state["messages"].append({"role": "tool", "tool_call_id": call["id"], "content": text})
                        _publish_progress(request_id, state, "preparing_model_input", deadline=deadline,
                                          detail="Current application check recorded.")
                        continue
                    if state.get("investigation_context") and function.get("name") == "finish_investigation":
                        if isinstance(payload, dict):
                            payload = dict(payload)
                            if "runbook_search" in payload:
                                _record_runbook_requirement(request_id, state, payload.pop("runbook_search"))
                            elif state.get("requested_rag_policy_version") == 1:
                                raise ValueError("finish_investigation needs runbook_search with "
                                                 "requested=true/false and a reason based on the user question.")
                        references = store.assessment_references(request_id, state["investigation_context"])
                        decision = _validated_assessment_or_draft(
                            request_id, state, payload, references,
                            {key: kind for key, kind in references.items()
                             if key in state["evidence_references"]
                             and state.get("evidence_aliases", {}).get(key) in state.get(
                                 "citable_evidence_labels", state.get("model_evidence_labels", []))},
                        )
                        state["remaining"] = max(0, deadline - time.monotonic())
                        decision = _finish_current_check(
                            request_id, state, decision,
                            forced=bool(state.get("no_progress_finalization") or state.get("citation_draft")))
                        state["assessment"] = redact(decision)
                        _publish_progress(request_id, state, "completed", reason=(
                            "Investigation draft retained for citation review." if state.get("citation_draft")
                            else "Model submitted a validated assessment."))
                        store.record(request_id, {"name": "finish_investigation"}, {},
                                     "PARTIAL" if state.get("collection_notice") else "COMPLETED",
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
                    if _current_outcome_phase(state):
                        current_status.validate_collection(
                            target, arguments, state["investigation_context"], store.now())
                    _reserve_execution(state, target, arguments)
                    state["execution_requests"] += 1
                except (ValueError, TypeError) as exc:
                    text = str(redact(str(exc)))
                    name = function.get("name", "unknown")
                    if name == "finish_investigation":
                        text += _assessment_array_feedback(payload)
                    if name == "record_current_check" and reference_audit:
                        text += ("\nReference resolution (recorded data):\n" + _json(
                            _audit_copy(reference_audit, state.get("redact_evidence", True))))
                    if name == "record_current_check":
                        reference_feedback = current_status.checkpoint_reference_feedback(
                            payload, state.get("current_check"),
                            state["investigation_context"],
                            store.execution_summary(request_id)["events"],
                            limits=state["limits"], counts=state,
                            remaining_seconds=max(0, deadline - time.monotonic()),
                            now=store.now())
                        if reference_feedback is not None:
                            text += ("\nCheckpoint reference validation (recorded data):\n"
                                     + _json(_audit_copy(
                                         reference_feedback,
                                         state.get("redact_evidence", True))))
                    check = state.get("current_check") or {}
                    if (name == "record_current_check" and check.get("required") is True
                            and check.get("status") == "pending"):
                        workflow = (state.get("investigation_context") or {}).get(
                            "current_outcome_workflow_prompt")
                        if isinstance(workflow, dict) and isinstance(workflow.get("text"), str):
                            recovery = workflow["text"].partition(
                                "[checkpoint_recovery]")[2].strip()
                            if recovery:
                                text += "\nCheckpoint recovery:\n" + recovery
                    if name == "analyze_raw_logs" and not state.get("current_query_focus", {}).get("active"):
                        continuation_feedback = _raw_continuation_feedback(state, payload)
                        if continuation_feedback is not None:
                            text += ("\nContinuation recovery (recorded data):\n"
                                     + _json(continuation_feedback))
                    if (name == "execute_collector"
                            and str(exc).startswith(
                                "prometheus-discover metric_details requires exact metric_name.")):
                        text += _empty_metric_names_feedback(
                            request_id, target,
                            payload.get("arguments") if isinstance(payload, dict) else None)
                    if name == "execute_collector":
                        feedback = _prometheus_argument_feedback(
                            state, target, payload, text)
                        if feedback is not None:
                            text += (
                                "\nArgument recovery (recorded data):\n"
                                + _json(feedback))
                    rejected_target = target or {"name": name if name in {"list_collectors", "search_knowledge", "finish_investigation", "analyze_raw_logs", "record_current_check"} else "unknown"}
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
                    rejected_event_id = store.record(request_id, rejected_target,
                                 _audit_copy(audit_arguments, name in evidence_tools.TOOL_NAMES
                                             or state.get("redact_evidence", True)),
                                 "REJECTED", text,
                                 tool_type=("evidence_read" if name in evidence_tools.TOOL_NAMES else
                                            "current_check" if name == "record_current_check" else None))
                    if name == "execute_collector":
                        state.setdefault("rejected_execution_calls", {})[call["id"]] = {
                            "event_id": rejected_event_id,
                            "collector": str(rejected_target.get("name", "unknown"))[:80],
                            "category": (
                                feedback["category"] if feedback is not None
                                else "argument_validation"),
                        }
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
                return _structured_final_assessment(request_id, state, userid, deadline)
            if (state.get("investigation_context")
                    and not state.get("finish_recovery_pending")
                    and state.get("model_turns", 0) < _limit(state, "MAX_MODEL_TURNS")
                    and _remaining(deadline) <= _finalization_reserve(state)):
                return _begin_time_budget_finish(request_id, state, userid, deadline,
                    "Remaining investigation time reached the finalization reserve; no further collection planning will start.")
            if state.get("investigation_context"):
                marker = _investigation_progress_marker(state)
                previous = state.get("last_progress_marker")
                turns = state.get("model_turns", 0)
                if previous is not None:
                    if marker != previous:
                        state["no_progress_turns"] = 0
                        state["narration_corrections"] = 0
                    elif turns > state.get("last_progress_turn", turns):
                        state["no_progress_turns"] = state.get("no_progress_turns", 0) + 1
                state["last_progress_marker"] = marker
                state["last_progress_turn"] = turns
                recovery = state.get("no_progress_recovery") or {}
                if recovery.get("status") == "attempted":
                    progressed = marker != state.get("no_progress_recovery_marker")
                    recovery["status"] = "progress_resumed" if progressed else "no_progress"
                    if progressed:
                        state["no_progress_turns"] = 0
                        state["narration_corrections"] = 0
                    else:
                        state["no_progress_turns"] = max(3, state.get("no_progress_turns", 0))
                    store.record(request_id, {"name": "No-progress recovery outcome"}, {},
                                 "COMPLETED" if progressed else "PARTIAL",
                                 _json(recovery), tool_type="control")
                if state.get("finish_recovery_pending") and state.get("finish_recovery_attempted"):
                    raise ValueError(
                        ("No-progress finalization failed: " if state.get("no_progress_finalization")
                         else "Bounded finalization failed: ")
                        + "the model's finish-only attempt did not produce a validated assessment. "
                        "No further planning will run; saved evidence and rejection details "
                        "remain in RCA History.")
                if (state.get("no_progress_turns", 0) >= 3
                        and not state.get("finish_recovery_pending")
                        and not _offer_no_progress_recovery(request_id, state, deadline)
                        and not _no_progress_recovery_active(state)):
                    reason = (
                        "The single focused recovery turn produced no accepted progress. "
                        if (state.get("no_progress_recovery") or {}).get("status") == "no_progress" else
                        "Three consecutive model turns produced no new collector contracts, "
                        "accepted collection/search/analysis attempts or checkpoint status change. ")
                    reason += "Finalizing from saved evidence; no further collection planning will run."
                    state["no_progress_finalization"] = reason
                    state["collection_notice"] = (state.get("collection_notice", "") + " " + reason).strip()
                    if snapshot.get("structured_finalization_version") == 1:
                        return _begin_structured_finish(
                            request_id, state, userid, deadline, "no_progress", reason)
                    state["finish_recovery_pending"] = True
                    state["next_turn_is_finish_recovery"] = True
            _refresh_current_query_focus(request_id, state)
            tools = _available_tools(state)
            if state.get("model_turns", 0) >= _limit(state, "MAX_MODEL_TURNS"):
                if state.get("no_progress_finalization"):
                    raise ValueError(
                        "Repeated model turns produced no progress, and no model turn remains "
                        "for finalization. Planning stopped; saved evidence remains available.")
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
            finish_only = bool(tools) and all(
                tool["function"]["name"] == "finish_investigation" for tool in tools)
            remaining = _remaining(deadline)
            working_time = remaining - (0 if finish_only else _finalization_reserve(state))
            if state.get("investigation_context") and working_time <= 0:
                return _begin_time_budget_finish(request_id, state, userid, deadline,
                    "Model-input preparation used the remaining working time; reserved time is available for final assessment.")
            try:
                state["model_turns"] = state.get("model_turns", 0) + 1
                call_timeout = min(working_time, config.LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS)
                _publish_progress(request_id, state, "waiting_for_model", deadline=deadline, model_timeout=call_timeout)
                if state.get("finish_recovery_pending"):
                    state["finish_recovery_attempted"] = True
                if _no_progress_recovery_active(state):
                    state["no_progress_recovery"].update(
                        status="attempted", model_turn=state["model_turns"])
                message = _audited_tool_turn(
                    request_id, model_messages, tools,
                    call_timeout, require_tool,
                    state.get("evidence_call_ids", {}),
                    no_progress_recovery=_no_progress_recovery_active(state),
                    narration_correction=state.pop("next_turn_is_narration_correction", False),
                    finish_recovery=state.pop("next_turn_is_finish_recovery", False),
                    empty_response_recovery=state.pop("next_turn_is_empty_recovery", False),
                    redact_evidence=state.get("redact_evidence", True),
                    investigation=bool(state.get("investigation_context")),
                    preparation=preparation, snapshot=state.get("investigation_context"),
                    request_settings={"mode": state.get("mode", "configured"), "model": state.get("model"),
                                      "effective_limits": state["limits"],
                                      "finalization_reserve_seconds": _finalization_reserve(state)},
                    model=state.get("model"),
                )
            except EmptyToolResponseError as exc:
                remaining = max(0, deadline - time.monotonic())
                if (state.get("investigation_context") and not finish_only
                        and 0 < remaining <= _finalization_reserve(state)
                        and state["model_turns"] < _limit(state, "MAX_MODEL_TURNS")):
                    state["assistant_error"] = str(redact(str(exc)))
                    prior = state.get("collection_notice", "")
                    state["collection_notice"] = (prior + " The investigation model returned no usable response at the working-time boundary: "
                                                   + state["assistant_error"]).strip()
                    return _begin_time_budget_finish(request_id, state, userid, deadline,
                        "The model returned no usable response at the finalization reserve; finalizing from saved evidence.")
                if state.get("finish_recovery_pending"):
                    reason = (
                        "Focused finish recovery failed: the model returned an empty response "
                        "while finish_investigation was the only offered action. "
                        "No collector ran in this recovery; saved evidence remains available."
                    )
                    state["assistant_error"] = reason
                    raise ValueError(reason) from exc
                if _no_progress_recovery_active(state):
                    state["no_progress_recovery"]["response_issue"] = "The recovery returned no usable response."
                    continue
                if (require_tool and state.get("empty_turn_recoveries", 0) < 1
                        and state["model_turns"] < _limit(state, "MAX_MODEL_TURNS")):
                    _remaining(deadline)
                    state["empty_turn_recoveries"] = state.get("empty_turn_recoveries", 0) + 1
                    state["next_turn_is_empty_recovery"] = True
                    state["messages"].append({"role": "system", "content":
                        _request_prompt(state, "collector_tools/empty_response_recovery.txt")})
                    logger.info("Collector empty-response recovery: request_id=%s attempt=1", request_id)
                    continue
                state["assistant_error"] = str(redact(str(exc)))
                raise
            except store.RequestStopped:
                raise
            except Exception as exc:
                state["assistant_error"] = str(redact(str(exc)))
                remaining = max(0, deadline - time.monotonic())
                if (state.get("investigation_context") and not finish_only
                        and 0 < remaining <= _finalization_reserve(state)
                        and state["model_turns"] < _limit(state, "MAX_MODEL_TURNS")):
                    prior = state.get("collection_notice", "")
                    state["collection_notice"] = (prior + " An investigation model call failed at the working-time boundary: "
                                                   + state["assistant_error"]).strip()
                    return _begin_time_budget_finish(request_id, state, userid, deadline,
                        "The investigation model call failed after reaching the finalization reserve; finalizing from saved evidence.")
                if (isinstance(exc, (_ModelTurnTimeout, _ModelToolParseError)) and not finish_only
                        and (snapshot or {}).get("structured_finalization_version") == 1
                        and remaining > _finalization_reserve(state)
                        and state["model_turns"] < _limit(state, "MAX_MODEL_TURNS")):
                    if isinstance(exc, _ModelToolParseError):
                        return _begin_structured_finish(
                            request_id, state, userid, deadline, "tool_call_parse_error",
                            "Ollama could not parse the model's tool call. Assess the saved "
                            "evidence and identify any remaining gaps.")
                    return _begin_structured_finish(
                        request_id, state, userid, deadline, "model_call_timeout",
                        "The investigation model call timed out. Assess the saved evidence "
                        "and identify any remaining gaps.")
                if _no_progress_recovery_active(state):
                    state["no_progress_recovery"]["response_issue"] = state["assistant_error"][:1000]
                    continue
                raise
            _remaining(deadline)
            calls = message.get("tool_calls") or []
            if not calls:
                if _no_progress_recovery_active(state):
                    state["messages"].append(message)
                    state["no_progress_recovery"]["response_issue"] = "The recovery returned narration instead of a tool call."
                    continue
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
                            if snapshot.get("structured_finalization_version") == 1:
                                return _begin_structured_finish(
                                    request_id, state, userid, deadline, "repeated_narration",
                                    "The model returned narration after one correction; "
                                    "collection planning stopped. Assess the saved evidence.")
                            state["finish_recovery_pending"] = True
                            state["next_turn_is_finish_recovery"] = True
                            state["messages"].append(message)
                            state["messages"].append({
                                "role": "system",
                                "content": _request_prompt(state, "collector_tools/finish_recovery.txt"),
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
                        "content": _request_prompt(state, "collector_tools/narration_recovery.txt").partition(
                            "[no_progress_recovery]")[0].strip(),
                    })
                    continue
                store.save(request_id, {}, "COMPLETED")
                return _reply(request_id, "COMPLETED", redact(message["content"]))
            offered = {tool["function"]["name"] for tool in tools}
            batch_id = _record_tool_batch(request_id, calls, offered, state)
            names = [call.get("function", {}).get("name")
                     for call in calls if isinstance(call, dict)
                     and isinstance(call.get("function"), dict)]
            unavailable = [name for name in names
                           if not isinstance(name, str) or name not in offered]
            try:
                _validate_tool_batch(calls, offered, state)
            except (ValueError, TypeError) as exc:
                validation = {"accepted": False, "reason": str(exc),
                              "unavailable_tool_names": unavailable,
                              "none_executed": True}
                store.record(request_id, {"name": "model_tool_batch"}, {}, "REJECTED",
                             _json({"validation": _audit_copy(
                                 validation, state.get("redact_evidence", True))}),
                             call_id=batch_id, tool_type="tool_batch")
                if _no_progress_recovery_active(state):
                    state["no_progress_recovery"]["response_issue"] = str(redact(str(exc)))[:1000]
                    continue
                ids = [call.get("id") for call in calls if isinstance(call, dict)]
                valid_ids = (len(ids) == len(calls) == len(names)
                             and all(isinstance(name, str) and name for name in names)
                             and all(isinstance(i, str) and i for i in ids)
                             and len(set(ids)) == len(ids))
                can_correct = (unavailable and valid_ids
                               and not state.get("unavailable_tool_corrections")
                               and state.get("model_turns", 0) < _limit(state, "MAX_MODEL_TURNS")
                               and deadline - time.monotonic() > _finalization_reserve(state))
                if can_correct:
                    state["unavailable_tool_corrections"] = 1
                    state["no_progress_turns"] = state.get("no_progress_turns", 0) + 1
                    feedback = _json({"error": "unavailable_tool_batch",
                                      "unavailable_tool_names": unavailable,
                                      "offered_tool_names": sorted(offered),
                                      "none_executed": True,
                                      "corrections_remaining": 0})
                    state["messages"].append(message)
                    for call in calls:
                        state["messages"].append({"role": "tool",
                                                  "tool_call_id": call["id"],
                                                  "content": feedback})
                    state["messages"].append({
                        "role": "system",
                        "content": _request_prompt(state, "collector_tools/unavailable_tool_recovery.txt"),
                    })
                    _publish_progress(request_id, state, "preparing_model_input", deadline=deadline,
                                      detail="Unavailable tool batch rejected; requesting one correction.")
                    continue
                if unavailable:
                    raise ValueError(
                        "Unavailable tool batch rejected; none of this batch ran. "
                        "The single correction was exhausted, the response had invalid tool-call "
                        "IDs, or insufficient working budget remained. Inspect the Model tool-call "
                        "batch audit for requested and offered names. Saved evidence remains available."
                    ) from exc
                raise
            store.record(request_id, {"name": "model_tool_batch"}, {}, "COMPLETED",
                         _json({"validation": {"accepted": True,
                               "notice": "Accepted for processing only; inspect individual tool outcomes. "
                                         "This audit event does not confirm execution."}}),
                         call_id=batch_id, tool_type="tool_batch")
            # A native tool call may still be rejected or repeat existing state.
            # Recovery resets only after processed work changes the progress marker.
            state["messages"].append(message)
            state["queue"] = calls
    except store.RequestStopped:
        return _stopped_reply(request_id)
    except Exception as exc:
        # Never erase saved explanation context or release another attempt's claim.
        if store.explanation_info(request_id) is not None:
            raise
        if isinstance(exc, ContextBudgetError) and exc.preparation:
            store.record(request_id, {"name": "Model input budget"}, {}, "PARTIAL",
                         _json(redact_audit_metadata(exc.preparation)), tool_type="control")
        execution = store.execution_summary(request_id)
        if execution["succeeded"] or execution["failed"] or state.get("investigation_context"):
            state["collection_notice"] = str(redact(str(exc)))
            state["remaining"] = max(0, deadline - time.monotonic())
            if state.get("investigation_context"):
                state["assessment"] = _finish_current_check(
                    request_id, state, assessment.partial(state["collection_notice"]), forced=True)
                _progress(state)
                store.record(request_id, {"name": "finish_investigation"}, {}, "PARTIAL",
                             json.dumps(state["assessment"], ensure_ascii=False))
            return _start_explanation(request_id, state, userid, deadline=deadline)
        store.save(request_id, {}, "FAILED")
        return _reply(request_id, "FAILED", "Collector assistant stopped: " + str(redact(str(exc))))


def _structured_final_assessment(request_id, state, userid, deadline):
    """Use one fresh, no-tools JSON turn for all structured finalization triggers."""
    store.raise_if_stopped(request_id)
    if state.get("structured_finish_attempted"):
        raise ValueError("The single structured finalization attempt was already used; saved evidence remains available.")
    if state["model_turns"] >= _limit(state, "MAX_MODEL_TURNS"):
        raise ValueError("No model turn remains for a structured final assessment.")
    details = state.get("finalization_details") or {
        "reason": "A previously scheduled time-budget final assessment is resuming.",
        "remaining_seconds": round(max(0, deadline - time.monotonic()), 3),
        "reserve_seconds": _finalization_reserve(state),
    }
    details = deepcopy(details)
    details.setdefault("kind", "time_budget")
    details.setdefault("response_mode", "assessment_json")
    details.setdefault("input_strategy", "focused_saved_evidence")
    recovery = details["kind"] != "time_budget"
    summary = (details["reason"] + " Remaining investigation time: "
               + str(round(details["remaining_seconds"], 1)) + " seconds; finalization reserve: "
               + str(round(details["reserve_seconds"], 1)) + " seconds.")
    state["remaining"] = max(0, deadline - time.monotonic())
    _record_unstarted_raw_correlation(request_id, state)
    snapshot = state["investigation_context"]
    execution = store.execution_summary(request_id)
    events = [event for event in execution["events"] if event.get("evidence")
              and event.get("tool_type") in {"collector", "knowledge_search", "evidence_read"}]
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
                        else _request_prompt(state, "investigation/explanation_guardrails.txt"))
    system = "\n".join((
        snapshot["prompts"][1]["text"].replace(
            "Reference actual incident/source record IDs and collector execution IDs.",
            "Cite only supplied E-labels."),
        snapshot["prompts"][2]["text"].partition("\n[explanation]\n")[2],
        saved_guardrails,
        _request_prompt(state, "collector_tools/time_budget_finish.txt"),
    ))

    skill_instructions, skill_data = skill_runtime.model_context(
        state.get("skill_activation"), include_contracts=False)
    if skill_data is not None:
        system += "\n" + skill_instructions

    def build(prepared_context, views, guidance=None):
        payload = {
            "question": state["original_question"],
            "stop_reason": summary,
            "finalization": details,
            "execution_summary": execution["summary"],
            "unexecuted_collector_requests": unexecuted,
            "unexecuted_collector_requests_omitted": unexecuted_omitted,
            "current_application_check": state.get("current_check"),
            "current_application_check_gap": _current_check_gap(state),
            "evidence": [json.loads(view["text"]) for view in views],
        }
        if skill_data is not None:
            payload["activated_skills"] = skill_data
        if prepared_context is not None:
            payload["incident_context"] = prepared_context
        if guidance:
            payload["evidence_type_guidance"] = guidance
        schema = assessment.citation_schema(assessment.ASSESSMENT_SCHEMA,
                                            _visible_labels(prepared_context, views))
        return [{"role": "system", "content": system + "\nOutput JSON schema:\n" + _json(schema)},
                {"role": "user", "content": _json(payload)}]

    _publish_progress(request_id, state, "preparing_model_input", deadline=deadline,
                      detail=summary)
    budget = min(state["budget"], config.LH_LLM_TOOL_CONTEXT_LENGTH - config.LH_LLM_TOOL_MAX_TOKENS)
    messages, preparation = _prepare_model_inputs(
        snapshot, events, aliases, build, [], budget, model=state.get("model"),
        correlation_reports=state.get("raw_correlation_reports"))
    preparation["info"]["skill_context"] = skill_runtime.input_metadata(
        state.get("skill_activation"), skill_instructions, skill_data)
    if skill_data is not None:
        preparation["skill_input"] = _json({"instructions": skill_instructions, "data": skill_data})
    preparation["info"]["finalization"] = details
    preparation["info"]["finalization_summary"] = summary
    preparation["info"]["planning_messages_included"] = 0
    preparation["info"]["collector_contracts_included"] = False
    preparation["finalization_input"] = messages[-1]["content"]
    visible = set(preparation["info"]["visible_evidence_labels"])
    state["model_evidence_labels"] = sorted(visible)
    state["structured_finish_attempted"] = True
    state["model_turns"] += 1
    timeout = min(_remaining(deadline), config.LH_LLM_TOOL_MODEL_CALL_TIMEOUT_SECONDS)
    _publish_progress(request_id, state, "waiting_for_model", deadline=deadline,
                      model_timeout=timeout, detail=summary)
    try:
        message = _audited_tool_turn(
            request_id, messages, [], timeout, False, {},
            time_budget_finish=not recovery, finish_recovery=recovery,
            redact_evidence=state.get("redact_evidence", True),
            investigation=True, preparation=preparation, snapshot=snapshot,
            request_settings={"mode": state.get("mode", "configured"), "model": state.get("model"),
                              "effective_limits": state["limits"],
                              "finalization_reserve_seconds": _finalization_reserve(state)},
            model=state.get("model"),
            response_schema=assessment.citation_schema(assessment.ASSESSMENT_SCHEMA, visible),
        )
    except EmptyToolResponseError as exc:
        raise ValueError("Structured finalization returned no assessment; saved evidence remains available.") from exc
    _remaining(deadline)
    if message.get("tool_calls"):
        raise ValueError("Structured finalization returned an unexpected tool call.")
    content = str(message.get("content") or "").strip()
    if content.startswith("```") and content.endswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        value = json.loads(content)
    except (TypeError, ValueError) as exc:
        raise ValueError("Structured finalization returned invalid JSON; saved evidence remains available.") from exc
    decision = _validated_assessment_or_draft(
        request_id, state, value, references,
        {ref: kind for ref, kind in references.items() if aliases.get(ref) in visible},
    )
    state["assessment"] = redact(_finish_current_check(request_id, state, decision, forced=True))
    state.pop("time_budget_finish_pending", None)
    state.pop("structured_finish_pending", None)
    state["remaining"] = max(0, deadline - time.monotonic())
    _publish_progress(request_id, state, "completed", reason=(
        "Structured investigation draft retained for citation review; no tool was called."
        if state.get("citation_draft") else
        "Structured final assessment validated from saved evidence; no tool was called."))
    store.record(request_id, {"name": "finish_investigation"},
                 {"finalization": "structured_assessment", "trigger": details["kind"],
                  "response_mode": "assessment_json"},
                 "PARTIAL" if state.get("collection_notice") else "COMPLETED",
                 json.dumps(state["assessment"], ensure_ascii=False))
    return _start_explanation(request_id, state, userid, deadline=deadline)


def _explanation_schema(context, visible, observations):
    snapshot = context.get("investigation_context") or {}
    schema = assessment.ASSESSMENT_SCHEMA
    if snapshot.get("explanation_format_version", 1) >= 2:
        schema = {"type": "object", "properties": {
            "assessment": assessment.ASSESSMENT_SCHEMA,
            "current_status": current_status.status_schema(
                snapshot.get("current_status_policy", {}).get("format_version", 1))},
            "required": ["assessment", "current_status"], "additionalProperties": False}
    return assessment.citation_schema(schema, visible, observations)


def _explanation_messages(context, execution, invocation_id=None):
    events = [event for event in execution["events"] if event.get("evidence")
              and event.get("tool_type", "collector") in {"collector", "knowledge_search", "evidence_read"}]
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
    skill_instructions, skill_data = skill_runtime.model_context(
        context.get("skill_activation"), include_contracts=False)
    system = _request_prompt(context, "collector_tools/evidence_explanation.txt")
    if snapshot:
        saved_prompt = snapshot["prompts"][1]["text"].replace(
            "Reference actual incident/source record IDs and collector execution IDs.",
            "Cite only supplied E-labels.")
        system += "\n" + saved_prompt
        if context.get("assessment") is not None:
            system += "\n" + snapshot["prompts"][2]["text"].partition("\n[explanation]\n")[2]
        saved_guardrails = (snapshot["prompts"][3]["text"] if len(snapshot["prompts"]) > 3
                            else _request_prompt(context, "investigation/explanation_guardrails.txt"))
        system += "\n" + saved_guardrails
    if skill_data is not None:
        system += "\n" + skill_instructions
    # Apply workflow/evidence boundaries to retries too, without rewriting the
    # immutable investigation evidence or its originally captured prompts.
    system += "\n" + _request_prompt(context, "investigation/workflow_metadata_guardrails.txt")
    system += "\n" + _request_prompt(context, "investigation/explanation_findings_consistency.txt")
    original_prior = (assessment.model_assessment(context["assessment"], aliases)
                      if context.get("assessment") is not None else None)
    retained_prior = deepcopy(original_prior)
    list_sections = ("observations", "hypotheses", "contradictions", "missing_evidence", "next_steps")

    def assessment_omissions():
        if original_prior is None:
            return {}
        return {field: len(original_prior[field]) - len(retained_prior[field])
                for field in list_sections}

    def shrink_assessment():
        if retained_prior is None:
            return False
        # Preserve complete claim text and references; remove whole lower-priority
        # items only. Never discard the conclusion or the last observation/gap.
        for field, minimum in (("next_steps", 0), ("hypotheses", 0),
                               ("contradictions", 0), ("observations", 1),
                               ("missing_evidence", 1)):
            if len(retained_prior[field]) > minimum:
                retained_prior[field].pop()
                return True
        return False

    def build(prepared_context, views, guidance=None):
        question_context = {"question": context.get("question", "Explain the saved evidence."),
                            "server_time_utc": store.now()}
        workflow_metadata = {
            "citable_as_incident_evidence": False,
            "collection_notice": context.get("collection_notice", ""),
            "current_application_check": context.get("current_check"),
        }
        previous = context.get("previous_user_messages")
        if previous:
            question_context["previous_user_messages"] = json.loads(bounded_json(previous, 1024))
        payload = {"question_context": question_context, "workflow_metadata": workflow_metadata,
                   "execution_summary": execution["summary"],
                   "evidence": [json.loads(view["text"]) for view in views]}
        if skill_data is not None:
            payload["activated_skills"] = skill_data
        if prepared_context is not None:
            payload["incident_context"] = prepared_context
        if context.get("citation_draft"):
            payload["unvalidated_investigation_draft"] = context["citation_draft"]
        if retained_prior is not None:
            prior = deepcopy(retained_prior)
            visible = set(_visible_labels(prepared_context, views))
            for field in ("observations", "hypotheses", "contradictions", "conclusion"):
                claims = [prior[field]] if field == "conclusion" else prior[field]
                for claim in claims:
                    refs = claim["references"]
                    claim["references"] = [label for label in refs if label in visible]
                    if len(refs) != len(claim["references"]):
                        claim["unavailable_reference_count"] = len(refs) - len(claim["references"])
                        claim["notice"] = "Prior claim; some supporting evidence is omitted from this input."
            payload["prior_assessment"] = prior
            omissions = assessment_omissions()
            if any(omissions.values()):
                payload["prior_assessment_coverage"] = {
                    "omitted_items": omissions,
                    "notice": "Whole assessment items omitted to fit the input budget. "
                              "The saved assessment is unchanged; omitted content is not absent evidence.",
                }
        if (snapshot or {}).get("explanation_format_version", 1) >= 2:
            payload["current_status_observations"] = current_status.observation_context(
                snapshot, execution, aliases, [{"role": "user", "content": _json(payload)}],
                question_context["server_time_utc"])
        if guidance:
            payload["evidence_type_guidance"] = guidance
        instructions = system
        if retained_prior is not None:
            schema = _explanation_schema(context, visible, payload.get("current_status_observations"))
            instructions += "\nOutput JSON schema:\n" + _json(schema)
        return [{"role": "system", "content": instructions},
                {"role": "user", "content": _json(payload)}]
    messages, preparation = _prepare_model_inputs(
        snapshot, events, aliases, build, [],
        context.get("reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH)
        - context.get("reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS),
        model=context.get("reasoning_model", config.LH_LLM_REASONING_MODEL),
        context_length=context.get("reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH),
        max_tokens=context.get("reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS),
        correlation_reports=context.get("raw_correlation_reports"),
        shrink_reasoning=shrink_assessment)
    if original_prior is not None:
        transmitted = json.loads(messages[-1]["content"])["prior_assessment"]
        section_counts = {
            field: {"original_items": len(original_prior[field]),
                    "included_items": len(transmitted[field]),
                    "omitted_items": len(original_prior[field]) - len(transmitted[field])}
            for field in list_sections
        }
        section_counts["conclusion"] = {
            "original_items": 1, "included_items": 1, "omitted_items": 0}
        unavailable_references = {}
        for field in ("observations", "hypotheses", "contradictions", "conclusion"):
            claims = [transmitted[field]] if field == "conclusion" else transmitted[field]
            unavailable_references[field] = sum(
                claim.get("unavailable_reference_count", 0) for claim in claims)
        preparation["info"]["assessment_retention"] = {
            "policy": "full_prompt_budget",
            "compacted": any(assessment_omissions().values()),
            "original_chars": len(_json(original_prior)),
            "transmitted_chars": len(_json(transmitted)),
            "sections": section_counts,
            "unavailable_reference_counts": unavailable_references,
            "conclusion_preserved": True,
        }
    preparation["info"]["skill_context"] = skill_runtime.input_metadata(
        context.get("skill_activation"), skill_instructions, skill_data)
    if skill_data is not None:
        preparation["skill_input"] = _json({"instructions": skill_instructions, "data": skill_data})
    context["model_evidence_labels"] = preparation["info"]["visible_evidence_labels"]
    context["context_preparation"] = preparation["info"]
    if invocation_id:
        _record_prepared_inputs(execution["request_id"], invocation_id, preparation, snapshot,
                                stage="explanation",
                                redact_evidence=execution.get("evidence_redaction_enabled", True))
    return messages


def _validated_assessment_or_draft(request_id, state, value, references, visible):
    try:
        decision = assessment.validate_model_assessment(
            value, state.get("evidence_aliases", {}), visible, saved_references=references,
            sources=state["investigation_context"].get("evidence", []))
    except assessment.CitationReviewRequired as exc:
        review = _audit_copy(exc.review, state.get("redact_evidence", True))
        state["citation_draft"] = review
        state["collection_notice"] = (state.get("collection_notice", "")
            + " Investigation draft needs citation review; it is not a validated assessment.").strip()
        text = _json(review)
        store.record_evidence_view(request_id, None, None, "assessment_citation_draft",
            text, text, len(text), {"citation_warnings": review["warnings"],
                                      "validated_assessment": False})
        return state.get("assessment") or assessment.partial(
            "The investigation draft needs citation review. Saved draft and evidence are retained.")
    state.pop("citation_draft", None)
    return decision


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
        context["current_check"] = state.get("current_check")
        context["loop_progress"] = state.get("loop_progress")
    if state.get("citation_draft"):
        context["citation_draft"] = deepcopy(state["citation_draft"])
    if state.get("skill_activation"):
        context["skill_activation"] = deepcopy(state["skill_activation"])
    context["raw_correlation_reports"] = state.get("raw_correlation_reports", [])
    if "rawlog_skills_snapshot" in state:
        # Preserve selection for history/retries; explanation does not receive
        # these stage-specific instructions as its own skill activation.
        context["rawlog_skills_snapshot"] = deepcopy(state["rawlog_skills_snapshot"])
    if "prompt_set_snapshot" in state:
        context["prompt_set_snapshot"] = deepcopy(state["prompt_set_snapshot"])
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
    _record_unstarted_raw_correlation(request_id, state)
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



def review_explanation(request_id: str, userid: str, *, origin_software: str,
                       reasoning_model: str | None = None) -> dict:
    if not config.LH_LLM_TOOL_CALLING_ENABLED:
        raise ValueError("Collector assistant is disabled.")
    selected = rca_profiles.resolve_reasoning_model(reasoning_model)
    attempt = store.begin_review(request_id, userid, origin_software,
                                 config.LH_LLM_REASONING_REVIEW_TIMEOUT_SECONDS, selected)
    basis = attempt["basis"]
    store.update_progress(request_id, {"phase": "reviewing_conclusion", "phase_started_at": store.now(),
        "processing_deadline_at": None, "model_call_deadline_at": None,
        "explanation_deadline_at": _utc_deadline(config.LH_LLM_REASONING_REVIEW_TIMEOUT_SECONDS),
        "detail": "On-demand review of the saved explanation and its exact evidence input."})
    audit_id = store.record(request_id, {"name": "conclusion_review"},
        {"review_id": attempt["review_id"], "attempt_id": attempt["attempt_id"], "model": selected},
        "RUNNING", "On-demand review of saved explanation and exact input; no collection.", tool_type="review")
    try:
        review = _review_conclusion(request_id, attempt, basis["draft"], basis["messages"],
            time.monotonic() + config.LH_LLM_REASONING_REVIEW_TIMEOUT_SECONDS,
            redaction_enabled=store.execution_summary(request_id).get("evidence_redaction_enabled", True))
        labels = store.assessment_citation_labels(request_id,
            attempt["context"].get("investigation_context"), attempt["context"].get("evidence_aliases"))
        if review["status"] == "COMPLETED":
            response = ("On-demand conclusion review: " + review["outcome"] +
                " — provisional AI review, not execution approval.\n\n" +
                current_status.render(review.get("current_status"), labels) + "\n\n" +
                assessment.render(review["assessment"], labels))
        else:
            response = "On-demand conclusion review " + review["status"] + ": " + review["reason"] + " Completed explanation retained."
        if (attempt["context"].get("loop_progress") or {}).get("partial"):
            response = "PARTIAL INVESTIGATION — " + attempt["context"].get("collection_notice", "") + "\n\n" + response
        store.finish_review(request_id, attempt["review_id"], review, response)
        store.record(request_id, {"name": "conclusion_review"}, {}, review["status"], response,
                     call_id=audit_id, tool_type="review")
        return _reply(request_id, "COMPLETED", response)
    except store.RequestStopped:
        return _stopped_reply(request_id)


def _review_conclusion(request_id, attempt, draft, evidence_messages, deadline, *,
                       redaction_enabled=True):
    """One explicit evidence-bounded review with an independent deadline."""
    context = attempt["context"]
    snapshot = context.get("investigation_context") or {}
    status_version = snapshot.get("current_status_policy", {}).get("format_version", 0)
    model = context.get("reasoning_model", config.LH_LLM_REASONING_MODEL)
    context_length = context.get("reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH)
    max_tokens = context.get("reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS)
    aliases = context.get("evidence_aliases", {})
    visible = set(context.get("model_evidence_labels", []))
    references = {ref: kind for ref, kind in context.get("evidence_references", {}).items()
                  if aliases.get(ref) in visible}
    started = time.monotonic()
    record = {"status": "SKIPPED", "reason": "Review has not run.", "draft": draft,
              "assessment": None, "issues": [], "outcome": None,
              "notice": "AI review is provisional; it does not approve remediation execution.",
              "current_status": current_status.unknown("No completed current-status review is available.", status_version)}
    invocation_id = None
    metadata, error, dispatched = {}, None, False
    try:
        invocation_id = store.begin_invocation(request_id, "conclusion_review", {
            **redact_audit_metadata(store.settings_snapshot()), "model": model,
            "LH_LLM_REASONING_MODEL": model, "LH_LLM_REASONING_CONTEXT_LENGTH": context_length,
            "LH_LLM_REASONING_MAX_TOKENS": max_tokens,
            "LH_LLM_REASONING_REVIEW_TIMEOUT_SECONDS": config.LH_LLM_REASONING_REVIEW_TIMEOUT_SECONDS,
            "investigation_model": context.get("model"), "mode": context.get("mode"),
        }, config.LH_LLM_PROVIDER, attempt["attempt_id"])
        if deadline <= time.monotonic():
            raise TimeoutError("No review time remains for conclusion review.")
        store.update_progress(request_id, {"phase": "reviewing_conclusion", "phase_started_at": store.now(),
            "detail": "Reviewing the draft against saved evidence; no collectors will run."})
        observations = current_status.observation_context(
            snapshot, store.execution_summary(request_id), aliases, evidence_messages, store.now()) if status_version else None
        schema = assessment.citation_schema(
            conclusion_review.response_schema(status_version), visible, observations)
        messages = conclusion_review.prepare_messages(
            snapshot.get("conclusion_review_prompt"), draft, aliases, evidence_messages,
            status_version=status_version, observations=observations, schema=schema)
        estimated = _input_tokens(messages, [], model)
        info = {"policy_version": "rca-conclusion-review-v1", "estimated_input_tokens": estimated,
                "reserved_output_tokens": max_tokens, "input_budget_tokens": context_length - max_tokens,
                "context_length_tokens": context_length, "visible_evidence_labels": sorted(visible),
                "system_prompt_sha256": sha256(messages[0]["content"].encode("utf-8")).hexdigest()}
        metadata["context_preparation"] = info
        if estimated > context_length - max_tokens:
            raise ContextBudgetError("Review draft plus its complete supplied evidence cannot fit the reasoning context; no evidence was silently dropped.")
        store.record_evidence_view(request_id, None, invocation_id, "conclusion_review_input",
            evidence_messages[-1]["content"], messages[-1]["content"],
            len(messages[-1]["content"]), {**info,
                "sensitive_value_redaction_enabled": redaction_enabled,
                "notice": "Reuses explanation evidence and coverage; adds draft, removes earlier provisional assessment."})
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("Review preparation exhausted the remaining reasoning time.")
        store.invocation_dispatch(invocation_id, timeout)
        dispatched = True
        response = str(redact(get_llm_client().explain_collector_evidence(
            messages, timeout=timeout, audit_callback=metadata.update,
            response_schema=schema, model=model,
            context_length=context_length, max_tokens=max_tokens,
            cancel_check=lambda: store.raise_if_stopped(request_id)))).strip()
        if deadline <= time.monotonic():
            raise TimeoutError("Conclusion review returned after its review deadline.")
        if response.startswith("```") and response.endswith("```"):
            response = response.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        validated = conclusion_review.validate_response(json.loads(response), draft, aliases, references,
            status_version=status_version, observations=observations)
        _record_status_validation(
            request_id, attempt, validated.pop("current_status_validation", None), invocation_id,
            redaction_enabled=redaction_enabled)
        record.update(validated, status="COMPLETED", reason="One evidence-bounded AI review completed.")
    except store.RequestStopped:
        record.update(status="CANCELLED", reason="Stopped by user; completed draft retained in this review audit.")
        metadata["conclusion_review"] = record
        if invocation_id is not None:
            store.finish_invocation(invocation_id, (time.monotonic() - started) * 1000,
                                    "Stopped by user.", redact_audit_metadata(metadata))
        raise
    except Exception as exc:
        error = str(redact(str(exc)))
        record.update(status="FAILED" if dispatched else "SKIPPED", reason=error)
        record["current_status"] = current_status.unknown("Current status is unknown because conclusion review did not complete: " + error[:700], status_version)
    metadata["conclusion_review"] = record
    if invocation_id is not None:
        try:
            store.finish_invocation(invocation_id, (time.monotonic() - started) * 1000, error,
                                    redact_audit_metadata(metadata))
        except Exception as exc:
            record.update(status="FAILED", reason="Conclusion review audit could not be saved: " + str(redact(str(exc))))
            record["current_status"] = current_status.unknown("The current-status review could not be saved reliably.", status_version)
    return record


def _record_status_validation(request_id, attempt, diagnostic, invocation_id, *, redaction_enabled):
    """Keep status diagnostics separate from incident evidence and model metadata."""
    if diagnostic is None:
        return
    protected = _audit_copy(diagnostic, redaction_enabled)
    original = _json(protected)
    # Preserve the error and fallback fields even when malformed model output
    # needs a bounded submitted-value preview.
    submitted = protected.pop("submitted_current_status", None)
    protected["submitted_current_status"] = json.loads(bounded_json(submitted, 12000))
    observations = protected.get("eligible_application_observations", [])
    protected["eligible_application_observations"] = observations[:100]
    protected["omitted_observation_count"] = max(0, len(observations) - 100)
    labels = protected.get("eligible_evidence_labels", [])
    protected["eligible_evidence_labels"] = labels[:200]
    protected["omitted_evidence_label_count"] = max(0, len(labels) - 200)
    error = protected.get("validation_error")
    if isinstance(error, str):
        protected["validation_error"] = error[:4000]
        protected["validation_error_omitted_chars"] = max(0, len(error) - 4000)
    protected["capture"] = {
        "submitted_limit_chars": 12000, "error_limit_chars": 4000,
        "original_diagnostic_chars": len(original),
        "submitted_original_chars": len(_json(submitted)),
        "submitted_truncated": len(_json(submitted)) > 12000,
        "sensitive_value_redaction_enabled": redaction_enabled,
    }
    store.record(request_id, {"name": "Current-status validation"},
                 {"attempt_id": attempt["attempt_id"], "invocation_id": invocation_id},
                 "STATUS_FALLBACK" if protected.get("fallback_applied") else "STATUS_VALIDATED",
                 _json(protected), tool_type="current_status_validation")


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
    review_basis = None
    citation_review = None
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
        schema = None
        if context.get("assessment") is not None:
            observations = json.loads(messages[-1]["content"]).get("current_status_observations", {})
            schema = _explanation_schema(context, context["model_evidence_labels"], observations)
        response = str(redact(get_llm_client().explain_collector_evidence(
            messages, timeout=timeout, audit_callback=metadata.update, response_schema=schema,
            model=context.get("reasoning_model", config.LH_LLM_REASONING_MODEL),
            context_length=context.get("reasoning_context_length", config.LH_LLM_REASONING_CONTEXT_LENGTH),
            max_tokens=context.get("reasoning_max_tokens", config.LH_LLM_REASONING_MAX_TOKENS),
            cancel_check=lambda: store.raise_if_stopped(request_id))))
        if attempt["context"].get("assessment") is not None:
            value = response.strip()
            if value.startswith("```") and value.endswith("```"):
                value = value.split("\n", 1)[1].rsplit("```", 1)[0].strip()
            references = store.assessment_references(request_id, attempt["context"]["investigation_context"])
            decoded = json.loads(value)
            modern = (context.get("investigation_context") or {}).get("explanation_format_version", 1) >= 2
            decision = assessment.validate_model_assessment(
                decoded.get("assessment") if modern and isinstance(decoded, dict) else decoded, attempt["context"].get("evidence_aliases", {}),
                {ref: kind for ref, kind in references.items()
                 if attempt["context"].get("evidence_aliases", {}).get(ref)
                 in attempt["context"].get("model_evidence_labels", [])},
                saved_references=references,
                sources=context["investigation_context"].get("evidence", []),
            )
            status_version = (context.get("investigation_context") or {}).get(
                "current_status_policy", {}).get("format_version", 1)
            status = current_status.unknown(
                "No validated current application observations were supplied.", status_version)
            if modern:
                # Status validation is independent: invalid status cannot discard a valid assessment.
                checked = conclusion_review.validate_response({
                    "outcome": "INCONCLUSIVE", "issues": [],
                    "assessment": decoded["assessment"], "current_status": decoded.get("current_status")},
                    decision, context["evidence_aliases"],
                    {ref: kind for ref, kind in references.items()
                     if context["evidence_aliases"].get(ref) in context.get("model_evidence_labels", [])},
                    status_version=status_version, observations=observations)
                status = checked["current_status"]
                _record_status_validation(
                    request_id, attempt, checked.get("current_status_validation"), invocation_id,
                    redaction_enabled=execution.get("evidence_redaction_enabled", True))
                metadata["context_preparation"]["validation_warnings"] = checked.get("validation_warnings", [])
            review_basis = {"draft": decision, "messages": messages,
                            "context": json.loads(json.dumps(context)), "current_status": status}
            store.record_evidence_view(request_id, None, invocation_id, "explanation_review_basis",
                messages[-1]["content"], messages[-1]["content"], len(messages[-1]["content"]),
                {"notice": "Exact explanation evidence input retained for optional review."})
            citation_labels = store.assessment_citation_labels(
                request_id, attempt["context"].get("investigation_context"),
                attempt["context"].get("evidence_aliases"),
            )
            response = current_status.render(status, citation_labels) + "\n\nConclusion review: Not requested. Use Review conclusion & evidence for an optional AI review.\n\n" + assessment.render(decision, citation_labels)
            if (attempt["context"].get("loop_progress") or {}).get("partial"):
                response = "PARTIAL INVESTIGATION — " + attempt["context"].get("collection_notice", "") + "\n\n" + response
    except store.RequestStopped:
        return _stopped_reply(request_id)
    except assessment.CitationReviewRequired as exc:
        citation_review = redact(exc.review)
        citation_review["model_output"] = response
        metadata["citation_review"] = {"status": "NEEDS_CITATION_REVIEW",
                                       "warnings": citation_review["warnings"]}
        labels = store.assessment_citation_labels(
            request_id, context.get("investigation_context"), context.get("evidence_aliases"))
        response = assessment.render_citation_draft(citation_review, labels)
        text = _json(citation_review)
        store.record_evidence_view(request_id, None, invocation_id, "explanation_citation_draft",
            text, text, len(text), {"citation_warnings": citation_review["warnings"],
                                      "validated_assessment": False})
    except Exception as exc:
        if isinstance(exc, ContextBudgetError) and exc.preparation:
            metadata["context_preparation"] = redact_audit_metadata(exc.preparation)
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
    event_status = ("EXPLANATION_FAILED" if error else
                    "EXPLANATION_NEEDS_CITATION_REVIEW" if citation_review else "EXPLANATION_COMPLETED")
    store.record(request_id, target, {}, event_status, error or response, call_id=audit_id)
    store.finish_explanation(request_id, attempt["attempt_id"], response, error,
                             review_basis=review_basis, citation_review=citation_review)
    try:
        logger.info("Collector explanation: request_id=%s attempt=%s status=%s elapsed_seconds=%.2f",
                    request_id, attempt["attempts"], "FAILED" if error else
                    "NEEDS_CITATION_REVIEW" if citation_review else "COMPLETED",
                    time.monotonic() - started)
    except Exception:
        pass
    return _reply(request_id, "FAILED" if error else
                  "NEEDS_CITATION_REVIEW" if citation_review else "COMPLETED", response)


def _audited_tool_turn(request_id, messages, tools, timeout, require_tool,
                       evidence_call_ids, *, narration_correction=False, finish_recovery=False,
                       time_budget_finish=False, no_progress_recovery=False,
                       redact_evidence=True, investigation=False, empty_response_recovery=False,
                       preparation=None, snapshot=None, request_settings=None, model=None,
                       response_schema=None):
    started = time.monotonic()
    stage = ("time_budget_finish" if time_budget_finish else
             "finish_recovery" if finish_recovery else
             "no_progress_recovery" if no_progress_recovery else
             "empty_response_recovery" if empty_response_recovery else
             "narration_correction" if narration_correction else
             "investigation_evaluation" if investigation else "discovery_tool_selection")
    invocation_id = store.begin_invocation(request_id, stage,
                                           {**redact_audit_metadata(store.settings_snapshot()),
                                            **({"LH_LLM_TOOL_MODEL": model} if model else {}),
                                            **(request_settings or {})},
                                           config.LH_LLM_PROVIDER)
    dispatched = False
    metadata, error = {}, None
    try:
        if preparation:
            metadata["context_preparation"] = preparation["info"]
            _record_prepared_inputs(request_id, invocation_id, preparation, snapshot,
                                    stage=("time_budget_finalization" if time_budget_finish else
                                           "structured_finalization" if finish_recovery and response_schema is not None
                                           else "dispatcher"),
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
        dispatched = True
        return get_llm_client().complete_tool_turn(messages, tools, timeout=remaining,
                                                   require_tool=require_tool, audit_callback=metadata.update,
                                                   model=model, response_schema=response_schema,
                                                   cancel_check=lambda: store.raise_if_stopped(request_id))
    except Exception as exc:
        error = str(redact(str(exc)))
        if dispatched and investigation and response_schema is None:
            from litellm.exceptions import InternalServerError, Timeout as LiteLLMTimeout
            if isinstance(exc, (LiteLLMTimeout, TimeoutError)):
                raise _ModelTurnTimeout(error) from exc
            if (tools and isinstance(exc, InternalServerError)
                    and exc.llm_provider in {"ollama", "ollama_chat"}
                    and re.search(r'"error"\s*:\s*"XML syntax error on line \d+: unexpected EOF"', str(exc))):
                raise _ModelToolParseError(error) from exc
        raise
    finally:
        store.finish_invocation(invocation_id, (time.monotonic() - started) * 1000, error, redact_audit_metadata(metadata))
