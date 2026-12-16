"""Current-impact claims bounded to recent observations actually shown to AI."""

from datetime import UTC, datetime, timedelta
import json
import re

from loghawk.builtin_tasks.contracts import validate_arguments


CURRENT_STATUS_SCHEMA = {
    "type": "object", "properties": {
        "status": {"type": "string", "enum": ["ONGOING", "RECOVERY_OBSERVED", "UNKNOWN"]},
        "references": {"type": "array", "maxItems": 10,
                       "items": {"type": "string", "minLength": 2, "maxLength": 200}},
        "reason": {"type": "string", "minLength": 1, "maxLength": 1000},
        "limitations": {"type": "array", "maxItems": 8,
                        "items": {"type": "string", "minLength": 1, "maxLength": 500}},
    }, "required": ["status", "references", "reason", "limitations"],
    "additionalProperties": False,
}


CHECK_SCHEMA = {
    "type": "object", "properties": {
        "required": {"type": "boolean"},
        "status": {"type": "string", "enum": ["pending", "not_required", "attempted", "skipped"]},
        "reason": {"type": "string", "minLength": 20, "maxLength": 1000},
        "collector_call_ids": {"type": "array", "maxItems": 20,
                               "items": {"type": "string", "minLength": 1, "maxLength": 200}},
        "skip_reason": {"type": "string", "enum": ["none", "no_eligible_collector",
                         "missing_input", "execution_denied", "budget_exhausted"]},
    }, "required": ["required", "status", "reason", "collector_call_ids", "skip_reason"],
    "additionalProperties": False,
}


# Model-facing references declare their ID type; saved checkpoints keep Call IDs.
CHECK_TOOL_SCHEMA = json.loads(json.dumps(CHECK_SCHEMA))
CHECK_TOOL_SCHEMA["properties"].pop("collector_call_ids")
CHECK_TOOL_SCHEMA["properties"]["collector_references"] = {
    "type": "array", "maxItems": 20,
    "items": {
        "type": "object", "properties": {
            "id_type": {"type": "string", "enum": ["call_id", "run_id"]},
            "id": {"type": "string", "minLength": 1, "maxLength": 200},
        }, "required": ["id_type", "id"], "additionalProperties": False,
    },
}
CHECK_TOOL_SCHEMA["required"] = [
    "collector_references" if key == "collector_call_ids" else key
    for key in CHECK_TOOL_SCHEMA["required"]
]


def resolve_check_references(value, events, reference_audit):
    """Resolve explicitly typed IDs using only this request's saved events."""
    submitted = validate_arguments(CHECK_TOOL_SCHEMA, value)
    by_call_id = {event["call_id"]: event for event in events}
    resolved = []
    for reference in submitted["collector_references"]:
        identifier = reference["id"]
        if reference["id_type"] == "call_id":
            event = by_call_id.get(identifier)
            if event is None:
                raise ValueError(f"Unknown call_id: {identifier}. If supplying a collector "
                                 "execution ID, declare id_type=run_id.")
        else:
            matches = [event for event in events
                       if event.get("tool_type") == "collector"
                       and event.get("run_id") == identifier]
            if not matches:
                raise ValueError(f"Unknown run_id: {identifier} in this RCA request.")
            if len(matches) != 1:
                raise ValueError(f"Ambiguous run_id: {identifier}. Supply an exact call_id.")
            event = matches[0]
        resolved.append(event["call_id"])
        reference_audit.append({"submitted": reference,
                                "resolved_call_id": event["call_id"],
                                "collector": event.get("collector")})
    result = dict(submitted)
    result.pop("collector_references")
    result["collector_call_ids"] = list(dict.fromkeys(resolved))
    return result


def _application_candidate(event):
    """Exclude known metadata/infra queries; AI must still judge application meaning."""
    if event.get("collector") in {"kubernetes-pods", "kubernetes-deployment-config", "prometheus-discover", "jira-issue-search"}:
        return False
    query = (event.get("arguments") or {}).get("query", "")
    if isinstance(query, str):
        unquoted = re.sub(r'"(?:\\.|[^"\\])*"', '""', query)
        if re.search(r"\b(?:up|(?:kube_|node_|process_|prometheus_|scrape_)[a-zA-Z0-9_:]*)\b", unquoted):
            return False
    return True


def workflow_context(snapshot, checkpoint, events, now):
    """Describe current-check progress without executing or updating it."""
    if not checkpoint or not checkpoint.get("required") or checkpoint.get("status") != "pending":
        return None
    captured, upper = _instant(snapshot.get("captured_at")), _instant(now)
    if captured is None or upper is None or upper < captured:
        return None
    lower = captured - timedelta(
        seconds=snapshot.get("current_status_policy", {}).get("lookback_seconds", 300))
    stamp = lambda value: value.isoformat(timespec="microseconds").replace("+00:00", "Z")
    window = {
        "start_time": stamp(max(lower, upper - timedelta(seconds=300))),
        "end_time": stamp(upper),
    }
    discoveries = []
    qualifying = []
    for event in events:
        if event.get("tool_type") != "collector":
            continue
        if event.get("collector") == "prometheus-discover":
            if event.get("status") != "COMPLETED":
                continue
            try:
                _recent_collection_scope(
                    event.get("arguments") or {}, snapshot, now, require_bounds=True)
                saved = json.loads(event.get("evidence") or "null")
            except (ValueError, TypeError):
                continue
            result = saved.get("result") if isinstance(saved, dict) else None
            data = result.get("data") if isinstance(result, dict) else None
            if not isinstance(data, dict) or data.get("kind") != "prometheus_discovery":
                continue
            operation = data.get("operation")
            if operation not in {"metric_names", "scoped_metric_names", "metric_details"}:
                continue
            names = data.get("metric_names")
            names = names if isinstance(names, list) else []
            discoveries.append({
                "call_id": event["call_id"],
                "operation": operation,
                "metric_name": (event.get("arguments") or {}).get("metric_name"),
                "metric_names": names[:12],
                "summary_names_omitted": max(0, len(names) - 12),
                "truncated": data.get("truncated"),
            })
            continue
        if event.get("status") not in {"COMPLETED", "FAILED"}:
            continue
        candidate = {
            "required": True, "status": "attempted",
            "reason": "A recorded collector run is available for checkpoint validation.",
            "collector_call_ids": [event["call_id"]], "skip_reason": "none",
        }
        try:
            validate_check(candidate, checkpoint, snapshot, events,
                           limits={}, counts={}, remaining_seconds=0, now=now)
        except (ValueError, TypeError):
            continue
        qualifying.append(event["call_id"])
    latest = discoveries[-1] if discoveries else None
    step = (
        "record_attempt" if qualifying else
        "query_outcomes" if latest and latest["operation"] == "metric_details" else
        "inspect_metric" if latest else "discover_metrics"
    )
    return {
        "suggested_next_step": step,
        "suggested_recent_window": window,
        "recent_discoveries": discoveries[-3:],
        "older_discoveries_omitted": max(0, len(discoveries) - 3),
        "qualifying_collector_call_ids": qualifying[-6:],
        "older_qualifying_calls_omitted": max(0, len(qualifying) - 6),
    }


def _recent_collection_scope(arguments, snapshot, now, *, require_bounds=False):
    """Validate collection scope, separately from event values or health meaning."""
    captured, upper = _instant(snapshot.get("captured_at")), _instant(now)
    if captured is None or upper is None:
        raise ValueError("Current-check timestamps are unavailable.")
    lower = captured - timedelta(seconds=snapshot.get("current_status_policy", {}).get("lookback_seconds", 300))
    example_start = max(lower, upper - timedelta(seconds=300))
    stamp = lambda point: point.isoformat(timespec="microseconds").replace("+00:00", "Z")
    scope_hint = (
        "Allowed UTC bounds: " + stamp(lower) + " through " + stamp(upper) + ". "
        "Suggested recent window: start_time=" + stamp(example_start)
        + ", end_time=" + stamp(upper) + ". "
        "Do not reuse historical incident dates or choose a future end time. "
        "Historical collection can resume after the current checkpoint is attempted "
        "or explicitly skipped with a supported reason. This validation did not start a collector."
    )
    if require_bounds and not {"start_time", "end_time"} <= set(arguments):
        missing = sorted({"start_time", "end_time"} - set(arguments))
        raise ValueError("Current-check discovery is missing " + ", ".join(missing)
                         + "; explicit recent bounds are required. " + scope_hint)
    for field in ("start_time", "end_time", "time"):
        if field in arguments:
            point = _instant(arguments[field])
            if point is None or not lower <= point <= upper:
                raise ValueError("Current-check " + field
                                 + " is invalid or outside the allowed UTC bounds. " + scope_hint)
    query = arguments.get("query", "")
    if isinstance(query, str):
        unquoted = re.sub(r'"(?:\\.|[^"\\])*"', '""', query)
        if re.search(r"\boffset\b|@", unquoted):
            raise ValueError("Use a separate current application query without historical offset/@ modifiers for the current check.")


def validate_collection(target, arguments, snapshot, now):
    """Reject wrong-scope collection before it runs during the pending phase."""
    if target.get("name") == "prometheus-discover":
        _recent_collection_scope(arguments, snapshot, now, require_bounds=True)
        operation = arguments.get("operation")
        name = arguments.get("metric_name", arguments.get("metric_prefix", ""))
        if operation != "scoped_metric_names" and not _application_candidate({
                "arguments": {"query": name}}):
            raise ValueError("Current application outcomes are pending. Discover application metric names using scoped_metric_names with observed labels; kube_/up/readiness metrics cannot answer this objective. Historical infrastructure discovery can resume afterward.")
        return
    if not _application_candidate({"collector": target.get("name"), "arguments": arguments}):
        raise ValueError("Current application outcomes are pending. This collector/query supplies configuration, readiness or infrastructure metrics. Discover and query recent application outcomes first, or record a supported skip reason. No collector ran.")
    _recent_collection_scope(arguments, snapshot, now)


def validate_skip_discovery(discoveries):
    """Require saved availability evidence, not a model's assertion of absence."""
    names = ("prometheus-query", "prometheus-query-range")
    latest = {}
    empty_catalog = None
    for discovery in discoveries:
        arguments, payload = discovery.get("arguments"), discovery.get("result")
        call_id = discovery.get("discovery_call_id")
        if not isinstance(arguments, dict) or not isinstance(payload, dict) or not call_id:
            continue
        query = str(arguments.get("query", "")).strip().lower()
        collectors = payload.get("collectors")
        if not isinstance(collectors, list):
            continue
        complete = (arguments.get("offset", 0) == 0
                    and payload.get("next_offset") is None
                    and payload.get("skipped_oversized") == 0
                    and not payload.get("argument_schemas_omitted"))
        if collectors:
            empty_catalog = None
        if not query:
            empty_catalog = ({"scope": "eligible_collector_catalog",
                              "discovery_call_id": call_id,
                              "eligible_collector_count": 0}
                             if complete and not collectors
                             and payload.get("total_matches") == 0 else None)
            if empty_catalog is not None:
                # A newer complete empty catalog supersedes earlier availability.
                latest.clear()
        if query in names:
            # A newer incomplete lookup cannot inherit an older absence finding.
            latest[query] = None
            availability = payload.get("availability")
            reasons = availability.get("reasons") if isinstance(availability, dict) else None
            if (complete and not collectors and payload.get("total_matches") == 0
                    and payload.get("requested_collector") == query
                    and isinstance(availability, dict)
                    and availability.get("status") == "UNAVAILABLE"
                    and isinstance(reasons, list) and reasons
                    and all(isinstance(reason, str) and reason.strip() for reason in reasons)):
                check = {"collector": query, "availability": "UNAVAILABLE",
                         "discovery_call_id": call_id,
                         "reasons": [reason[:500] for reason in reasons[:8]]}
                if len(reasons) > 8 or any(len(reason) > 500 for reason in reasons[:8]):
                    check["reasons_bounded"] = True
                latest[query] = check
        for collector in collectors:
            if isinstance(collector, dict) and collector.get("name") in names:
                latest[collector["name"]] = {
                    "collector": collector["name"], "availability": "ELIGIBLE",
                    "discovery_call_id": call_id}
    if any(check and check["availability"] == "ELIGIBLE" for check in latest.values()):
        raise ValueError("Saved discovery returned an eligible application-query collector. "
                         "Use its contract or explain the actual collection blocker; "
                         "no_eligible_collector is not supported. No collector was executed "
                         "and the current check remains pending.")
    if empty_catalog is not None:
        return empty_catalog
    if all(latest.get(name) and latest[name]["availability"] == "UNAVAILABLE" for name in names):
        return {"scope": "builtin_prometheus_query_collectors",
                "checks": [latest[name] for name in names],
                "other_collector_availability": "not_established"}
    raise ValueError("Metric-name discovery does not establish that application-query "
                     "collectors are unavailable. Discover the exact prometheus-query and "
                     "prometheus-query-range contracts. Use an eligible contract, or report "
                     "a supported blocker. No collector was executed and the current check "
                     "remains pending.")


def validate_check(value, previous, snapshot, events, *, limits, counts, remaining_seconds, now,
                   discoveries=None, reference_audit=None):
    """Check a model-declared obligation against actual request audit events."""
    if isinstance(value, dict) and "collector_references" in value:
        value = resolve_check_references(
            value, events, reference_audit if reference_audit is not None else [])
    result = validate_arguments(CHECK_SCHEMA, value)
    if previous and previous.get("required") and not result["required"]:
        raise ValueError("A required current check cannot be downgraded within this request.")
    status = result["status"]
    ids = list(dict.fromkeys(result["collector_call_ids"]))
    if not result["required"]:
        if status != "not_required" or ids or result["skip_reason"] != "none":
            raise ValueError("A historical-only declaration needs not_required, no call IDs and skip_reason=none.")
        return result
    if status == "not_required":
        raise ValueError("A required current check cannot be marked not_required.")
    if status == "pending":
        if ids or result["skip_reason"] != "none":
            raise ValueError("A pending check has no execution IDs or skip reason yet.")
        if previous:
            raise ValueError(
                "The current check is already classified. Repeating pending does not collect "
                "evidence. Use available collector contracts to request application outcomes, "
                "record a supported skip, or finish with current impact unverified.")
    elif status == "attempted":
        if not ids or result["skip_reason"] != "none":
            raise ValueError("An attempted check needs recorded collector call IDs and skip_reason=none.")
        by_id = {event["call_id"]: event for event in events}
        captured, upper = _instant(snapshot.get("captured_at")), _instant(now)
        if captured is None or upper is None:
            raise ValueError("Current-check timestamps are unavailable.")
        for call_id in ids:
            event = by_id.get(call_id)
            if (not event or event.get("tool_type") != "collector"
                    or event.get("status") not in {"COMPLETED", "FAILED"}
                    or not event.get("run_id")):
                raise ValueError(f"Call {call_id} is not a completed or failed collector "
                                 "execution in this request.")
            if not _application_candidate(event):
                raise ValueError(f"Call {call_id} ({event.get('collector', 'unknown')}) provides "
                                 "nonqualifying evidence. Readiness, configuration and discovery "
                                 "cannot satisfy the application-outcome checkpoint. "
                                 "Cite an application-outcome query reference only.")
            # execution_summary exposes the saved evidence envelope, not audit timestamps.
            try:
                saved = json.loads(event.get("evidence") or "null")
            except (TypeError, ValueError):
                saved = None
            recorded = _instant(saved.get("recorded_at")) if isinstance(saved, dict) else None
            if recorded is None or not captured <= recorded <= upper:
                raise ValueError("The current-check collector must have a collection record from this request.")
            _recent_collection_scope(event.get("arguments") or {}, snapshot, now)
    elif status == "skipped":
        if ids or result["skip_reason"] == "none":
            raise ValueError("A skipped check needs a specific skip reason and no executed call IDs.")
        reason = result["skip_reason"]
        strict_skip = snapshot.get("current_check_skip_validation_version") == 1
        if strict_skip:
            explanation = result["reason"].strip().casefold().replace("_", " ")
            if explanation == reason.replace("_", " "):
                raise ValueError("Explain the actual collection blocker; repeating the "
                                 "skip_reason category is not sufficient.")
        if reason == "no_eligible_collector" and strict_skip:
            result["skip_evidence"] = validate_skip_discovery(discoveries or [])
        elif reason == "no_eligible_collector" and not counts.get("discovery_calls"):
            raise ValueError("Discover eligible collectors before reporting that none is available.")
        if reason == "execution_denied" and not any(
                event.get("tool_type") == "collector" and event.get("status") == "CANCELLED" for event in events):
            raise ValueError("An execution-denied skip needs a recorded cancelled collector request.")
        if reason == "budget_exhausted" and not (
                counts.get("model_turns", 0) >= limits.get("MAX_MODEL_TURNS", 0) - 1
                or counts.get("execution_requests", 0) >= limits.get("MAX_EXECUTION_REQUESTS", 0)
                or remaining_seconds <= 0):
            raise ValueError("Useful request capacity remains; attempt the current check or give the actual blocking reason.")
    result["collector_call_ids"] = ids
    return result


def checkpoint_reference_feedback(value, previous, snapshot, events, *,
                                  limits, counts, remaining_seconds, now):
    """Explain each typed reference without accepting or changing a checkpoint."""
    if (not isinstance(value, dict) or value.get("required") is not True
            or value.get("status") != "attempted"
            or "collector_references" not in value):
        return None
    try:
        submitted = validate_arguments(CHECK_TOOL_SCHEMA, value)
    except (ValueError, TypeError):
        return None

    options = {
        "limits": limits, "counts": counts,
        "remaining_seconds": remaining_seconds, "now": now,
    }
    results = []
    qualifying = []
    for reference in submitted["collector_references"]:
        single = {**submitted, "collector_references": [reference]}
        resolution = []
        item = {"submitted": reference}
        try:
            checkpoint = validate_check(
                single, previous, snapshot, events,
                reference_audit=resolution, **options)
        except (ValueError, TypeError) as exc:
            item.update(status="rejected", error=str(exc))
        else:
            item["status"] = "qualifying"
            for call_id in checkpoint["collector_call_ids"]:
                normalized = {"id_type": "call_id", "id": call_id}
                if normalized not in qualifying:
                    qualifying.append(normalized)
        item["reference_resolution"] = resolution
        results.append(item)

    corrected = None
    if qualifying:
        candidate = {
            "required": True,
            "status": "attempted",
            "reason": (
                "Application-outcome collection was attempted in this RCA request; "
                "interpretation of current impact remains separate."
            ),
            "collector_references": qualifying,
            "skip_reason": "none",
        }
        try:
            validate_check(candidate, previous, snapshot, events, **options)
        except (ValueError, TypeError):
            pass
        else:
            corrected = candidate

    return {
        "checkpoint_saved": False,
        "collector_started": False,
        "reference_results": results,
        "corrected_arguments": corrected,
    }


def qualifying_collection_calls(snapshot, checkpoint, events, now):
    """Find existing executions using the same checks as model checkpoints."""
    if (not checkpoint or not checkpoint.get("required")
            or checkpoint.get("status") != "pending"):
        return []
    qualifying = []
    for event in events:
        if event.get("tool_type") != "collector":
            continue
        candidate = {
            "required": True, "status": "attempted",
            "reason": "Qualifying collector executions were already recorded before finalization.",
            "collector_call_ids": [event["call_id"]], "skip_reason": "none",
        }
        try:
            validate_check(candidate, checkpoint, snapshot, events, limits={}, counts={},
                           remaining_seconds=0, now=now)
        except (ValueError, TypeError):
            continue
        qualifying.append(event["call_id"])
    return list(dict.fromkeys(qualifying))


def decision_collection_calls(snapshot, events, now):
    """Identify recent completed application candidates, not ongoing/recovery."""
    result = []
    for event in events:
        if event.get("tool_type") != "collector" or event.get("status") != "COMPLETED":
            continue
        candidate = {
            "required": True, "status": "attempted", "skip_reason": "none",
            "reason": "Check provenance and time scope for evidence retention only.",
            "collector_call_ids": [event["call_id"]],
        }
        try:
            validate_check(candidate, None, snapshot, events, limits={}, counts={},
                           remaining_seconds=0, now=now)
        except (ValueError, TypeError):
            continue
        result.append(event["call_id"])
    return result


def status_schema(version=1):
    """Version 1 retains the saved single-status contract."""
    schema = json.loads(json.dumps(CURRENT_STATUS_SCHEMA))
    if version == 2:
        outcomes = json.loads(json.dumps(CURRENT_STATUS_SCHEMA))
        outcomes["properties"]["status"]["enum"] = [
            "FAILURES_OBSERVED", "NO_FAILURES_OBSERVED", "UNKNOWN"]
        schema["description"] = "Status of the investigated incident, separate from measured application outcomes."
        outcomes["description"] = "Measured outcomes in the cited recent application scope/window; not incident attribution."
        schema["properties"]["application_outcomes"] = outcomes
        schema["required"].append("application_outcomes")
    elif version != 1:
        raise ValueError("Unsupported saved current-status format.")
    return schema


def policy():
    return {"format_version": 2, "lookback_seconds": 300}


def unknown(reason, version=1):
    result = {"status": "UNKNOWN", "as_of": "", "references": [],
              "reason": reason, "limitations": []}
    if version == 2:
        result["format_version"] = 2
        result["application_outcomes"] = unknown(reason)
    return result


def _instant(value):
    try:
        if isinstance(value, bool):
            return None
        point = datetime.fromtimestamp(value, UTC) if isinstance(value, (int, float)) else datetime.fromisoformat(value.replace("Z", "+00:00"))
        return point.astimezone(UTC) if point.utcoffset() is not None else None
    except (AttributeError, ValueError, TypeError, OverflowError, OSError):
        return None


def observation_context(snapshot, execution, aliases, messages, reviewed_at):
    """Describe candidate observations in the supplied view, not hidden records.

    This checks provenance/timestamps and excludes known metadata sources. AI
    must still judge actual failures, traffic sufficiency, service scope and
    recovery. Collector completion time is never used as an event timestamp.
    """
    captured = _instant(snapshot.get("captured_at"))
    upper = _instant(reviewed_at)
    settings = snapshot.get("current_status_policy", {})
    if captured is None or upper is None or settings.get("format_version") not in {1, 2}:
        raise ValueError("The saved request has no valid current-status policy/capture time.")
    seconds = settings.get("lookback_seconds", 300)
    if type(seconds) is not int or not 0 <= seconds <= 3600:
        raise ValueError("Invalid saved current-status lookback.")
    lower = captured - timedelta(seconds=seconds)
    eligible = {}
    for source in snapshot.get("evidence", []):
        if source.get("evidence_type") != "raw-logs":
            continue
        field = (source.get("mapping") or {}).get("timestamp", "timestamp")
        for row in source.get("records", []):
            reference = f"source:{source['source_id']}:record:{row['record_number']}"
            if reference in aliases:
                eligible[aliases[reference]] = field if isinstance(field, str) else "timestamp"
    for event in execution.get("events", []):
        if event.get("tool_type") != "collector" or event.get("status") != "COMPLETED":
            continue
        if not _application_candidate(event):
            continue
        reference = "collector:" + event["call_id"]
        if reference in aliases:
            eligible[aliases[reference]] = "timestamp"
    candidates = {}

    def times(node, timestamp_field, root=True):
        if isinstance(node, dict):
            if not root and isinstance(node.get("evidence_ref"), str):
                return []  # Another record owns its observation time.
            found = []
            for key in ("timestamp_utc", timestamp_field):
                if key in node:
                    point = _instant(node[key])
                    if point is not None:
                        found.append(point)
            for key in ("value", "values"):
                value = node.get(key)
                pairs = [value] if key == "value" else value
                if isinstance(pairs, list):
                    for pair in pairs:
                        if isinstance(pair, list) and len(pair) == 2 and type(pair[0]) in (int, float):
                            point = _instant(pair[0])
                            if point is not None:
                                found.append(point)
            for key, value in node.items():
                if key not in {"value", "values"}:
                    found.extend(times(value, timestamp_field, False))
            return found
        if isinstance(node, list):
            return [point for value in node for point in times(value, timestamp_field, False)]
        return []

    def walk(node):
        if isinstance(node, dict):
            label = node.get("evidence_ref")
            if isinstance(label, str) and label in eligible:
                reference = next((ref for ref, alias in aliases.items() if alias == label), "")
                if reference.startswith("source:"):
                    original = node.get("original_record")
                    if not isinstance(original, dict):
                        original = (node.get("payload") or {}).get("original_record") if isinstance(node.get("payload"), dict) else None
                    observed = [_instant(node.get("timestamp_utc"))]
                    if isinstance(original, dict):
                        observed.append(_instant(original.get(eligible[label])))
                    points = [point for point in observed if point is not None and lower <= point <= upper]
                else:
                    points = [point for point in times(node, eligible[label]) if lower <= point <= upper]
                if points:
                    latest = max(points)
                    previous = candidates.get(label)
                    if previous is None or latest > _instant(previous):
                        candidates[label] = latest.isoformat(timespec="microseconds")
            for key, value in node.items():
                if key != "original_record":
                    walk(value)  # Raw event fields cannot assign provenance labels.
        elif isinstance(node, list):
            for value in node:
                walk(value)
    for message in messages:
        if message.get("role") == "user":
            walk(json.loads(message["content"]))
    decision_notice = (
        "For format 2, application_outcomes reports measured outcomes independently "
        "from status, which describes the investigated incident. Positive failures "
        "do not alone identify the same incident. Cite only candidate observations "
        "for known application_outcomes; known incident status needs at least one "
        "candidate plus supplied evidence establishing the relationship. Other "
        "supplied incident/configuration evidence may support that relationship. "
        "Neither readiness nor configuration alone establishes impact or recovery. "
        if settings["format_version"] == 2 else "")
    return {"format_version": settings["format_version"],
            "observation_not_before": lower.isoformat(timespec="microseconds"),
            "reviewed_at": upper.isoformat(timespec="microseconds"),
            "candidate_observations": [{"reference": label, "latest_observation_at": point}
                                       for label, point in sorted(candidates.items())],
            "notice": decision_notice + "Candidates establish supplied timestamps, not application impact. Inspect outcomes and traffic. Use UNKNOWN if inconclusive. Return status, references, reason and limitations; do not return as_of. LogHawk derives the displayed time from the latest cited application observation. Not continuous monitoring."}


def validate_status(value, aliases, references, observations, *, schema=None, allow_context=False):
    # Older saved prompts may still ask the model to copy as_of. Its value is
    # not authoritative; preserve the submitted object in the separate audit.
    payload = {key: item for key, item in value.items() if key != "as_of"} if isinstance(value, dict) else value
    result = validate_arguments(schema or CURRENT_STATUS_SCHEMA, payload)
    supplied = {label: ref for ref, label in aliases.items() if ref in references}
    labels = list(dict.fromkeys(result["references"]))
    if any(label not in supplied for label in labels):
        raise ValueError("Current status cites evidence not supplied in this attempt.")
    result["as_of"] = ""
    if result["status"] != "UNKNOWN":
        candidates = {item["reference"]: _instant(item["latest_observation_at"])
                      for item in observations.get("candidate_observations", [])}
        dated = [candidates[label] for label in labels if candidates.get(label) is not None]
        if not dated or (not allow_context and len(dated) != len(labels)):
            raise ValueError(
                "A known status needs recent supplied application-outcome candidates; "
                "configuration, readiness or historical evidence alone is insufficient.")
        latest = max(dated)
        result["as_of"] = latest.isoformat(timespec="microseconds")
    result["references"] = [supplied[label] for label in labels]
    return result


def validate_decisions(value, aliases, references, observations):
    """Validate each AI judgment independently; never infer health from values."""
    errors, warnings, accepted = {}, [], {}
    schemas = status_schema(2)
    for branch in ("incident", "application_outcomes"):
        if isinstance(value, dict):
            payload = (value.get(branch) if branch == "application_outcomes" else
                       {key: item for key, item in value.items()
                        if key != "application_outcomes"})
        else:
            payload = None
        schema = (schemas["properties"]["application_outcomes"]
                  if branch == "application_outcomes" else CURRENT_STATUS_SCHEMA)
        try:
            accepted[branch] = validate_status(
                payload, aliases, references, observations, schema=schema,
                allow_context=branch == "incident")
            if isinstance(payload, dict) and "as_of" in payload:
                warnings.append(branch + ": ignored model-supplied as_of.")
        except ValueError as exc:
            errors[branch] = str(exc)
            accepted[branch] = unknown(
                "This decision failed validation; other validated findings were retained.")
            warnings.append(branch + ": invalid response replaced with UNKNOWN.")
    result = accepted["incident"]
    result.update(format_version=2, application_outcomes=accepted["application_outcomes"])
    diagnostics = {
        "branch_validation_errors": errors, "fallback_applied": bool(errors),
        "validation_error": "; ".join(f"{branch}: {error}" for branch, error in errors.items()) or None,
        "status_source": ("server_fallback" if len(errors) == 2 else "mixed") if errors else "model",
        "as_of_source": {
            branch: ("latest_cited_application_observation"
                     if accepted[branch].get("as_of") else "none_for_unknown")
            for branch in accepted},
    }
    return result, diagnostics, warnings


def render(status, citation_labels):
    value = status or unknown("No completed current-status review is available.")
    if value.get("format_version") == 2:
        outcomes = value.get("application_outcomes") or unknown("No validated outcomes.")
        def section(item, heading, titles):
            line = heading + titles[item["status"]]
            if item.get("as_of"):
                line += " as of " + item["as_of"]
            line += "\n" + item["reason"]
            if item.get("references"):
                line += "\nEvidence: " + "; ".join(
                    citation_labels.get(ref, "Evidence citation unavailable")
                    for ref in item["references"])
            if item.get("limitations"):
                line += "\nLimitations: " + "; ".join(item["limitations"])
            return line
        return (section(outcomes, "Observed application outcomes: ", {
                    "FAILURES_OBSERVED": "Failures observed",
                    "NO_FAILURES_OBSERVED": "No failures observed in measured scope",
                    "UNKNOWN": "Unknown"}) + "\n\n" +
                section(value, "Investigated incident status: ", {
                    "ONGOING": "Ongoing", "RECOVERY_OBSERVED": "Recovery observed",
                    "UNKNOWN": "Unknown"}) +
                "\nThis is a dated observation, not continuous monitoring or execution approval.")
    title = {"ONGOING": "Ongoing", "RECOVERY_OBSERVED": "Recovery observed", "UNKNOWN": "Unknown"}[value["status"]]
    line = "Current application status: " + title
    if value.get("as_of"):
        line += " as of " + value["as_of"]
    line += "\n" + value["reason"]
    if value.get("references"):
        line += "\nEvidence: " + "; ".join(citation_labels.get(ref, "Evidence citation unavailable") for ref in value["references"])
    if value.get("limitations"):
        line += "\nLimitations: " + "; ".join(value["limitations"])
    return line + "\nThis is a dated observation, not continuous monitoring or execution approval."
