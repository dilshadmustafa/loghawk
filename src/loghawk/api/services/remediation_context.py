"""Read and freeze the RCA evidence used by a remediation planning revision.

This module never captures new investigation inputs, runs a collector or copies
runnable confirmation state. Model projections do not alter the saved snapshot.
"""

from copy import deepcopy
from hashlib import sha256
import json
import re

from loghawk.api.services import collector_tool_store, investigation_store
from loghawk.api.services import remediation_basis
from loghawk.api.services.collector_evidence import bounded_json
from loghawk.database.database_layer import connect
from loghawk.database.timestamps import utc_now


TERMINAL_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED", "EXPIRED"})
NOTICE = (
    "This is saved historical RCA evidence, not a current target-health check. "
    "AI assessments and runbooks are not independent observations. Missing or "
    "omitted records do not establish absence of a problem."
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _parse(value, fallback=None):
    if isinstance(value, (dict, list)):
        return deepcopy(value)
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return fallback


def _attempt(event):
    arguments = event.get("arguments") or _parse(event.get("arguments_json"), {})
    attempt_id = arguments.get("attempt_id")
    if not attempt_id or event.get("status") != "EXPLANATION_COMPLETED":
        return None
    return {
        "attempt_id": str(attempt_id), "event_id": event["id"],
        "attempt": arguments.get("attempt"), "model": arguments.get("model"),
        "status": event["status"], "started_at": event.get("started_at"),
        "completed_at": event.get("completed_at"),
    }


def list_sources(investigation_id, user, limit=50, offset=0):
    """Page source requests without loading every request's evidence payloads."""
    limit, offset = int(limit), int(offset)
    if not 1 <= limit <= 100 or offset < 0:
        raise ValueError("Source pagination requires limit 1–100 and nonnegative offset.")
    with connect("server") as db:
        investigation_store.require(db, investigation_id, user)
        where = "i.investigation_id = ? AND r.status IN ('COMPLETED','FAILED','CANCELLED','EXPIRED')"
        arguments = [investigation_id]
        if user.get("role") not in investigation_store.MANAGERS:
            where += " AND r.userid = ?"
            arguments.append(user["userid"])
        rows = db.execute(
            "SELECT r.id, r.userid, r.status, r.created_at, r.updated_at, r.question_text "
            "FROM rca_investigation_requests i JOIN llm_tool_requests r ON r.id=i.request_id "
            "WHERE " + where + " ORDER BY r.created_at DESC, r.id DESC LIMIT ? OFFSET ?",
            (*arguments, limit + 1, offset),
        ).fetchall()
        items = []
        for row in rows[:limit]:
            events = db.execute(
                "SELECT id, collector_name, status, arguments_json, started_at, completed_at "
                "FROM llm_tool_calls WHERE request_id=? "
                "AND collector_name IN ('ai_explanation','finish_investigation') "
                "ORDER BY started_at, id", (row["id"],),
            ).fetchall()
            attempts = [attempt for event in events if (attempt := _attempt(dict(event)))]
            has_assessment = any(event["collector_name"] == "finish_investigation"
                                 and event["status"] in {"COMPLETED", "PARTIAL"}
                                 for event in events)
            items.append({
                "request_id": row["id"], "investigation_id": investigation_id,
                "userid": row["userid"], "status": row["status"],
                "created_at": row["created_at"], "updated_at": row["updated_at"],
                "question": str(row["question_text"] or "")[:300],
                "has_assessment": has_assessment, "explanation_attempts": attempts,
            })
    return {"items": items, "next_offset": offset + limit if len(rows) > limit else None,
            "limit": limit, "offset": offset}


def capture(investigation_id, request_id, attempt_id, user, redact_evidence=True):
    """Copy only a selected, accessible, terminal RCA request and saved events."""
    with connect("server") as db:
        investigation_store.require(db, investigation_id, user)
    detail = collector_tool_store.history_detail(request_id, user)
    if not detail:
        raise PermissionError("RCA request not found or access denied.")
    saved = detail.get("investigation") or {}
    if saved.get("investigation_id") != investigation_id:
        raise ValueError("The selected RCA request does not belong to this investigation.")
    if detail.get("status") not in TERMINAL_STATUSES:
        raise ValueError("Wait for this RCA request and any explanation attempt to finish.")
    original = saved.get("snapshot")
    if not isinstance(original, dict):
        raise ValueError("The selected request has no saved investigation evidence snapshot.")

    events = detail.get("events", [])
    selected_explanation = None
    if attempt_id:
        for event in events:
            if event.get("collector_name") != "ai_explanation":
                continue
            info = _attempt(event)
            if info and info["attempt_id"] == attempt_id:
                selected_explanation = {**info, "text": event.get("result_text") or ""}
                break
        if selected_explanation is None:
            raise ValueError("Select a completed explanation attempt belonging to this RCA request.")
    provisional = (detail.get("execution") or {}).get("assessment")
    assessment_status = None
    for event in events:
        if event.get("collector_name") == "finish_investigation" and event.get("status") in {"COMPLETED", "PARTIAL"}:
            recorded = _parse(event.get("result_text"))
            if isinstance(recorded, dict):
                provisional, assessment_status = recorded, event["status"]

    aliases, references, evidence = {}, {}, {}
    labels = (detail.get("execution") or {}).get("assessment_citations") or {}
    for reference, label in labels.items():
        match = re.match(r"^(E[1-9][0-9]*)\s+—\s+", str(label))
        if match and match[1] not in aliases.values():
            aliases[reference] = match[1]
    next_alias = max((int(value[1:]) for value in aliases.values()), default=0) + 1

    def add(reference, description, kind, payload, provenance):
        nonlocal next_alias
        alias = aliases.get(reference)
        if alias is None:
            alias = f"E{next_alias}"
            aliases[reference] = alias
            next_alias += 1
        label = labels.get(reference) or f"{alias} — {description}"
        references[reference] = label
        evidence[alias] = {
            "evidence_ref": reference, "label": label, "kind": kind,
            "provenance": provenance, "payload": deepcopy(payload),
        }

    for incident in original.get("incidents", []):
        add("incident:" + incident["id"], "Saved incident", "incident", incident,
            {"request_id": request_id, "incident_id": incident["id"], "historical": True})
    for finding in original.get("findings", []):
        add("finding:" + finding["id"], "User finding", "user_finding", finding,
            {"request_id": request_id, "finding_id": finding["id"], "user_supplied": True})
    source_metadata = []
    for source in original.get("evidence", []):
        metadata = {key: deepcopy(source[key]) for key in (
            "source_id", "name", "sha256", "original_uri", "evidence_type", "mapping",
            "selected_record_numbers", "collected_or_imported_at",
        ) if key in source}
        metadata["saved_record_count"] = len(source.get("records", []))
        source_metadata.append(metadata)
        for record in source.get("records", []):
            number = record["record_number"]
            add(f"source:{source['source_id']}:record:{number}",
                f"{source.get('evidence_type', 'Evidence')} · {source.get('name', 'Imported evidence')} · record {number}",
                source.get("evidence_type") or "imported_record", record,
                {"source_id": source["source_id"], "name": source.get("name"),
                 "record_number": number, "request_id": request_id})
        if source.get("collector_evidence"):
            add("source:" + source["source_id"], f"Attached collector · {source.get('name', 'Evidence')}",
                "attached_collector", source["collector_evidence"],
                {"source_id": source["source_id"], "request_id": request_id})

    audit = []
    for event in events:
        kind, name = event.get("tool_type"), event.get("collector_name")
        # Early RCA histories were backfilled with tool_type=collector for
        # several model/control events. Names of these server-owned tools take
        # precedence so an AI assessment never becomes collector observation.
        kind = {
            "list_collectors": "discovery", "search_knowledge": "knowledge_search",
            "analyze_raw_logs": "raw_correlation", "finish_investigation": "assessment",
            "ai_explanation": "explanation", "request_settings": "control",
            "stop_without_execution": "control",
        }.get(name, kind)
        if kind in {"discovery", "assessment", "explanation", "control"}:
            continue
        provenance = {key: event.get(key) for key in (
            "id", "collector_name", "collector_version", "run_id", "status", "started_at", "completed_at",
        )}
        provenance["request_id"] = request_id
        result = _parse(event.get("result_text"), {"text": event.get("result_text") or ""})
        if kind == "collector":
            add("collector:" + event["id"], f"Collector {name} · {event['status']}",
                "collector_result" if event["status"] == "COMPLETED" else "collector_diagnostic",
                {"status": event["status"], "arguments": event.get("arguments"), "result": result}, provenance)
        elif kind == "knowledge_search":
            chunks = result.get("chunks", []) if isinstance(result, dict) else []
            for index, chunk in enumerate(chunks, 1):
                reference = f"rag:{event['id']}:{index}"
                if not isinstance(chunk, dict) or chunk.get("evidence_ref") != reference:
                    continue
                add(reference, f"RAG · {chunk.get('source') or 'Saved document'} · excerpt {index}",
                    "background_knowledge", chunk, {**provenance, "background_only": True})
            # Empty searches and failed searches are retained as coverage/diagnostics.
            audit.append({**provenance, "kind": "knowledge_search", "arguments": event.get("arguments"), "result": result})
        elif kind == "raw_correlation" or name == "analyze_raw_logs":
            add("correlation:" + event["id"], f"Raw-log correlation · {event['status']}",
                "ai_correlation_report", result, {**provenance, "ai_generated": True})

    coverage = [{key: deepcopy(view.get(key)) for key in (
        "id", "tool_call_id", "invocation_id", "stage", "saved_evidence_chars", "input_chars",
        "output_chars", "effective_limit_chars", "transformation",
    )} for view in detail.get("evidence_views", [])]
    source = {
        "investigation_id": investigation_id, "request_id": request_id, "attempt_id": attempt_id or None,
        "request_status": detail["status"], "request_created_at": detail.get("created_at"),
        "request_updated_at": detail.get("updated_at"), "request_owner": detail.get("userid"),
        "snapshot_captured_at": original.get("captured_at"), "provisional_status": assessment_status,
    }
    snapshot = {
        "schema_version": 1, "captured_at": utc_now(), "source": source,
        "problem": original.get("problem", ""), "question": original.get("question") or detail.get("question_text", ""),
        "reported_context": deepcopy(original.get("reported_context", {})),
        "provisional_assessment": deepcopy(provisional), "selected_explanation": selected_explanation,
        "sources": source_metadata, "evidence": evidence, "aliases": aliases, "references": references,
        "source_limitations": {
            "notice": NOTICE, "request_status": detail["status"],
            "loop_progress": deepcopy((detail.get("execution") or {}).get("loop_progress")),
            "evidence_views": coverage, "search_outcomes": audit,
            "saved_evidence_count": len(evidence),
            "source_redaction_enabled": (detail.get("execution") or {}).get("evidence_redaction_enabled", True),
            "saved_evidence_is_complete_source_data": False,
        },
        "redact_evidence": bool(redact_evidence),
    }
    # Bind review only to the explicitly selected explanation attempt, never to
    # the latest attempt or a review from another request.
    reviews = [invocation for invocation in detail.get("invocations", [])
               if attempt_id and invocation.get("stage") == "conclusion_review"
               and invocation.get("explanation_attempt_id") == attempt_id]
    selected_review = None
    if reviews:
        invocation = reviews[-1]
        review = (invocation.get("settings") or {}).get("conclusion_review")
        if isinstance(review, dict):
            selected_review = {**deepcopy(review), "invocation_id": invocation["id"]}
            if invocation.get("status") != "COMPLETED":
                selected_review["status"] = "FAILED"
    snapshot["selected_conclusion_review"] = selected_review
    snapshot["remediation_basis"] = remediation_basis.build(snapshot, selected_review)
    snapshot["schema_version"] = 2
    if redact_evidence:
        from loghawk.api.services.collector_tool_service import redact
        snapshot = redact(snapshot)
    # Recheck after the history projection: regeneration can change status while
    # its individual queries are being read. Never capture a mixture silently.
    with connect("server") as db:
        investigation_store.require(db, investigation_id, user)
        current = db.execute("SELECT status, updated_at FROM llm_tool_requests WHERE id=?", (request_id,)).fetchone()
    if not current or current["status"] != detail["status"] or current["updated_at"] != detail["updated_at"]:
        raise ValueError("The selected RCA request changed while loading. Refresh its source selection.")
    snapshot["content_sha256"] = sha256(_json(snapshot).encode("utf-8")).hexdigest()
    return snapshot


def _model_value(value, aliases):
    """Translate registered references without inventing aliases for unknown IDs."""
    if isinstance(value, list):
        return [_model_value(item, aliases) for item in value]
    if isinstance(value, dict):
        return {key: _model_value(item, aliases) for key, item in value.items()}
    if isinstance(value, str):
        return aliases.get(value, value)
    return value


def _ranges(labels):
    numbers = sorted(int(label[1:]) for label in labels if re.fullmatch(r"E[1-9][0-9]*", label))
    ranges = []
    for number in numbers:
        if ranges and ranges[-1][1] + 1 == number:
            ranges[-1][1] = number
        else:
            ranges.append([number, number])
    return [f"E{start}" if start == end else f"E{start}–E{end}" for start, end in ranges]


def _project_entry(alias, item, aliases, allowance):
    projection = {"evidence_ref": alias, "label": item["label"], "kind": item["kind"],
                  "provenance": item["provenance"], "payload": _model_value(item["payload"], aliases)}
    if len(_json(projection)) <= allowance:
        return projection
    # Keep provenance and the kind of evidence while bounding only the payload.
    projection["label"] = str(projection["label"])[:160]
    projection["provenance"] = {key: value for key, value in item["provenance"].items()
                                if key in {"status", "record_number", "name", "completed_at", "ai_generated", "background_only"}}
    projection["payload"] = {}
    remaining = allowance - len(_json(projection)) + 2
    if remaining < 100:
        return None
    payload = _model_value(item["payload"], aliases)
    # The envelope already contains provenance. Put actual observations before
    # import metadata so a tight budget does not retain only a record number.
    content_field = None
    if isinstance(payload, dict):
        for key in ("original_record", "primary_details", "result", "content", "text"):
            if key in payload:
                content_field = key
                break
        payload = {key: payload[key] for key in sorted(
            payload, key=lambda key: (key != content_field,
                                     key in {"id", "source_id", "record_number", "created_at", "evidence_ref"}))
                   if key != "evidence_ref"}
    projection["payload"] = _parse(bounded_json(payload, remaining), {})

    def preview_value(value):
        # bounded_json can wrap both the whole preview and individual values.
        while isinstance(value, dict) and value.get("truncated") is True:
            if value.get("evidence_omitted"):
                return None
            for key in ("fields", "data", "items", "text_preview"):
                if key in value:
                    value = value[key]
                    break
            else:
                return None
        return value

    def contains_content(value):
        value = preview_value(value)
        if isinstance(value, dict):
            if value.get("evidence_omitted"):
                return False
            metadata = {"evidence_ref", "id", "source_id", "record_number", "created_at",
                        "source_line_number", "truncated", "omitted_fields",
                        "omitted_items", "total_fields", "total_items", "original_chars", "omitted_chars"}
            return any(contains_content(child) for key, child in value.items() if key not in metadata)
        if isinstance(value, list):
            return any(contains_content(child) for child in value)
        return value is not None and value != ""

    retained = preview_value(projection["payload"])
    if content_field is not None:
        retained = retained.get(content_field) if isinstance(retained, dict) else None
    if not contains_content(retained):
        return None
    return projection if len(_json(projection)) <= allowance else None


def _basis(snapshot, budget):
    """Keep the selected explanation distinct even when its text is shortened."""
    aliases = snapshot.get("aliases", {})
    explanation = snapshot.get("selected_explanation")
    limitations = snapshot.get("source_limitations", {})
    result = {
        "problem": str(snapshot.get("problem") or "")[:160],
        "question": str(snapshot.get("question") or "")[:160],
        "provisional_assessment": None, "selected_explanation": None,
        "source_limitations": {
            "request_status": limitations.get("request_status"),
            "source_redaction_enabled": limitations.get("source_redaction_enabled"),
            "recorded_model_evidence_views": len(limitations.get("evidence_views") or []),
            "recorded_search_outcomes": len(limitations.get("search_outcomes") or []),
            "notice": "Full source limits remain in the saved snapshot; evidence views can omit data.",
        },
    }
    result["omitted_problem_chars"] = max(0, len(str(snapshot.get("problem") or "")) - 160)
    result["omitted_question_chars"] = max(0, len(str(snapshot.get("question") or "")) - 160)
    remaining = max(0, budget - len(_json(result)))
    assessment = snapshot.get("provisional_assessment")
    if assessment is not None and remaining >= 100:
        share = remaining // 2 if explanation else remaining
        if share >= 100:
            result["provisional_assessment"] = _parse(bounded_json(_model_value(assessment, aliases), share), {})
    if explanation:
        text = str(explanation.get("text") or "")
        result["selected_explanation"] = {
            "attempt_id": explanation.get("attempt_id"), "model": explanation.get("model"),
            "text": "", "omitted_text_chars": len(text),
        }
        allowance = max(0, budget - len(_json(result)) - 8)
        # JSON escapes may occupy more than one character per input character.
        preview = text[:allowance]
        while preview:
            result["selected_explanation"]["text"] = preview
            result["selected_explanation"]["omitted_text_chars"] = len(text) - len(preview)
            if len(_json(result)) <= budget:
                break
            preview = preview[:len(preview) // 2]
        if not preview:
            result["selected_explanation"]["text"] = ""
            result["selected_explanation"]["omitted_text_chars"] = len(text)
    if len(_json(result)) > budget:
        return {"provisional_assessment_omitted": assessment is not None,
                "selected_explanation_omitted": explanation is not None,
                "notice": "RCA basis omitted by input budget; the complete selected source is saved."}
    return result


def read_evidence(snapshot, references, limit=6000):
    """Read selected saved labels; unknown references are errors, never empty data."""
    limit = int(limit)
    if limit < 512:
        raise ValueError("Evidence reading needs at least 512 characters for provenance and omission counts.")
    if not isinstance(references, list) or not 1 <= len(references) <= 20:
        raise ValueError("Read between 1 and 20 evidence labels at a time.")
    aliases, evidence = snapshot.get("aliases", {}), snapshot.get("evidence", {})
    requested = []
    for reference in references:
        if not isinstance(reference, str):
            raise ValueError("Evidence references must be strings.")
        alias = aliases.get(reference, reference)
        if alias not in evidence:
            raise ValueError(f"Evidence reference {reference!r} is not in this saved plan source.")
        if alias not in requested:
            requested.append(alias)
    result = {"evidence": [], "visible_evidence_labels": [], "requested_count": len(requested),
              "included_count": 0, "omitted_count": len(requested), "not_returned": requested.copy(),
              "notice": "Bounded saved evidence. Omitted content is not evidence of absence."}
    for index, alias in enumerate(requested):
        available = limit - len(_json(result)) - len(alias) - 12
        allowance = available // max(1, len(requested) - index)
        item = _project_entry(alias, evidence[alias], aliases, allowance)
        if item is None:
            continue
        result["evidence"].append(item)
        result["visible_evidence_labels"].append(alias)
        result["included_count"] += 1
        result["omitted_count"] -= 1
        result["not_returned"].remove(alias)
    if len(_json(result)) > limit:
        raise ValueError("Evidence budget is too small for the requested labels and omission counts.")
    return result


def prepare(snapshot, limit=6000):
    """Bound the complete model source view, preserving explicit coverage counts."""
    limit = int(limit)
    if limit < 1024:
        raise ValueError("Remediation context needs at least 1024 characters for source and coverage.")
    evidence = snapshot.get("evidence", {})
    aliases = snapshot.get("aliases", {})
    selected = snapshot.get("selected_explanation")
    result = {"source": snapshot.get("source", {}), "notice": NOTICE,
              "available_evidence_count": len(evidence), "available_label_ranges": _ranges(evidence),
              "basis": {}, "evidence": [], "visible_evidence_labels": [],
              "included_evidence_count": 0, "omitted_evidence_count": len(evidence)}
    # Keep model budget changes from discarding the immutable source or inventing
    # zero-count evidence. An explicit error lets the caller narrow its input.
    if len(_json(result)) > limit - 100:
        raise ValueError("Context budget cannot retain the source identity and evidence inventory.")
    remaining = limit - len(_json(result))
    handoff = snapshot.get("remediation_basis") or remediation_basis.build(snapshot)
    result["remediation_basis"] = remediation_basis.header(
        handoff, max(300, min(1600, remaining // 2)), aliases)
    remaining = limit - len(_json(result))
    result["basis"] = _basis(snapshot, max(200, min(1000, remaining // 3)))
    packets = remediation_basis.chain_packets(snapshot, handoff)
    result["correlation_chains"] = []
    result["omitted_correlation_chains"] = len(packets)
    for packet in packets:
        if not packet["complete"]:
            continue
        # Include the whole chain and original supporting payloads atomically.
        candidate = {"report_reference": aliases.get(packet["report_reference"], "[unavailable]"),
                     **_model_value(packet["chain"], aliases)}
        seen = set(result["visible_evidence_labels"])
        rows = [{"evidence_ref": aliases[item["evidence_ref"]], "label": item["label"],
                 "kind": item["kind"], "provenance": deepcopy(item["provenance"]),
                 "payload": deepcopy(item["payload"])}
                for item in packet["records"] if aliases[item["evidence_ref"]] not in seen]
        result["correlation_chains"].append(candidate)
        result["evidence"].extend(rows)
        result["visible_evidence_labels"].extend(row["evidence_ref"] for row in rows)
        result["included_evidence_count"] += len(rows)
        result["omitted_evidence_count"] -= len(rows)
        result["omitted_correlation_chains"] -= 1
        if len(_json(result)) > limit:
            result["correlation_chains"].pop()
            if rows:
                del result["evidence"][-len(rows):]
                del result["visible_evidence_labels"][-len(rows):]
            result["included_evidence_count"] -= len(rows)
            result["omitted_evidence_count"] += len(rows)
            result["omitted_correlation_chains"] += 1
    # Prioritize cited records and correlation reports. Interleave the remaining
    # source groups so one large imported raw file cannot fill the whole view.
    cited = []
    def collect(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key == "references" and isinstance(item, list):
                    cited.extend(aliases.get(ref, ref) for ref in item if isinstance(ref, str))
                else:
                    collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)
    collect(handoff.get("assessment"))
    collect(snapshot.get("provisional_assessment"))
    if selected:
        cited.extend(re.findall(r"\bE[1-9][0-9]*\b", selected.get("text", "")))
    groups = {}
    for alias, item in evidence.items():
        group = (item["kind"], item.get("provenance", {}).get("source_id", ""))
        groups.setdefault(group, []).append(alias)
    ordered = [alias for alias in cited if alias in evidence]
    ordered += [alias for alias, item in evidence.items() if item["kind"] == "ai_correlation_report"]
    for index in range(max(map(len, groups.values()), default=0)):
        ordered.extend(group[index] for group in groups.values() if index < len(group))
    for alias in dict.fromkeys(ordered):
        if alias in result["visible_evidence_labels"]:
            continue
        remaining = limit - len(_json(result)) - len(alias) - 12
        allowance = min(1600, remaining)
        if allowance < 200:
            break
        item = _project_entry(alias, evidence[alias], aliases, allowance)
        if item is None:
            continue
        result["evidence"].append(item)
        result["visible_evidence_labels"].append(alias)
        result["included_evidence_count"] += 1
        result["omitted_evidence_count"] -= 1
    if len(_json(result)) > limit:
        raise ValueError("Prepared remediation source exceeded its character budget.")
    return result
