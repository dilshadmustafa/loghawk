"""Capture immutable, redacted request inputs and prepare bounded model context."""
import json
from copy import deepcopy
import re
from datetime import datetime
from uuid import uuid4
from loghawk import config
from loghawk.api.services import investigation_store as store, investigation_assessment as assessment
from loghawk.api.services import investigation_current_status as current_status
from loghawk.api.services.evidence_type_store import snapshot_revision
from loghawk.database.database_layer import connect
from loghawk.database.timestamps import normalize_incident_evidence_window, normalize_utc_interval, utc_now
from loghawk.prompts.resolver import prompt_snapshot
from loghawk.skills import snapshot_skills
from loghawk.api.services.collector_evidence import bounded_json, prepare_model_evidence

def capture(key,userid,request_id,question,redact,conversation=None,skill_names=None,skill_snapshot=None,prompt_set_snapshot=None):
    if skill_names is not None and skill_snapshot is not None:
        raise ValueError("Supply selected skill names or a prepared snapshot, not both.")
    max_snapshot_mib = config._tool_calling_positive_int("LH_RCA_MAX_SNAPSHOT_MIB", 8)
    capture_prompt = lambda name: prompt_snapshot(name, prompt_set_snapshot)
    with connect("server") as db:
        inv=store.require(db,key,{"userid":userid},write=True)
        context={"investigation_id":key,"captured_at":utc_now(),"question":question,"conversation":conversation or [],
                 "problem":inv["problem"],"reported_context":json.loads(inv["reported_context_json"]),
                 "incidents":[],"evidence":[],"findings":[],"prompts":[
                     capture_prompt("investigation/incident_context.txt"),
                     capture_prompt("investigation/evidence_explanation.txt"),
                     capture_prompt("investigation/evidence_driven_loop.txt"),
                     capture_prompt("investigation/explanation_guardrails.txt")],
                 "raw_correlation_prompt": capture_prompt("investigation/raw_log_correlation.txt"),
                 "current_outcome_workflow_prompt": capture_prompt(
                     "collector_tools/current_outcome_workflow.txt"),
                 "prometheus_argument_recovery_prompt": capture_prompt(
                     "collector_tools/prometheus_argument_recovery.txt"),
                 "raw_correlation_format_version": 4,
                 "raw_correlation_continuation_policy_version": 1,
                 "raw_correlation_interpretation_policy_version": 1,
                 "raw_correlation_correction_prompt": capture_prompt(
                     "investigation/raw_log_correction.txt"),
                 "raw_correlation_correction_policy": {
                     "version": 1, "max_calls_per_batch": 1},
                 "raw_correlation_scheduling_version": 2,
                 "explanation_format_version": 2,
                 "structured_finalization_version": 1,
                 "decision_evidence_retention_version": 1,
                 "conclusion_review_prompt": capture_prompt("investigation/conclusion_review.txt"),
                 "current_status_policy": current_status.policy(),
                 "current_check_enforcement_version": 2,
                 "investigation_priority": "historical_then_current",
                 "current_check_skip_validation_version": 1,
                 "raw_continuation_recovery_version": 1,
                 "current_query_focus_version": 1,
                 "current_query_focus_prompt": capture_prompt(
                     "collector_tools/current_query_focus.txt")}
        recovery_prompt = capture_prompt("collector_tools/narration_recovery.txt")
        if recovery_prompt["text"].partition("[no_progress_recovery]")[2].strip():
            context.update(no_progress_recovery_version=1,
                           no_progress_recovery_prompt=recovery_prompt)
        links=list(db.execute("SELECT source_id,selection_json FROM rca_investigation_evidence WHERE investigation_id=?",(key,)).fetchall())
        for row in db.execute("SELECT i.* FROM rca_incidents i JOIN rca_investigation_incidents l ON i.id=l.incident_id WHERE l.investigation_id=? AND i.deleted_at IS NULL ORDER BY i.id",(key,)).fetchall():
            incident = store.decoded(row)
            details = incident.get("primary_details") or {}
            if details.get("end_time") is None:
                start, cutoff = normalize_utc_interval(details.get("start_time"), context["captured_at"])
                if start == cutoff:
                    raise ValueError("An ongoing incident must start before the RCA request is captured.")
                incident["provisional_evidence_window"] = {
                    "evidence_start_time": start,
                    "evidence_end_time": cutoff,
                    "evidence_end_exclusive": True,
                    "cutoff_reason": "RCA request capture time; incident remains ongoing",
                }
            context["incidents"].append(incident)
            links.extend(db.execute("SELECT source_id,selection_json FROM rca_incident_evidence WHERE incident_id=?",(row["id"],)).fetchall())
        findings=db.execute("SELECT f.* FROM rca_investigation_findings f WHERE investigation_id=? AND NOT EXISTS (SELECT 1 FROM rca_investigation_findings newer WHERE newer.supersedes_id=f.id) ORDER BY created_at,id",(key,)).fetchall()
        for row in findings:
            finding=store.decoded(row)
            refs=db.execute("SELECT * FROM rca_finding_evidence WHERE finding_id=?",(row["id"],)).fetchall()
            finding["evidence"]=[store.decoded(r) for r in refs]
            links.extend(refs);context["findings"].append(finding)
        selections={}
        for link in links:
            source=link["source_id"];selection=json.loads(link["selection_json"])
            if source not in selections:selections[source]=selection
            elif selection is None or selections[source] is None:selections[source]=None
            else:selections[source]=sorted(set(selection)|set(selections[source]))
        revisions = {}
        for source_id,selection in sorted(selections.items()):
            source=db.execute("SELECT * FROM rca_evidence_sources WHERE id=?",(source_id,)).fetchone()
            if not source:
                raise ValueError("A selected evidence source is no longer available.")
            if source["userid"]!=userid:
                shared_incident_source=db.execute("SELECT 1 FROM rca_incident_sources m JOIN rca_investigation_incidents l ON l.incident_id=m.incident_id JOIN rca_incidents i ON i.id=l.incident_id WHERE l.investigation_id=? AND m.source_id=? AND i.userid=? AND i.deleted_at IS NULL LIMIT 1",(key,source_id,source["userid"])).fetchone()
                if not shared_incident_source:
                    raise PermissionError("Selected evidence is not owned by the investigation owner or attached to one of its active linked incidents.")
            item={"source_id":source_id,"name":source["name"],"sha256":source["sha256"],
                  "original_uri":source["original_uri"],"evidence_type":source["evidence_type"],
                  "mapping":json.loads(source["mapping_json"]),"selected_record_numbers":selection,
                  "records":[],"collected_or_imported_at":source["created_at"]}
            pair = (source["evidence_type"], source["evidence_type_revision_id"])
            if pair not in revisions:
                revisions[pair] = snapshot_revision(db, *pair)
            item["provenance"] = {field: source[field] for field in (
                "format", "size_bytes", "record_path", "record_count", "status",
                "updated_at", "snapshot_uri", "tool_call_id",
            ) if source[field] is not None}
            if source["evidence_type_name"]:
                item["evidence_type_name"] = source["evidence_type_name"]
            if source["evidence_type_revision_id"]:
                item["evidence_type_revision_id"] = source["evidence_type_revision_id"]
            if source["tool_call_id"]:
                evidence=db.execute("SELECT result_text,run_id,collector_name,collector_version FROM llm_tool_calls WHERE id=?",(source["tool_call_id"],)).fetchone()
                item["collector_evidence"]=dict(evidence) if evidence else {"unavailable":"Evidence removed by retention"}
            else:
                for row in db.execute("SELECT * FROM rca_evidence_records WHERE source_id=? ORDER BY record_number",(source_id,)).fetchall():
                    if selection is not None and row["record_number"] not in selection:
                        continue
                    record = store.decoded(row)
                    if row["record_kind"] == "extraction_warning":
                        item["provenance"].setdefault("extraction_warnings", []).append({
                            "record_number": row["record_number"], "location": record["location"],
                            "warning": record["original_record"].get("warning"),
                        })
                        continue
                    if not record.get("location"):
                        record.pop("location", None)
                    if record.get("record_kind") is None:
                        record.pop("record_kind", None)
                    item["records"].append(record)
            context["evidence"].append(item)
        # Instructions are authored configuration, not incident evidence. Preserve
        # exact prompt text/hashes while redacting the incident evidence snapshot.
        saved_instructions = {name: deepcopy(value) for name, value in context.items()
                              if name == "prompts" or name.endswith("_prompt")}
        # Keep full definitions in the redacted snapshot. Only the advisory fields
        # can accompany a model input, separately from citable observations.
        context["evidence_type_revisions"] = list(revisions.values())
        context=redact(context)
        for saved, original in zip(context["evidence_type_revisions"], revisions.values(), strict=True):
            if "definition" in saved:
                saved["definition_redacted"] = saved["definition"] != original["definition"]
        context.update(saved_instructions)
        readable = [source for source in context["evidence"] if source["records"]]
        if readable:
            context["evidence_type_guidance_version"] = 1
            context["evidence_tools"] = {
                "version": 1,
                "max_reads": config._tool_calling_positive_int("LH_LLM_TOOL_MAX_EVIDENCE_READS", 6),
                "max_result_chars": config.LH_LLM_TOOL_MAX_RESULT_CHARS,
            }
            for index, source in enumerate(readable, 1):
                source["evidence_id"] = f"S{index}"
        # Bundled instructions are not incident evidence; retain exact content and hashes.
        context["skills"] = (deepcopy(skill_snapshot) if skill_snapshot is not None
                             else snapshot_skills([] if skill_names is None else skill_names))
        encoded=store.encode(context)
        if len(encoded.encode("utf-8")) > max_snapshot_mib * 1024 * 1024:
            raise ValueError(
                f"Selected investigation context exceeds {max_snapshot_mib} MiB (LH_RCA_MAX_SNAPSHOT_MIB). "
                "Select fewer source records before asking a question."
            )
        db.execute("INSERT INTO rca_investigation_requests (id,investigation_id,request_id,snapshot_json,created_at) VALUES (?,?,?,?,?)",(uuid4().hex,key,request_id,encoded,utc_now()))
    return context


def evidence_type_guidance(context, visible_sources):
    """Group visible files by their exact, already redacted snapshot revision."""
    definitions = {
        (item["type_id"], item["revision_id"]): item["definition"]
        for item in context.get("evidence_type_revisions", [])
        if item.get("status") == "pinned" and item.get("revision_id") and item.get("definition")
    }
    groups = {}
    for source in context.get("evidence", []):
        source_id = source.get("evidence_id")
        if not source_id or source_id not in visible_sources or not source.get("records"):
            continue
        key = (source["evidence_type"], source.get("evidence_type_revision_id"))
        definition = definitions.get(key)
        if definition is None:
            continue
        if key not in groups:
            groups[key] = {
                "name": definition["name"], "applies_to": [],
                "interpretation": definition["interpretation"],
                "rca_instructions": definition["rca_instructions"],
            }
        groups[key]["applies_to"].append(source_id)
    return list(groups.values())


def _timestamp(value):
    """Parse an observation timestamp without inventing a missing timezone."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def _incident_intervals(context):
    intervals = []
    for incident in context.get("incidents", []):
        details = incident.get("primary_details", {})
        provisional = incident.get("provisional_evidence_window")
        if provisional:
            start = _timestamp(provisional.get("evidence_start_time"))
            end = _timestamp(provisional.get("evidence_end_time"))
            if start is not None and end is not None and start.tzinfo is not None and start < end:
                intervals.append((start, end, True))
            continue
        try:
            explicit = normalize_incident_evidence_window(details)
        except ValueError:
            # Invalid explicit bounds must not silently become a legacy interval.
            continue
        start = _timestamp(explicit.get("evidence_start_time", details.get("start_time")))
        end = _timestamp(explicit.get("evidence_end_time", details.get("end_time")))
        if start is not None and end is not None and (start.tzinfo is None) == (end.tzinfo is None):
            if start <= end:
                intervals.append((start, end, bool(explicit)))
    return intervals


def _record_relation(record, mapping, intervals):
    fields = record.get("original_record", {})
    timestamp_key = mapping.get("timestamp", "timestamp")
    point = _timestamp(fields.get(timestamp_key)) or _timestamp(fields.get("start_time"))
    if point is None or not intervals:
        return "unknown"
    comparable = [(interval[0], interval[1], interval[2] if len(interval) > 2 else False)
                  for interval in intervals
                  if (point.tzinfo is None) == (interval[0].tzinfo is None)]
    if not comparable:
        return "timezone_unresolved"
    inside = any(start <= point and (point < end if exclusive else point <= end)
                 for start, end, exclusive in comparable)
    suffix = "_naive_interval" if point.tzinfo is None else "_incident_interval"
    return ("within" if inside else "outside") + suffix


def _anomaly_class(fields):
    flag = fields.get("is_anomaly")
    severity = str(fields.get("severity", fields.get("max_severity", ""))).upper()
    if flag is True or severity in {"CRITICAL", "HIGH", "WARNING", "WARN", "ERROR"}:
        return "anomalous"
    if flag is False or severity in {"NORMAL", "LOW", "INFO", "HEALTHY"}:
        return "normal"
    return "unknown"


def _ordered_records(source, intervals):
    """Interleave anomaly and baseline records, with incident-window records first."""
    groups = {}
    for record in source.get("records", []):
        relation = _record_relation(record, source.get("mapping", {}), intervals)
        rank = 0 if relation.startswith("within") else 2 if relation.startswith("outside") else 1
        kind = _anomaly_class(record.get("original_record", {}))
        groups.setdefault((rank, kind), []).append((record, relation))
    ordered = []
    for rank in range(3):
        buckets = [groups.get((rank, kind), []) for kind in ("anomalous", "normal", "unknown")]
        for index in range(max((len(bucket) for bucket in buckets), default=0)):
            ordered.extend(bucket[index] for bucket in buckets if index < len(bucket))
    return ordered


def _record_projection(source, record, relation, maximum_fields):
    fields = record.get("original_record", {})
    if not isinstance(fields, dict):
        fields = {"value": fields}
    # Prefer operational fields over database/import metadata. Keep the original field names.
    priority = ["timestamp", "start_time", "end_time", "incident_id", "service", "entity_id",
                "is_anomaly", "severity", "max_severity", "error_count", "http_5xx_count",
                "timeout_count", "error_rate", "timeout_rate", "anomaly_score", "reason",
                "namespace", "summary", "message"]
    mapping = source.get("mapping", {})
    keys = []
    for key in priority[:3]:
        actual = mapping.get(key, key)
        if not isinstance(actual, str) or actual not in fields or actual in keys:
            continue
        if key == "entity_id" and "service" in keys and fields.get(actual) == fields.get("service"):
            continue
        keys.append(actual)
    correlation_ids = {"traceid", "requestid", "correlationid", "transactionid",
                       "spanid", "parentspanid", "rootspanid"}
    for canonical in ("trace_id", "request_id", "correlation_id", "transaction_id",
                      "span_id", "parent_span_id", "root_span_id"):
        actual = mapping.get(canonical)
        if isinstance(actual, str) and actual in fields and actual not in keys:
            keys.append(actual)
    for field_name in fields:
        normalized = re.sub(r"[^a-z0-9]", "", str(field_name).casefold())
        if normalized in correlation_ids and field_name not in keys:
            keys.append(field_name)
    for key in priority[3:]:
        actual = mapping.get(key, key)
        if not isinstance(actual, str) or actual not in fields or actual in keys:
            continue
        if key == "entity_id" and "service" in keys and fields.get(actual) == fields.get("service"):
            continue
        keys.append(actual)
    keys.extend(key for key in fields if key not in keys)
    selected = {key: fields[key] for key in keys[:maximum_fields]}
    return {"evidence_ref": f"source:{source['source_id']}:record:{record['record_number']}",
            "record_number": record["record_number"], "time_relation": relation,
            "original_record": selected, "omitted_fields": len(fields) - len(selected)}


def prepared(context, limit, aliases=None):
    """Build a source-balanced model view; the immutable snapshot remains complete.

    Counts refer only to records selected in the saved request. Size is checked after
    alias replacement, using the same compact JSON serialization as the caller.
    """
    limit = int(limit)
    if limit < 1:
        raise ValueError("Investigation context limit must be positive.")

    def encoded_size(value):
        return len(json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str))

    def model(value):
        return assessment.model_context(value, aliases, hide_source_ids=True) if aliases is not None else value

    sources = context.get("evidence", [])
    total_records = sum(len(source.get("records", [])) for source in sources)
    result = {"problem": "", "incidents": [], "findings": [], "evidence": [],
              "omitted_incidents": len(context.get("incidents", [])),
              "omitted_findings": len(context.get("findings", [])),
              "omitted_records": total_records, "omitted_sources": len(sources),
              "omitted_collector_sources": sum("collector_evidence" in source for source in sources),
              "notice": "Budget omissions are not absent evidence. Naive timestamp comparisons do not establish timezone alignment."}

    def fits():
        return encoded_size(result) <= limit

    # Reserve a small share for the question's context; avoid allowing long prose to
    # consume the budget intended for selected records.
    problem = str(context.get("problem", ""))
    result["problem"] = problem[:min(240, max(0, limit // 12))]
    if result["problem"] != problem:
        result["problem_omitted_chars"] = len(problem) - len(result["problem"])
    reported = context.get("reported_context", {})
    if reported:
        # Reported prose must leave room for selected observations.
        share = min(768, max(128, limit // 8))
        result["reported_context"] = json.loads(bounded_json(reported, share))
        if not fits():
            result.pop("reported_context")
            result["reported_context_omitted"] = True

    for incident in context.get("incidents", []):
        details = incident.get("primary_details", {})
        useful = {key: details[key] for key in (
            "incident_id", "start_time", "end_time", "primary_service", "services",
            "max_severity", "anomaly_count", "correlation_score",
            "evidence_start_time", "evidence_end_time", "evidence_end_exclusive") if key in details}
        item = model({"evidence_ref": "incident:" + incident["id"], "primary_details": useful,
                      "omitted_fields": len(details) - len(useful),
                      **({"provisional_evidence_window": incident["provisional_evidence_window"]}
                         if incident.get("provisional_evidence_window") else {})})
        result["incidents"].append(item)
        result["omitted_incidents"] -= 1
        if not fits() or encoded_size(result["incidents"]) > max(400, limit // 3):
            result["incidents"].pop()
            result["omitted_incidents"] += 1

    intervals = _incident_intervals(context)
    incident_services = set()
    for incident in context.get("incidents", []):
        details = incident.get("primary_details", {})
        for value in (details.get("primary_service"), details.get("services")):
            if isinstance(value, str):
                incident_services.update(part.strip() for part in value.split(",") if part.strip())
            elif isinstance(value, list):
                incident_services.update(str(part) for part in value)

    def source_priority(source):
        relevant = any(str(record.get("original_record", {}).get("service", "")) in incident_services
                       or str(record.get("original_record", {}).get("entity_id", "")) in incident_services
                       for record in source.get("records", []))
        return (not relevant, str(source.get("evidence_type", "")),
                str(source.get("name", "")), str(source.get("original_uri", "")))

    included = []
    # Reserve descriptors for all sources before spending any budget on record rows.
    # Source names/locations and incident relevance determine order, never UUIDs.
    for source in sorted(sources, key=source_priority):
        item = {"name": source.get("name", ""), "evidence_type": source.get("evidence_type", "other"),
                "original_uri": source.get("original_uri", ""),
                "selected_record_count": len(source.get("records", [])), "records": [],
                "omitted_records": len(source.get("records", []))}
        if source.get("evidence_id"):
            item["evidence_id"] = source["evidence_id"]
        if source.get("evidence_type_name") and len(item["evidence_type"]) == 32:
            item["evidence_type"] = source["evidence_type_name"]
        if len(str(item["original_uri"])) > min(256, max(64, limit // (6 * max(1, len(sources))))):
            item.pop("original_uri", None)
            item["source_location_omitted"] = True
        if "collector_evidence" in source:
            item["collector_evidence_omitted"] = True
        result["evidence"].append(item)
        result["omitted_sources"] -= 1
        if not fits():
            item.pop("original_uri", None)
            item["source_location_omitted"] = True
        if not fits():
            result["evidence"].pop()
            result["omitted_sources"] += 1
            continue
        included.append((source, item, _ordered_records(source, intervals)))

    # A first compact row from each source gets a fair share; later rounds add
    # anomaly/baseline coverage before any existing row is expanded.
    rounds = max((len(rows) + ("collector_evidence" in source) for source, _, rows in included), default=0)
    for index in range(rounds):
        for source, item, rows in included:
            if index == 0 and "collector_evidence" in source:
                evidence = source["collector_evidence"]
                raw = evidence.get("result_text", evidence) if isinstance(evidence, dict) else evidence
                available = max(0, limit - encoded_size(result))
                share = min(1500, available // max(1, len(included)))
                if share >= 256:
                    try:
                        payload = json.loads(raw) if isinstance(raw, str) else dict(raw)
                    except (ValueError, TypeError):
                        payload = {"text": raw}
                    if not isinstance(payload, dict):
                        payload = {"data": payload}
                    # The attached-source alias is the valid reference in this request.
                    payload["evidence_ref"] = "source:" + source["source_id"]
                    compacted = json.loads(prepare_model_evidence(payload, share, aliases))
                    if not compacted.get("evidence_omitted"):
                        item["collector_evidence"] = compacted
                        item["collector_evidence_omitted"] = False
                        result["omitted_collector_sources"] -= 1
                        if not fits():
                            item.pop("collector_evidence")
                            item["collector_evidence_omitted"] = True
                            result["omitted_collector_sources"] += 1
            row_index = index - int("collector_evidence" in source)
            if row_index < 0 or row_index >= len(rows):
                continue
            record, relation = rows[row_index]
            # Reserve capacity for the other sources in the first round. A large
            # first row must not starve the remaining sources' compact samples.
            remaining_sources = sum(not other["records"] and bool(other_rows)
                                    for _, other, other_rows in included)
            row_share = (max(0, limit - encoded_size(result)) // max(1, remaining_sources)
                         if index == 0 else limit)
            for field_count in (10, 7, 4):
                candidate = model(_record_projection(source, record, relation, field_count))
                if index == 0 and encoded_size(candidate) > row_share:
                    continue
                item["records"].append(candidate)
                item["omitted_records"] -= 1
                result["omitted_records"] -= 1
                if fits():
                    break
                item["records"].pop()
                item["omitted_records"] += 1
                result["omitted_records"] += 1

    # Findings are explicitly marked as user assertions and are considered only
    # after each selected evidence source has had an opportunity to contribute.
    for finding in context.get("findings", []):
        item = model({"evidence_ref": "finding:" + finding["id"], "origin": finding.get("origin", "user"),
                      "content": finding.get("content", "")})
        result["findings"].append(item)
        result["omitted_findings"] -= 1
        if not fits():
            result["findings"].pop()
            result["omitted_findings"] += 1

    if not fits():
        result = {"notice": "All selected context omitted because the model budget is too small.",
                  "omitted_incidents": len(context.get("incidents", [])),
                  "omitted_findings": len(context.get("findings", [])),
                  "omitted_sources": len(sources), "omitted_records": total_records}
    if encoded_size(result) > limit:
        raise ValueError("Investigation context budget is too small for an explicit omission report.")
    return result

def saved(request_id):
    with connect("server") as db:
        row=db.execute("SELECT investigation_id,snapshot_json FROM rca_investigation_requests WHERE request_id=?",(request_id,)).fetchone()
        return {"investigation_id":row["investigation_id"],"snapshot":json.loads(row["snapshot_json"])} if row else None
