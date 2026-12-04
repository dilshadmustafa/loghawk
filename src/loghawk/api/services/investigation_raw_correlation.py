"""Pure timestamp selection and bounded preparation of saved raw-log evidence.

This module does not read storage, call models, infer identities, or correlate
records. The caller supplies the immutable request snapshot and performs all AI
correlation. Canonical references remain available for persisted provenance;
model_context converts them to request-scoped labels before model invocation.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime

from loghawk.api.services import investigation_assessment as assessment
from loghawk.builtin_tasks.contracts import validate_arguments
from loghawk.database.timestamps import normalize_incident_evidence_window


ANALYZE_RAW_LOGS_SCHEMA = {
    "type": "object",
    "properties": {
        "incident_labels": {
            "type": "array", "items": {"type": "string", "minLength": 2, "maxLength": 32},
            "minItems": 1, "maxItems": 64,
            "description": "Optional supplied E-labels of linked incidents. Omit for all linked incidents.",
        },
        "windows": {
            "type": "array", "minItems": 1, "maxItems": 8,
            "items": {
                "type": "object",
                "properties": {
                    "start_time": {"type": "string", "minLength": 1, "maxLength": 80},
                    "end_time": {"type": "string", "minLength": 1, "maxLength": 80},
                    "reason": {"type": "string", "minLength": 1, "maxLength": 500},
                },
                "required": ["start_time", "end_time", "reason"],
                "additionalProperties": False,
            },
            "description": "Optional justified windows replacing incident windows. Use only to investigate a specific gap in saved raw evidence, not to turn historical attachments into current observations. Prefer a returned continuation for more records in an existing selection. Include explicit timezone offsets; start is inclusive and end exclusive. Only saved selected raw records are accessible.",
        },
        "continuation": {
            "type": "string", "minLength": 1, "maxLength": 200,
            "description": "Opaque server-issued continuation for the next batch of an existing saved raw-log selection. Copy continuation_arguments exactly; for example, {\"continuation\":\"C1\"} is the entire arguments object. Use only a token returned by this request. Omit incident_labels and windows because the token already identifies them. To request a different selection, omit continuation.",
        },
    },
    "required": [],
    "additionalProperties": False,
}



CORRELATION_FORMAT_VERSION = 4


def response_schema(format_version=1, allowed_labels=None):
    """Use the immutable request's correlation format, preserving old requests."""
    if format_version == 1:
        schema = json.loads(json.dumps(assessment.ASSESSMENT_SCHEMA))
        return _constrain_labels(schema, allowed_labels, format_version)
    if format_version not in {2, 3, CORRELATION_FORMAT_VERSION}:
        raise ValueError("Unsupported saved raw-log correlation format.")
    schema = {
        "type": "object",
        "properties": {
            "assessment": json.loads(json.dumps(assessment.ASSESSMENT_SCHEMA)),
            "correlations": {
                "type": "array", "maxItems": 3,
                "items": {
                    "type": "object",
                    "properties": {
                        "identifier_value": {"type": "string", "minLength": 1, "maxLength": 512},
                        "events": {
                            "type": "array", "minItems": 2, "maxItems": 6,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "reference": {"type": "string", "minLength": 2, "maxLength": 200},
                                    "identifier_path": {"type": "string", "minLength": 1, "maxLength": 512},
                                },
                                "required": ["reference", "identifier_path"], "additionalProperties": False,
                            },
                        },
                        "interpretation": {"type": "string", "minLength": 1, "maxLength": 1000},
                        "uncertainties": {
                            "type": "array", "maxItems": 5,
                            "items": {"type": "string", "minLength": 1, "maxLength": 500},
                        },
                    },
                    "required": ["identifier_value", "events", "interpretation", "uncertainties"],
                    "additionalProperties": False,
                },
            },
            "correlation_limitations": {
                "type": "array", "maxItems": 10,
                "items": {"type": "string", "minLength": 1, "maxLength": 1000},
            },
        },
        "required": ["assessment", "correlations", "correlation_limitations"],
        "additionalProperties": False,
    }

    if format_version in {3, 4}:
        # New raw-stage output contains only links and limitations. The reasoning
        # stage writes the assessment from chains and their primary records.
        schema["properties"].pop("assessment")
        schema["required"].remove("assessment")
    if format_version == 4:
        chains = schema["properties"]["correlations"]
        chains["maxItems"] = 1
        chains["items"]["properties"]["events"]["maxItems"] = 3
    return _constrain_labels(schema, allowed_labels, format_version)


def event_index(rows):
    """Project scalar fields without assigning identifier roles or matching IDs."""
    result = []
    for row in rows:
        original = row.get("original_record")
        if not isinstance(original, dict):
            continue
        fields = []
        eligible = 0
        for name, value in original.items():
            if not isinstance(name, str):
                continue
            if isinstance(value, bool) or not isinstance(value, (str, int)):
                continue
            eligible += 1
            pointer = "/" + name.replace("~", "~0").replace("/", "~1")
            if len(fields) >= 32 or len(pointer) > 512 or len(str(value)) > 512:
                continue
            fields.append({
                "path": pointer,
                "type": "string" if isinstance(value, str) else "integer",
                "value": value,
            })
        result.append({
            "reference": row["evidence_ref"],
            "timestamp_utc": row["timestamp_utc"],
            "fields": fields,
            "eligible_scalar_fields_omitted": eligible - len(fields),
        })
    return result


def _constrain_labels(schema, allowed_labels, format_version):
    """Constrain generation to primary records actually present in this call."""
    if allowed_labels is None:
        return schema
    labels = list(dict.fromkeys(allowed_labels))
    decision = schema if format_version == 1 else schema["properties"].get("assessment")
    if decision is not None:
        for field in ("observations", "hypotheses", "contradictions", "conclusion"):
            claim = decision["properties"][field]
            if field != "conclusion":
                claim = claim["items"]
            references = claim["properties"]["references"]
            if labels:
                references["items"]["enum"] = labels
            else:
                references["maxItems"] = 0
    if format_version != 1:
        chains = schema["properties"]["correlations"]
        if labels:
            chains["items"]["properties"]["events"]["items"]["properties"]["reference"]["enum"] = labels
        else:
            chains["maxItems"] = 0
    return schema


def _identifier_at(original, pointer):
    """Resolve an exact JSON Pointer selected by AI, without searching for IDs."""
    if not pointer.startswith("/"):
        raise ValueError("Correlation identifier_path must be a JSON Pointer into original_record.")
    value = original
    for encoded in pointer[1:].split("/"):
        for index, char in enumerate(encoded):
            if char == "~" and (index + 1 == len(encoded) or encoded[index + 1] not in "01"):
                raise ValueError("Invalid escape in correlation identifier_path.")
        part = encoded.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and part.isascii() and part.isdigit() and (
            part == "0" or not part.startswith("0")
        ) and int(part) < len(value):
            value = value[int(part)]
        else:
            raise ValueError("Correlation identifier_path is absent from its cited original record.")
    if isinstance(value, bool) or not isinstance(value, (str, int)) or str(value) == "":
        raise ValueError("Correlation identifiers must be nonempty strings or integers in the cited records.")
    return value


def correction_context(value, aliases, rows):
    """Project AI-cited records and their identifier fields; never find matches."""
    chains = value.get("correlations") if isinstance(value, dict) else None
    if not isinstance(chains, list) or len(chains) != 1:
        return None
    try:
        chain = validate_arguments(
            response_schema(4)["properties"]["correlations"]["items"], chains[0])
    except (ValueError, TypeError):
        return None
    lookup = {aliases[row["evidence_ref"]]: row for row in rows
              if row["evidence_ref"] in aliases}
    selected = {}
    feedback = []
    for event in chain["events"]:
        label = event["reference"]
        item = {"reference": label, "identifier_path": event["identifier_path"]}
        row = lookup.get(label)
        if row is None:
            item["error"] = "This reference was not supplied in the original model input."
        else:
            selected[row["evidence_ref"]] = row
            try:
                identifier = _identifier_at(row["original_record"], event["identifier_path"])
                item.update(actual_value=identifier,
                            actual_type="string" if isinstance(identifier, str) else "integer",
                            matches_proposed_identifier=str(identifier) == chain["identifier_value"])
            except (ValueError, TypeError) as exc:
                item["error"] = str(exc)[:600]
        feedback.append(item)
    if len(selected) < 2:
        return None
    return {
        "rejected_chain": {"identifier_value": chain["identifier_value"],
                           "events": chain["events"]},
        "validation_feedback": feedback,
        "records": sorted(selected.values(), key=lambda row: (row["timestamp_utc"], row["evidence_ref"])),
    }


def validate_response(value, aliases, rows, format_version=1):
    """Check AI-selected links, not discover links or certify causal meaning."""
    if format_version == 1:
        return {"assessment": validate_report(value, aliases, rows),
                "correlations": [], "correlation_limitations": []}
    result = validate_arguments(response_schema(format_version), value)
    result["assessment"] = validate_report(result["assessment"], aliases, rows) if format_version == 2 else None
    lookup = {aliases[row["evidence_ref"]]: row for row in rows if row["evidence_ref"] in aliases}
    if not result["correlations"] and not result["correlation_limitations"]:
        raise ValueError("Explain why no correlation examples can be supported by the supplied raw records.")
    for chain in result["correlations"]:
        seen = set()
        previous_time = None
        identifier_type = None
        for event in chain["events"]:
            label = event["reference"]
            if label not in lookup:
                raise ValueError("Correlation event must cite a raw record supplied in this model call.")
            if label in seen:
                raise ValueError("A correlation example cannot repeat the same raw record.")
            seen.add(label)
            row = lookup[label]
            identifier = _identifier_at(row["original_record"], event["identifier_path"])
            if str(identifier) != chain["identifier_value"] or (
                identifier_type is not None and type(identifier) is not identifier_type
            ):
                raise ValueError("Correlation identifier does not match the cited original fields with a consistent type.")
            identifier_type = type(identifier)
            point, error = _timestamp(row.get("timestamp_utc"))
            if error or (previous_time is not None and point < previous_time):
                raise ValueError("Correlation events must follow supplied UTC timestamp order; discuss clock uncertainty separately.")
            previous_time = point
            event["reference"] = row["evidence_ref"]
    return result


def validate_response_parts(value, aliases, rows, format_version=1):
    """Retain independently valid components; never repair unsupported citations."""
    # Bound the entire output before attempting component-level validation.
    encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if len(encoded.encode("utf-8")) > 32000:
        raise ValueError("Raw-log correlation response exceeds its JSON size limit.")
    schema = response_schema(format_version)
    expected = set(schema["required"])
    if not isinstance(value, dict) or set(value) != expected:
        raise ValueError("Raw-log response must contain exactly the declared fields.")
    candidate = value if format_version == 1 else value.get("assessment")
    if format_version not in {3, 4} and (not isinstance(candidate, dict) or
            set(candidate) != set(assessment.ASSESSMENT_SCHEMA["required"])):
        raise ValueError("Raw-log assessment must contain exactly the declared fields.")
    issues = []
    available = {aliases[row["evidence_ref"]] for row in rows if row["evidence_ref"] in aliases}

    def reject(location, exc, component):
        labels = []
        def collect(item):
            if isinstance(item, dict):
                for key, child in item.items():
                    if key == "reference" and isinstance(child, str):
                        labels.append(child)
                    elif key == "references" and isinstance(child, list):
                        labels.extend(label for label in child if isinstance(label, str))
                    else:
                        collect(child)
            elif isinstance(item, list):
                for child in item:
                    collect(child)
        collect(component)
        issues.append({"location": location, "error": str(exc)[:600],
                       "rejected_labels": sorted(set(labels) - available)[:20]})

    def empty():
        return {"observations": [], "hypotheses": [], "contradictions": [],
                "missing_evidence": [], "next_steps": [],
                "conclusion": {"text": "Correlation validation is incomplete; a verified root cause is not established.", "references": []}}

    decision = None
    if format_version not in {3, 4}:
        decision = empty()
        for field in ("observations", "hypotheses", "contradictions", "conclusion"):
            items = [candidate[field]] if field == "conclusion" else candidate[field]
            if not isinstance(items, list) or len(items) > 10:
                reject("assessment." + field, ValueError("Expected at most ten claims."), items)
                continue
            for index, claim in enumerate(items):
                probe = empty()
                probe[field] = claim if field == "conclusion" else [claim]
                try:
                    checked = validate_report(probe, aliases, rows)[field]
                    if field == "conclusion":
                        decision[field] = checked
                    else:
                        decision[field].extend(checked)
                except (ValueError, TypeError, KeyError) as exc:
                    reject(f"assessment.{field}[{index}]", exc, claim)
        for field in ("missing_evidence", "next_steps"):
            try:
                decision[field] = validate_arguments({"type": "object", "properties": {
                    field: assessment.ASSESSMENT_SCHEMA["properties"][field]},
                    "required": [field], "additionalProperties": False}, {field: candidate[field]})[field]
            except (ValueError, TypeError, KeyError) as exc:
                reject("assessment." + field, exc, candidate[field])
    chains, limitations = [], []
    if format_version != 1:
        for field in ("correlations", "correlation_limitations"):
            items = value[field]
            spec = schema["properties"][field]
            if not isinstance(items, list) or len(items) > spec["maxItems"]:
                reject(field, ValueError("Invalid component list or too many items."), items)
                continue
            for index, item in enumerate(items):
                try:
                    if field == "correlations":
                        probe = {"correlations": [item], "correlation_limitations": []}
                        if format_version == 2:
                            probe["assessment"] = empty()
                        chains.extend(validate_response(probe, aliases, rows, format_version)[field])
                    else:
                        checked = validate_arguments({"type": "object", "properties": {
                            "item": spec["items"]}, "required": ["item"],
                            "additionalProperties": False}, {"item": item})
                        limitations.append(checked["item"])
                except (ValueError, TypeError, KeyError) as exc:
                    reject(f"{field}[{index}]", exc, item)
        if not chains and not limitations:
            reject("correlations", ValueError("No supported examples or explanation supplied."), [])
    if issues:
        caveat = "Some model components failed validation and were excluded; valid components are retained. Review validation issues and coverage before drawing conclusions."
        if decision is not None and len(decision["missing_evidence"]) < 10:
            decision["missing_evidence"].append(caveat)
        if len(limitations) < 10:
            limitations.append(caveat)
    return {"assessment": decision, "correlations": chains,
            "correlation_limitations": limitations, "validation_issues": issues}


def _timestamp(value):
    """Return (UTC instant, error), never supplying an absent timezone."""
    if value is None or value == "":
        return None, "missing_timestamp"
    if not isinstance(value, (str, datetime)):
        return None, "invalid_timestamp"
    try:
        point = value if isinstance(value, datetime) else datetime.fromisoformat(
            value.strip().replace("Z", "+00:00")
        )
        if point.utcoffset() is None:
            return None, "timezone_unresolved"
        return point.astimezone(UTC), None
    except (ValueError, TypeError, OverflowError):
        return None, "invalid_timestamp"


def _iso(point):
    return point.isoformat(timespec="microseconds")


def _window(start, end, *, end_exclusive, **extra):
    left, left_error = _timestamp(start)
    right, right_error = _timestamp(end)
    if left_error or right_error:
        return None, left_error or right_error
    if right < left or (end_exclusive and right == left):
        return None, "invalid_interval"
    return {
        "start_time": _iso(left), "end_time": _iso(right),
        "end_exclusive": end_exclusive, **extra,
    }, None


def define_windows(snapshot, aliases, arguments):
    """Resolve selected incident labels and timezone-aware timestamp windows.

    All returned data is JSON serializable. A continuation is validated for
    shape only; the caller must resolve it against server-owned request state.
    """
    args = validate_arguments(ANALYZE_RAW_LOGS_SCHEMA, arguments)
    if "continuation" in args and len(args) != 1:
        raise ValueError("Supply a raw-log continuation alone; its saved windows cannot be changed.")
    if "continuation" in args:
        return {"windows": [], "incident_windows": [], "coverage": {},
                "continuation": args["continuation"]}

    linked = {}
    for incident in snapshot.get("incidents", []):
        reference = "incident:" + str(incident["id"])
        label = aliases.get(reference)
        if label:
            linked[label] = incident
    selected_labels = list(dict.fromkeys(args.get("incident_labels", list(linked))))
    if any(label not in linked for label in selected_labels):
        raise ValueError("incident_labels must contain only supplied labels of linked incidents.")

    incident_windows = []
    excluded = []
    fallbacks = []
    provisional_labels = []
    for label in selected_labels:
        incident = linked[label]
        details = incident.get("primary_details") or {}
        provisional = incident.get("provisional_evidence_window")
        if provisional:
            window, error = _window(
                provisional.get("evidence_start_time"), provisional.get("evidence_end_time"),
                end_exclusive=True, incident_label=label,
                origin="ongoing_incident_provisional_cutoff",
            )
            if window is not None:
                provisional_labels.append(label)
        else:
            try:
                evidence_window = normalize_incident_evidence_window(details)
            except ValueError as exc:
                excluded.append({"incident_label": label, "reason": str(exc)})
                continue
            if evidence_window:
                window, error = _window(
                    evidence_window["evidence_start_time"], evidence_window["evidence_end_time"],
                    end_exclusive=True, incident_label=label,
                    origin="incident_evidence_interval",
                )
            else:
                window, error = _window(
                    details.get("start_time"), details.get("end_time"),
                    end_exclusive=False, incident_label=label,
                    origin="legacy_incident_interval",
                )
                if window is not None:
                    fallbacks.append({
                        "incident_label": label, "reason": "Explicit evidence window not present."
                    })
        if window is None:
            excluded.append({"incident_label": label, "reason": error})
        else:
            incident_windows.append(window)

    windows = []
    if "windows" in args:
        for item in args["windows"]:
            window, error = _window(
                item["start_time"], item["end_time"], end_exclusive=True,
                reason=item["reason"], origin="model_recommended_interval",
            )
            if error:
                raise ValueError(
                    "Raw-log windows require valid ordered timestamps with explicit "
                    "timezone offsets and an end strictly after the start: " + error
                )
            windows.append(window)
    else:
        windows = [dict(item) for item in incident_windows]

    return {
        "windows": windows, "incident_windows": incident_windows, "continuation": None,
        "coverage": {
            "linked_incidents": len(snapshot.get("incidents", [])),
            "selected_incidents": len(selected_labels),
            "valid_incident_windows": len(incident_windows),
            "excluded_incident_windows": excluded,
            "incident_window_fallbacks": fallbacks,
            "provisional_incident_windows": provisional_labels,
            "model_recommended_windows": "windows" in args,
            "no_valid_windows": not bool(windows),
        },
    }


def scope_fingerprint(snapshot, scope):
    """Bind opaque server continuation state to the exact snapshot and windows."""
    payload = {"snapshot": snapshot, "windows": scope["windows"],
               "incident_windows": scope["incident_windows"]}
    return hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False, default=str,
    ).encode("utf-8")).hexdigest()


def semantic_selection_key(snapshot, scope, cursor):
    """Ignore explanatory annotations, retaining exact snapshot, bounds and membership."""
    def bounds(items, membership=False):
        return sorted({(_iso(_timestamp(item["start_time"])[0]),
                        _iso(_timestamp(item["end_time"])[0]), bool(item["end_exclusive"]),
                        item.get("incident_label", "") if membership else "") for item in items})
    payload = {"snapshot": snapshot, "windows": bounds(scope["windows"]),
               "incident_windows": bounds(scope["incident_windows"], True), "cursor": cursor}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")).hexdigest()


def _parsed_windows(windows):
    return [
        (_timestamp(item["start_time"])[0], _timestamp(item["end_time"])[0],
         item["end_exclusive"])
        for item in windows
    ]


def _contains(point, interval):
    start, end, exclusive = interval
    return start <= point and (point < end if exclusive else point <= end)


def select_records(snapshot, aliases, scope):
    """Select only saved raw-log rows by timestamp; preserve complete originals.

    Deduplication uses canonical source/record provenance, solely to avoid
    repeating one row for overlapping windows. Incident labels describe time
    membership, never an inferred causal or identity relationship.
    """
    if scope.get("continuation"):
        raise ValueError("Resolve the server-owned continuation before selecting raw logs.")
    windows = _parsed_windows(scope["windows"])
    incident_windows = _parsed_windows(scope["incident_windows"])
    coverage = dict(scope["coverage"])
    coverage.update({
        "raw_sources": 0, "non_raw_sources_excluded": 0,
        "selected_snapshot_records": 0, "outside_windows_records": 0,
        "missing_timestamp_records": 0, "invalid_timestamp_records": 0,
        "timezone_unresolved_records": 0, "unavailable_reference_records": 0,
        "duplicate_records": 0, "candidate_records": 0,
        "raw_collector_sources_without_records": 0,
    })
    rows = []
    seen = set()
    for source in snapshot.get("evidence", []):
        if source.get("evidence_type") != "raw-logs":
            coverage["non_raw_sources_excluded"] += 1
            continue
        coverage["raw_sources"] += 1
        source_label = "S" + str(coverage["raw_sources"])
        records = source.get("records", [])
        if not records and source.get("collector_evidence"):
            coverage["raw_collector_sources_without_records"] += 1
        mapping = source.get("mapping") or {}
        timestamp_field = mapping.get("timestamp", "timestamp")
        selected_numbers = source.get("selected_record_numbers")
        allowed_numbers = set(selected_numbers) if selected_numbers is not None else None
        for record in records:
            number = record.get("record_number")
            # Respect the saved explicit selection even for a defensive caller
            # supplying a snapshot containing additional record rows.
            if allowed_numbers is not None and number not in allowed_numbers:
                continue
            reference = f"source:{source['source_id']}:record:{number}"
            if reference in seen:
                coverage["duplicate_records"] += 1
                continue
            seen.add(reference)
            coverage["selected_snapshot_records"] += 1
            if reference not in aliases:
                coverage["unavailable_reference_records"] += 1
                continue
            original = record.get("original_record")
            value = original.get(timestamp_field) if (
                isinstance(original, dict) and isinstance(timestamp_field, str)
            ) else None
            point, error = _timestamp(value)
            if error:
                coverage[error + "_records"] += 1
                continue
            memberships = [index + 1 for index, window in enumerate(windows)
                           if _contains(point, window)]
            if not memberships:
                coverage["outside_windows_records"] += 1
                continue
            incident_labels = [
                scope["incident_windows"][index]["incident_label"]
                for index, window in enumerate(incident_windows)
                if _contains(point, window)
            ]
            rows.append({
                "evidence_ref": reference,
                "timestamp_utc": _iso(point),
                "source_label": source_label,
                "source_name": source.get("name", ""),
                "incident_labels": list(dict.fromkeys(incident_labels)),
                "window_indexes": memberships,
                "original_record": original,
            })
    rows.sort(key=lambda row: (row["timestamp_utc"], row["source_label"], row["evidence_ref"]))
    coverage["candidate_records"] = len(rows)
    coverage["selected_records"] = coverage["selected_snapshot_records"]
    coverage["eligible_records"] = coverage["candidate_records"]
    coverage["outside_window_records"] = coverage["outside_windows_records"]
    return {
        "records": rows, "windows": scope["windows"],
        "incident_windows": scope["incident_windows"], "coverage": coverage,
    }


def make_batch(selection, cursor, fits):
    """Build a chronological batch using the caller's complete-message budget.

    fits(payload) must account for prompts, schema, prior claims and output
    reservation. A row is never shortened. Oversized rows that cannot fit an
    otherwise empty batch are skipped with explicit counts and bounded examples.
    next_cursor is the first unconsumed row, or None when the scope is exhausted.
    """
    rows = selection["records"]
    if isinstance(cursor, bool) or not isinstance(cursor, int) or not 0 <= cursor <= len(rows):
        raise ValueError("Invalid server-owned raw-log cursor.")
    start = cursor
    included = []
    skipped = []
    skipped_count = 0

    def payload(position):
        coverage = dict(selection["coverage"])
        coverage.update({
            "cursor_start": start, "cursor_end": position,
            "examined_records": position - start, "included_records": len(included),
            "oversized_records": skipped_count,
            "oversized_record_examples": list(skipped),
            "oversized_examples_omitted": max(0, skipped_count - len(skipped)),
            "remaining_records": len(rows) - position,
            "omitted_records": len(rows) - position + skipped_count,
            "original_records_truncated": 0,
        })
        return {
            "windows": selection["windows"], "records": list(included),
            "coverage": coverage,
            "next_cursor": position if position < len(rows) else None,
            "exhausted": position >= len(rows),
        }

    if not fits(payload(cursor)):
        raise ValueError("Raw-log model budget cannot fit the window and coverage report.")
    while cursor < len(rows):
        row = rows[cursor]
        included.append(row)
        if fits(payload(cursor + 1)):
            cursor += 1
            continue
        included.pop()
        if included:
            break
        # Only skip a row after proving it cannot fit a fresh empty batch.
        skipped_count += 1
        if len(skipped) < 8:
            skipped.append({"evidence_ref": row["evidence_ref"],
                            "reason": "Complete original record exceeds the model input budget."})
        cursor += 1
        while skipped and not fits(payload(cursor)):
            skipped.pop()
        if not fits(payload(cursor)):
            raise ValueError("Raw-log model budget cannot fit an explicit oversized-record report.")

    result = payload(cursor)
    if not fits(result):
        raise ValueError("Raw-log model budget cannot fit the final batch coverage.")
    return result


def validate_report(value, aliases, rows):
    """Accept citations only to the raw records actually supplied to this model."""
    references = {row["evidence_ref"]: "saved raw log record" for row in rows}
    return assessment.validate_model_assessment(value, aliases, references)



def correlation_packets(report):
    """Keep every AI-selected chain indivisible from its complete raw events.

    No records are searched or correlated here. Saved examples already passed
    validation; this only retrieves their supporting rows for bounded projection.
    Older reports without structured examples naturally yield no chain packets.
    """
    lookup = {row["evidence_ref"]: row for row in report.get("supporting_records", [])}
    packets = []
    for chain in report.get("correlations", []):
        references = list(dict.fromkeys(event["reference"] for event in chain["events"]))
        if any(reference not in lookup for reference in references):
            raise ValueError("Saved correlation example has supporting raw records absent from its report.")
        packets.append({"chain": chain, "records": [lookup[reference] for reference in references]})
    return packets


def claim_packets(report, rows):
    """Keep each validated claim indivisible from all its supporting raw rows.

    A caller can admit or omit complete packets when preparing its next model
    input. It must explicitly report omissions and preserve missing_evidence and
    next_steps separately; dropping a citation from an admitted claim is invalid.
    """
    lookup = {row["evidence_ref"]: row for row in rows}
    packets = []
    for section in ("observations", "hypotheses", "contradictions", "conclusion"):
        claims = [report[section]] if section == "conclusion" else report[section]
        for claim in claims:
            if any(reference not in lookup for reference in claim["references"]):
                raise ValueError("Raw-log claim has supporting records absent from its payload.")
            packets.append({
                "section": section, "claim": claim,
                "records": [lookup[reference] for reference in dict.fromkeys(claim["references"])],
            })
    return packets
