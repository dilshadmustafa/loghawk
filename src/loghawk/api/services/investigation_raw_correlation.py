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
            "description": "Optional justified windows replacing incident windows. Include explicit timezone offsets; start is inclusive and end exclusive. Only saved selected raw records are accessible.",
        },
        "continuation": {
            "type": "string", "minLength": 1, "maxLength": 200,
            "description": "Opaque server-issued continuation for an existing raw-log selection. Supply it alone.",
        },
    },
    "required": [],
    "additionalProperties": False,
}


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
