"""Browse structured observations and verify field provenance without running tasks."""
from __future__ import annotations

from itertools import islice
import json
import math
import re

from loghawk.api.services import remediation_input_collection as inputs
from loghawk.api.services import remediation_store as store
from loghawk.builtin_tasks.contracts import _validate_value
from loghawk.database.database_layer import connect

_PRIVATE = re.compile(r"password|passwd|secret|token|authorization|credential|private.?key|api.?key|cookie", re.I)
_MARKER = re.compile(r"\[(?:REDACTED|NON_FINITE|TRUNCATED|OMITTED)\]|<redacted>", re.I)
_SKIP = {"stdout", "stderr", "arguments", "output_metadata", "raw_response", "__proto__", "constructor", "prototype"}


def _incomplete(item):
    return any(item.get(key) for key in ("truncated", "omitted_chars", "redacted", "omitted_count"))


def _result(payload):
    """Only unwrap known successful result envelopes. Never infer inputs from command output."""
    complete = False
    for _ in range(6):
        if not isinstance(payload, dict) or _incomplete(payload):
            break
        if "status" in payload:
            if payload["status"] != "COMPLETED":
                break
            complete = True
        if "data" in payload:
            output = payload.get("output_metadata") or {}
            stdout = (output.get("stdout") or {}) if isinstance(output, dict) else None
            if complete and isinstance(stdout, dict) and not _incomplete(stdout) and isinstance(payload["data"], (list, dict)):
                return payload
            break
        payload = payload.get("result", payload.get("payload"))
    return None


def _observations(base, source):
    for alias, item in source.get("evidence", {}).items():
        if item.get("kind") not in {"collector_result", "attached_collector"}:
            continue
        prov = item.get("provenance") or {}
        payload = item.get("payload")
        if item["kind"] == "attached_collector" and isinstance(payload, dict):
            # Investigation attachments retain the collector event's serialized result.
            prov = {**payload, **prov}
            if isinstance(payload.get("result_text"), str):
                try:
                    payload = json.loads(payload["result_text"])
                except (ValueError, RecursionError):
                    continue
        result = _result(payload)
        if not result or prov.get("status", "COMPLETED") != "COMPLETED":
            continue
        yield ({"scope": "rca", "source_id": "saved:" + alias,
                "label": str(item.get("label") or alias)[:400],
                "run_id": prov.get("run_id") or result.get("run_id"),
                "observed_at": result.get("completed_at") or prov.get("completed_at"),
                "collector": prov.get("collector_name") or result.get("collector"),
                "revision": None}, result["data"])

    saved = base["plan"]
    inherited = {x["source_id"] for x in (saved.get("preparation_input_sources") or {}).values()}
    inherited.update(x["source_id"] for x in saved.get("argument_sources", []))
    with connect("server") as db:
        events = db.execute(
            "SELECT e.id,e.revision_id,e.details_json,r.number FROM remediation_plan_events e "
            "JOIN remediation_plan_revisions r ON r.id=e.revision_id "
            "WHERE r.plan_id=? AND r.number<=? AND e.kind=? AND e.status='COMPLETED' "
            "ORDER BY e.completed_at DESC LIMIT 100", (base["plan_id"], base["number"], inputs.KIND)).fetchall()
        checks = db.execute(
            "SELECT a.run_id,a.task_ref,a.result_json,r.number FROM remediation_execution_actions a "
            "JOIN remediation_executions e ON e.id=a.execution_id "
            "JOIN remediation_plan_revisions r ON r.id=e.revision_id "
            "WHERE r.plan_id=? AND r.number<=? AND a.kind='verification' AND a.status='COMPLETED' "
            "AND NOT a.late_result ORDER BY a.completed_at DESC LIMIT 100",
            (base["plan_id"], base["number"])).fetchall()
    for row in events:
        if row["revision_id"] != base["id"] and row["id"] not in inherited:
            continue
        details = json.loads(row["details_json"])
        if (details.get("outcome") or {}).get("status") != "COMPLETED" or not details.get("configuration"):
            continue
        yield ({"scope": "plan", "source_id": row["id"], "revision": row["number"],
                "label": "Deployment refresh", "run_id": details.get("run_id"),
                "collector": details["binding"]["name"], "observed_at": details["outcome"].get("completed_at")},
               details["configuration"])
    for row in checks:
        receipt = _result(json.loads(row["result_json"] or "null"))
        if receipt:
            yield ({"scope": "plan", "source_id": "verification:" + row["run_id"],
                    "revision": row["number"], "label": "Past verification · " + row["task_ref"],
                    "collector": row["task_ref"], "run_id": row["run_id"],
                    "observed_at": receipt.get("task_completed_at") or receipt.get("completed_at")}, receipt["data"])


def _walk(value, path=(), target=(), group=()):
    if len(path) > 12:
        return
    if isinstance(value, dict):
        name = str(value.get("name", ""))
        if _incomplete(value) or _PRIVATE.search(name) or _MARKER.search(name):
            return
        context = tuple(str(value[k])[:100] for k in ("context", "namespace", "deployment", "service", "name")
                        if isinstance(value.get(k), str) and not _MARKER.search(value[k]))
        for key, child in value.items():
            if key not in _SKIP and len(key) <= 200 and not _PRIVATE.search(key) and not _MARKER.search(key):
                yield from _walk(child, path + (key,), target + context, group)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _walk(child, path + (index,), target, path + (index,))
    elif isinstance(value, str) and (not value.strip() or len(value) > 4096 or _MARKER.search(value)):
        return
    elif isinstance(value, (int, float)) and (abs(value) > 2**53 - 1 or not math.isfinite(value)):
        return
    elif path:
        yield path, value, " / ".join(target)[:350], group, ""


def _guide(binding):
    # Keep the deployment guide's ownership, time, target and literal-value checks.
    ref = binding["task_ref"]
    guide = inputs.GUIDES.get(ref)
    if guide is None:
        guide = next((g for g in inputs.GUIDES.values() if ref in (g["rollback_ref"], g["verification_ref"])), None)
    return guide


def _fields(meta, data, guide):
    if meta["collector"] != guide["collector"] or not isinstance(data, dict) or _incomplete(data):
        return
    if any(data.get(k) != guide["target"][k] for k in ("namespace", "deployment")):
        return
    try:
        observation = inputs._observation(data, guide, source_id=meta["source_id"], label=meta["label"])
    except (AttributeError, TypeError, ValueError):
        return
    problem = " ".join([*observation["issues"], *observation["field_errors"].values()])
    for key, value in observation["arguments"].items():
        if _MARKER.search(value):
            continue
        yield (key,), value, " / ".join(guide["target"].values()), (), problem


def _schema(binding, path):
    schema = binding["schema"]
    if not path or path[0] == "dry_run":
        raise ValueError("Choose a task input.")
    for key in path:
        if schema.get("type") == "object" and isinstance(key, str) and not _PRIVATE.search(key):
            schema = schema.get("properties", {}).get(key, {})
        elif schema.get("type") == "array" and type(key) is int:
            schema = schema["items"]
        else:
            raise ValueError("Select a declared non-sensitive field.")
    if schema.get("type") not in {"integer", "number", "string", "boolean", "null"}:
        raise ValueError("Choose an individual value in this input.")
    return schema


def _entries(observations, guide):
    for meta, data in observations:
        if isinstance(data, dict) and isinstance(data.get("observed_at"), str):
            meta = {**meta, "observed_at": data["observed_at"][:60]}
        fields = _fields(meta, data, guide) if guide else _walk(data)
        for path, value, target, group, problem in fields:
            yield {**meta, "candidate_id": store.digest([meta["source_id"], path, value]),
                   "source_path": list(path), "target": target, "value": value, "problem": problem,
                   "group": store.digest([meta["source_id"], group]),
                   "mapped": guide is not None}


def _compatible(value, field):
    try:
        _validate_value(value, field, "input")
        return True
    except ValueError:
        return False


def _matches(path, source_path):
    if not isinstance(path[-1], str) or not isinstance(source_path[-1], str):
        return False
    key = path[-1].casefold()
    return source_path[-1].casefold() in {key, key.removeprefix("expected_")}


def browse(base, source, binding, query):
    """Without a field path, return exact matches grouped by observation and array record."""
    fields = {}
    if query.path:
        fields[tuple(query.path)] = _schema(binding, query.path)
    else:
        for key, field in binding["schema"].get("properties", {}).items():
            if key != "dry_run" and not _PRIVATE.search(key) and field["type"] not in {"object", "array"}:
                fields[(key,)] = field
    search = query.search.strip().casefold()
    items, conflicts, first = [], set(), {}
    skipped = matched = 0
    limited = False
    guide = _guide(binding)
    projection = guide if guide and (not query.path or query.path[0] in guide["fields"]) else None
    entries = _entries(_observations(base, source), projection)
    for index, entry in enumerate(islice(entries, 20001)):
        if index == 20000:
            limited = True
            break
        for path, field in fields.items():
            exact = _matches(path, entry["source_path"])
            if entry["mapped"] and entry["source_path"] != list(path):
                continue
            if not exact and (not query.path or query.scope == "suggested"):
                continue
            if not _compatible(entry["value"], field):
                continue
            if exact:
                identity = store.encode(entry["value"])
                if first.setdefault(path, identity) != identity:
                    conflicts.add(path)
            if query.scope != "suggested" and entry["scope"] != query.scope:
                continue
            if search and search not in " ".join(str(entry[k]) for k in (
                    "source_path", "value", "label", "collector", "target", "observed_at", "run_id")).casefold():
                continue
            if skipped < query.offset:
                skipped += 1
                continue
            matched += 1
            if len(items) < (40 if query.path else 200):
                items.append({**entry, "path": list(path)})
    for item in items:
        item["conflict"] = tuple(item["path"]) in conflicts or limited
    return {"items": items, "limited": limited, "next_offset": query.offset + len(items)
            if matched > len(items) else None}


def validate_sources(base, source, choices, plan):
    """Trust only values reconstructed from the owner's selected snapshot and saved observations."""
    if not choices:
        return []
    steps = {s["step_id"]: s for s in plan["steps"]}
    observations = list(_observations(base, source))
    indexed, saved, seen = {}, [], set()
    for choice in choices:
        step = steps.get(choice["step_id"])
        kind, index, path = choice["kind"], choice["check_index"], choice["path"]
        location = (choice["step_id"], kind, index, tuple(path))
        if not step or location in seen or (kind == "verification") != (index is not None):
            raise ValueError("Invalid or duplicate argument source. Review the selected step.")
        seen.add(location)
        try:
            action = step["verification"][index]["collector"] if kind == "verification" else step[kind]
            if not action or action["task_ref"] != choice["task_ref"]:
                raise ValueError("The source belongs to a different task.")
            value = action["arguments"]
            for key in path:
                value = value[key]
        except (IndexError, KeyError, TypeError) as exc:
            raise ValueError("The populated argument was removed. Review its source.") from exc
        binding = action["binding"]
        schema = _schema(binding, path)
        # Generic tasks share the same tree. The guided lab tasks share the same guarded projection.
        guide = _guide(binding)
        projection = guide if guide and path[0] in guide["fields"] else None
        group = projection["id"] if projection else None
        if group not in indexed:
            indexed[group] = {e["candidate_id"]: e for e in islice(_entries(observations, projection), 20000)}
        entry = indexed[group].get(choice["candidate_id"])
        if (not entry or entry["problem"] or store.encode(value) != store.encode(entry["value"])
                or not _compatible(value, schema) or (group and entry["source_path"] != path)):
            raise ValueError("The selected evidence no longer matches this field. Review it again.")
        saved.append({**choice, **{k: entry[k] for k in ("scope", "source_id", "source_path", "label",
                                                        "run_id", "revision", "observed_at", "target")}})
    return saved
