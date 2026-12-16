"""Resolve authenticated registry selections and reuse captured RCA submissions."""
from copy import deepcopy
import json

from loghawk.api.services import collector_tool_store, skill_store
from loghawk.database.database_layer import connect
from loghawk.skills import loader
from loghawk.skills.selection import CATEGORIES, encode, normalize_selections, package_from_revision, snapshot_selections, verify_snapshot


def capture(user, category, selections=None, legacy_names=None):
    skill_store._actor(user)
    if category not in CATEGORIES:
        raise ValueError("Unsupported Skill category.")
    if selections is None:
        return loader.snapshot_skills([] if legacy_names is None else legacy_names, category=category)
    if legacy_names:
        raise ValueError("Supply Skill ID/revision selections or legacy built-in names, not both.")
    selected = normalize_selections(selections)
    result = {"format_version": 2, "category": category,
              "max_selected_skills": loader.MAX_SELECTED_SKILLS, "skills": []}
    total = 0
    for selection in selected:
        value = skill_store.detail(selection["skill_id"], user, selection["revision_id"])
        if value["deleted_at"]:
            raise ValueError("This Skill was deleted. Choose another Skill.")
        if value["category"] != category:
            raise ValueError("Selected Skill belongs to a different category.")
        if value["revision"]["status"] != "READY":
            raise ValueError("Only Ready Skill revisions can be selected.")
        package, size = package_from_revision(value)
        total += size
        if total > loader.MAX_SNAPSHOT_BYTES:
            raise ValueError("Captured Skill content exceeds 64 KiB per category.")
        result["skills"].append(package)
    return verify_snapshot(result, category)


def capture_for_request(user, request_id, origin_software, investigation_id, *,
                        selections=None, rawlog_selections=None, legacy_names=None, rawlog_names=None):
    """Reuse an owned request's exact selections before consulting live revisions."""
    skill_store._actor(user)
    requested = {"investigation": {"selections": selections, "legacy_names": legacy_names or []},
                 "raw_log_correlation": {"selections": rawlog_selections, "legacy_names": rawlog_names or []}}
    explicit = selections is not None or rawlog_selections is not None
    if explicit:
        for item in requested.values():
            if item["selections"] is not None:
                if item["legacy_names"]:
                    raise ValueError("Supply Skill ID/revision selections or legacy built-in names, not both.")
                item["selections"] = normalize_selections(item["selections"])
        with connect("server") as db:
            owner = db.execute("SELECT userid,origin_software FROM llm_tool_requests WHERE id=?", (request_id,)).fetchone()
            if owner is not None and (owner["userid"] != user["userid"] or owner["origin_software"] != origin_software):
                raise collector_tool_store.RequestConflict("Request ID is already in use. Submit a new tracking ID.")
            saved = db.execute("SELECT result_text FROM llm_tool_calls WHERE request_id=? "
                               "AND tool_type='control' AND collector_name='skill_selection_snapshot' "
                               "AND status='COMPLETED' ORDER BY created_at,id LIMIT 1", (request_id,)).fetchone() if owner else None
        if saved is not None:
            try:
                record = json.loads(saved["result_text"])
            except (TypeError, ValueError) as exc:
                raise ValueError("Saved Skill selections could not be read.") from exc
            if (not isinstance(record, dict) or record.get("format_version") != 1
                    or record.get("investigation_id") != (investigation_id or None)
                    or encode(record.get("requested")) != encode(requested)):
                raise collector_tool_store.RequestConflict("Request ID has different Skill selections or investigation context.")
            investigation = verify_snapshot(record.get("investigation"), "investigation")
            rawlog = verify_snapshot(record.get("raw_log_correlation"), "raw_log_correlation")
            for category, snapshot in (("investigation", investigation), ("raw_log_correlation", rawlog)):
                expected = requested[category]["selections"]
                if expected is not None and (snapshot.get("format_version") != 2 or snapshot_selections(snapshot) != expected):
                    raise ValueError("Saved Skill snapshot does not match its recorded selection IDs.")
            return investigation, rawlog, deepcopy(record)
    investigation = capture(user, "investigation", selections, legacy_names)
    rawlog = capture(user, "raw_log_correlation", rawlog_selections, rawlog_names)
    record = ({"format_version": 1, "investigation_id": investigation_id or None,
               "requested": deepcopy(requested), "investigation": deepcopy(investigation),
               "raw_log_correlation": deepcopy(rawlog)} if explicit else None)
    return investigation, rawlog, record
