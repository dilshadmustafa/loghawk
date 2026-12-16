"""Server-owned custom skills, immutable revisions and packaged built-in views."""
from copy import deepcopy
import json
import re
from uuid import uuid4

import yaml

from loghawk.database.database_layer import connect, DatabaseIntegrityError
from loghawk.database.timestamps import utc_now
from loghawk.skills import loader
from loghawk.skills.authoring import limits, validate_package

ROLES = {"Administrator", "Power User", "User"}
_CATEGORIES = {"investigation", "raw_log_correlation", "remediation"}
_ID = re.compile(r"[0-9a-f]{32}")
_REVISION_FIELDS = "id,number,base_revision_id,status,content_sha256,created_by,created_at"


class NotFound(ValueError):
    """A requested skill or revision is unavailable."""


class Conflict(ValueError):
    """A name, base revision or packaged revision conflicts with current state."""


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _actor(user):
    if (not isinstance(user, dict) or not isinstance(user.get("userid"), str)
            or not user["userid"].strip() or user.get("role") not in ROLES):
        raise PermissionError("An authenticated LogHawk user is required.")
    return user["userid"]


def _category(value):
    if not isinstance(value, str) or value not in _CATEGORIES:
        raise ValueError("Skill category must be investigation, raw_log_correlation or remediation.")
    return value


def _identifier(key):
    if not isinstance(key, str) or not _ID.fullmatch(key):
        raise ValueError("Invalid skill or revision identifier.")
    return key


def _is_builtin(key):
    return isinstance(key, str) and key.startswith("builtin:")


def _permissions(user, row):
    writable = (not row.get("builtin") and not row.get("deleted_at")
                and (user["role"] == "Administrator" or row["userid"] == user["userid"]))
    return {"can_edit": bool(writable), "can_delete": bool(writable),
            "can_clone": not bool(row.get("deleted_at"))}


def _require(db, key, user, *, write=False, allow_deleted=False):
    _actor(user)
    if _is_builtin(key):
        raise ValueError("SkillsBuiltin is read-only; clone the skill to customise it.")
    _identifier(key)
    row = db.execute("SELECT * FROM skills WHERE id=?", (key,)).fetchone()
    if row is None or (row["deleted_at"] and not allow_deleted):
        raise NotFound("Skill not found or deleted.")
    result = dict(row)
    if write and user["role"] != "Administrator" and result["userid"] != user["userid"]:
        raise PermissionError("Only the owner or an Administrator may modify this custom skill.")
    return result


def _event(db, key, revision_id, user, action, details, timestamp):
    db.execute("INSERT INTO skill_events "
               "(id,skill_id,revision_id,actor_userid,action,details_json,created_at) VALUES (?,?,?,?,?,?,?)",
               (uuid4().hex, key, revision_id, user["userid"], action, _encode(details), timestamp))


def _insert_revision(db, key, revision_id, number, base, resources, validation, user, timestamp):
    db.execute("INSERT INTO skill_revisions "
               "(id,skill_id,number,base_revision_id,status,resources_json,validation_json,"
               "content_sha256,created_by,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
               (revision_id, key, number, base, validation["status"], _encode(resources),
                _encode(validation), validation["content_sha256"], user["userid"], timestamp))


def _revision(row):
    result = dict(row)
    result["resources"] = json.loads(result.pop("resources_json"))
    result["validation"] = json.loads(result.pop("validation_json"))
    return result


def _document_summary(name, resources):
    try:
        document = loader.parse_document(name, resources.get("SKILL.md", ""))
    except ValueError:
        return {"description": "", "version": None}
    return {field: document[field] for field in ("description", "version")}


def _builtin(key, user, revision_id=None):
    _actor(user)
    parts = key.split(":")
    if len(parts) != 3 or parts[0] != "builtin":
        raise ValueError("Invalid built-in skill identifier.")
    _, category, name = parts
    _category(category)
    loader._name(name)
    if name not in loader._catalog_names(category):
        raise NotFound("Built-in skill is not in its category catalog.")
    root = loader._skill_root(name, category)
    text, _ = loader._read(root.joinpath("SKILL.md"), loader.MAX_SKILL_BYTES, boundary=root)
    resources = {"SKILL.md": text}
    sidecar = root.joinpath("loghawk.yaml")
    if sidecar.is_file():
        resources["loghawk.yaml"], _ = loader._read(sidecar, loader.MAX_CAPABILITY_BYTES, boundary=root)
    references = root.joinpath("references")
    if references.is_dir():
        count = 0
        for resource in references.iterdir():
            if not resource.name.endswith(".md") or not resource.is_file():
                continue
            count += 1
            if count > loader.MAX_REFERENCES:
                raise ValueError("Built-in skill has too many reference documents.")
            resources["references/" + resource.name], _ = loader._read(
                resource, loader.MAX_REFERENCE_BYTES, boundary=root)
    validation = validate_package(category, name, resources)
    if validation["status"] != "READY":
        raise ValueError("The packaged built-in skill failed validation: " + key)
    current_id = "builtin-" + validation["content_sha256"]
    if revision_id is not None and revision_id != current_id:
        raise Conflict("This built-in revision is no longer installed. "
                       "Saved clone baselines and request snapshots retain their captured content.")
    revision = {"id": current_id, "skill_id": key, "number": 1, "base_revision_id": None,
                "status": "READY", "resources": resources, "validation": validation,
                "content_sha256": validation["content_sha256"], "created_by": "LogHawk", "created_at": None}
    result = {"id": key, "category": category, "name": name, "userid": "LogHawk", "builtin": True,
              "collection": "SkillsBuiltin", "head_revision_id": current_id, "ready_revision_id": current_id,
              "cloned_from_skill_id": None, "cloned_from_revision_id": None, "clone_source": None,
              "created_at": None, "updated_at": None, "deleted_at": None, "revision": revision,
              "revisions": [_revision_summary(revision)], "revision_count": 1, "omitted_revision_count": 0,
              "events": [], "omitted_event_count": 0, "limits": limits()}
    result.update(_document_summary(name, resources))
    result["permissions"] = _permissions(user, result)
    return result


def _revision_summary(revision):
    return {key: revision[key] for key in _REVISION_FIELDS.split(",")}


def _summary(db, row, user):
    result = dict(row)
    result.pop("clone_source_json", None)
    result["builtin"] = False
    result["collection"] = "Custom"
    head = db.execute("SELECT * FROM skill_revisions WHERE id=? AND skill_id=?",
                      (row["head_revision_id"], row["id"])).fetchone()
    if head is None:
        raise ValueError("Skill head revision is unavailable.")
    result["revision"] = _revision_summary(dict(head))
    result.update(_document_summary(row["name"], json.loads(head["resources_json"])))
    ready = db.execute("SELECT id FROM skill_revisions WHERE skill_id=? AND status='READY' "
                       "ORDER BY number DESC LIMIT 1", (row["id"],)).fetchone()
    result["ready_revision_id"] = ready["id"] if ready and not row["deleted_at"] else None
    result["permissions"] = _permissions(user, result)
    return result


def _builtin_summary(value):
    return {key: (_revision_summary(item) if key == "revision" else item)
            for key, item in value.items()
            if key not in {"clone_source", "revisions", "revision_count", "omitted_revision_count",
                           "events", "omitted_event_count", "limits"}}


def listing(user, category, query="", offset=0, limit=50, *, origin="all", status=None, ready_only=False):
    """Return bounded built-in/custom summaries, ownership and permissions."""
    _actor(user)
    _category(category)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Use offset >= 0 and limit between 1 and 100.")
    if not isinstance(query, str) or len(query) > 200 or "\x00" in query:
        raise ValueError("Skill search must contain at most 200 characters without NUL.")
    try:
        query.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Skill search must be valid UTF-8 text.") from exc
    if not isinstance(origin, str) or origin not in {"all", "mine", "builtin"}:
        raise ValueError("Skill origin must be all, mine or builtin.")
    if status is not None and (not isinstance(status, str) or status not in {"READY", "DRAFT"}):
        raise ValueError("Skill status must be READY or DRAFT.")
    if type(ready_only) is not bool:
        raise ValueError("ready_only must be a boolean.")
    term = query.strip().lower()
    builtins = []
    for name in (loader._catalog_names(category) if origin != "mine" and status != "DRAFT" else []):
        item = _builtin_summary(_builtin("builtin:" + category + ":" + name, user))
        if not term or term in (item["name"] + " " + item["description"] + " LogHawk SkillsBuiltin").lower():
            builtins.append(item)
    builtins.sort(key=lambda item: item["name"])
    where = "s.category=? AND s.deleted_at IS NULL"
    values = [category]
    if origin == "builtin":
        return {"items": builtins[offset:offset + limit], "total": len(builtins),
                "offset": offset, "limit": limit, "limits": limits()}
    if origin == "mine":
        where += " AND s.userid=?"
        values.append(user["userid"])
    if ready_only:
        where += (" AND EXISTS (SELECT 1 FROM skill_revisions ready "
                  "WHERE ready.skill_id=s.id AND ready.status='READY')")
    if status:
        where += " AND r.status=?"
        values.append(status)
    if term:
        pattern = "%" + term.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
        where += (" AND (LOWER(s.name) LIKE ? ESCAPE '!' OR LOWER(s.userid) LIKE ? ESCAPE '!' "
                  "OR LOWER(r.resources_json) LIKE ? ESCAPE '!')")
        values.extend((pattern, pattern, pattern))
    prefix = " FROM skills s JOIN skill_revisions r ON r.id=s.head_revision_id AND r.skill_id=s.id WHERE "
    items = builtins[offset:offset + limit]
    with connect("server") as db:
        count = db.execute("SELECT COUNT(*) AS total" + prefix + where, values).fetchone()["total"]
        remaining = limit - len(items)
        if remaining:
            rows = db.execute("SELECT s.*" + prefix + where + " ORDER BY s.updated_at DESC,s.id LIMIT ? OFFSET ?",
                              (*values, remaining, max(0, offset - len(builtins)))).fetchall()
            items.extend(_summary(db, row, user) for row in rows)
    return {"items": items, "total": count + len(builtins), "offset": offset, "limit": limit, "limits": limits()}


def detail(skill_id, user, revision_id=None):
    """Return package files, validation, bounded history and the captured clone baseline."""
    _actor(user)
    if _is_builtin(skill_id):
        return _builtin(skill_id, user, revision_id)
    if revision_id is not None:
        _identifier(revision_id)
    with connect("server") as db:
        row = _require(db, skill_id, user, allow_deleted=revision_id is not None)
        result = _summary(db, row, user)
        revision = db.execute("SELECT * FROM skill_revisions WHERE id=? AND skill_id=?",
                              (revision_id or row["head_revision_id"], skill_id)).fetchone()
        if revision is None:
            raise NotFound("Revision not found in this skill.")
        history = db.execute("SELECT " + _REVISION_FIELDS + " FROM skill_revisions WHERE skill_id=? "
                             "ORDER BY number DESC LIMIT 100", (skill_id,)).fetchall()
        total = db.execute("SELECT COUNT(*) AS total FROM skill_revisions WHERE skill_id=?",
                           (skill_id,)).fetchone()["total"]
        events = db.execute("SELECT * FROM skill_events WHERE skill_id=? ORDER BY created_at DESC,id DESC LIMIT 100",
                            (skill_id,)).fetchall()
        event_count = db.execute("SELECT COUNT(*) AS total FROM skill_events WHERE skill_id=?",
                                 (skill_id,)).fetchone()["total"]
    result.update(revision=_revision(revision), revisions=[dict(item) for item in history],
                  revision_count=total, omitted_revision_count=max(0, total - len(history)), limits=limits(),
                  clone_source=json.loads(row["clone_source_json"]) if row["clone_source_json"] else None,
                  events=[], omitted_event_count=max(0, event_count - len(events)))
    result.update(_document_summary(row["name"], result["revision"]["resources"]))
    for event in events:
        decoded = dict(event)
        decoded["details"] = json.loads(decoded.pop("details_json"))
        result["events"].append(decoded)
    return result


def _create(user, category, name, resources, source=None):
    _actor(user)
    _category(category)
    loader._name(name)
    resources = deepcopy(resources)
    validation = validate_package(category, name, resources)
    key, revision_id, timestamp = uuid4().hex, uuid4().hex, utc_now()
    try:
        with connect("server") as db:
            db.execute("INSERT INTO skills "
                       "(id,category,name,userid,head_revision_id,cloned_from_skill_id,cloned_from_revision_id,"
                       "clone_source_json,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (key, category, name, user["userid"], revision_id,
                        source["skill_id"] if source else None, source["revision_id"] if source else None,
                        _encode(source) if source else None, timestamp, timestamp))
            _insert_revision(db, key, revision_id, 1, None, resources, validation, user, timestamp)
            details = {"name": name, "category": category, "status": validation["status"],
                       "content_sha256": validation["content_sha256"], "total_bytes": validation["total_bytes"]}
            if source:
                details.update(source_skill_id=source["skill_id"], source_revision_id=source["revision_id"],
                               source_content_sha256=source["content_sha256"])
            _event(db, key, revision_id, user, "clone" if source else "create", details, timestamp)
    except DatabaseIntegrityError as exc:
        raise Conflict("This skill name is already reserved for your account and category, "
                       "including deleted skills. Choose another name.") from exc
    return detail(key, user, revision_id)


def create(user, category, name, resources):
    """Validate and save the first immutable custom revision."""
    return _create(user, category, name, resources)


def _renamed_resources(resources, name):
    """Rename parseable frontmatter, preserving instruction/reference text exactly.

    Malformed draft frontmatter remains editable as a draft rather than being
    silently replaced. Its validation errors explain the remaining repairs.
    """
    result = deepcopy(resources)
    text = result.get("SKILL.md", "")
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return result
    end = next((index for index in range(1, len(lines)) if lines[index].strip() == "---"), None)
    if end is None:
        return result
    header = "".join(lines[1:end])
    if len(header.encode("utf-8")) > 8192:
        return result
    try:
        metadata = yaml.load(header, Loader=loader._SkillYamlLoader)
    except yaml.YAMLError:
        return result
    if not isinstance(metadata, dict):
        return result
    metadata["name"] = name
    newline = "\r\n" if lines[0].endswith("\r\n") else "\n"
    rendered = yaml.safe_dump(metadata, allow_unicode=True, sort_keys=False).replace("\n", newline)
    result["SKILL.md"] = lines[0] + rendered + "---" + newline + "".join(lines[end + 1:])
    return result


def clone(skill_id, user, name, source_revision_id=None):
    """Create an owned copy and retain its exact source revision as a baseline."""
    _actor(user)
    loader._name(name)
    value = detail(skill_id, user, source_revision_id)
    if value.get("deleted_at"):
        raise ValueError("Cannot clone a deleted skill.")
    revision = value["revision"]
    source = {"format_version": 1, "skill_id": value["id"], "revision_id": revision["id"],
              "category": value["category"], "name": value["name"], "userid": value["userid"],
              "builtin": value["builtin"], "resources": deepcopy(revision["resources"]),
              "validation": deepcopy(revision["validation"]), "content_sha256": revision["content_sha256"]}
    return _create(user, value["category"], name, _renamed_resources(revision["resources"], name), source)


def save_revision(skill_id, user, base_revision_id, resources):
    """Append a revision only if the supplied base remains the current head."""
    _actor(user)
    if _is_builtin(skill_id):
        raise ValueError("SkillsBuiltin is read-only; clone the skill to customise it.")
    _identifier(base_revision_id)
    resources = deepcopy(resources)
    revision_id, timestamp = uuid4().hex, utc_now()
    try:
        with connect("server") as db:
            row = _require(db, skill_id, user, write=True)
            if row["head_revision_id"] != base_revision_id:
                raise Conflict("A newer revision exists. Reload and compare before saving.")
            validation = validate_package(row["category"], row["name"], resources)
            base = db.execute("SELECT number FROM skill_revisions WHERE id=? AND skill_id=?",
                              (base_revision_id, skill_id)).fetchone()
            if base is None:
                raise Conflict("The base revision does not belong to this skill.")
            changed = db.execute("UPDATE skills SET head_revision_id=?,updated_at=? "
                                 "WHERE id=? AND head_revision_id=? AND deleted_at IS NULL",
                                 (revision_id, timestamp, skill_id, base_revision_id))
            if changed.rowcount != 1:
                raise Conflict("The skill changed or was deleted. Reload before saving.")
            _insert_revision(db, skill_id, revision_id, base["number"] + 1, base_revision_id,
                             resources, validation, user, timestamp)
            _event(db, skill_id, revision_id, user, "save_revision", {
                "base_revision_id": base_revision_id, "status": validation["status"],
                "content_sha256": validation["content_sha256"], "total_bytes": validation["total_bytes"],
            }, timestamp)
    except DatabaseIntegrityError as exc:
        raise Conflict("Another revision was saved concurrently. Reload and compare before saving.") from exc
    return detail(skill_id, user, revision_id)


def soft_delete(skill_id, user):
    """Hide a skill while retaining immutable revisions, clone baselines and audit records."""
    _actor(user)
    timestamp = utc_now()
    with connect("server") as db:
        row = _require(db, skill_id, user, write=True)
        result = db.execute("UPDATE skills SET deleted_at=?,updated_at=? "
                            "WHERE id=? AND head_revision_id=? AND deleted_at IS NULL",
                            (timestamp, timestamp, skill_id, row["head_revision_id"]))
        if result.rowcount != 1:
            raise Conflict("The skill changed or was deleted. Reload before deleting.")
        _event(db, skill_id, row["head_revision_id"], user, "delete", {
            "name": row["name"], "category": row["category"], "retained_revisions": True,
        }, timestamp)
    return {"id": skill_id, "deleted_at": timestamp, "retained_revisions": True}
