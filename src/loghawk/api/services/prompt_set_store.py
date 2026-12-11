"""Server-owned custom prompt sets and immutable authored revisions."""
from copy import deepcopy
from hashlib import sha256
import json
import re
import unicodedata
from uuid import uuid4

from loghawk.database.database_layer import connect, DatabaseIntegrityError
from loghawk.database.timestamps import utc_now
from loghawk.prompts import catalog

AUTHORS = {"Administrator", "Power User"}
ROLES = AUTHORS | {"User"}
_ID = re.compile(r"[0-9a-f]{32}")


class NotFound(ValueError):
    """A requested prompt set or revision is unavailable."""


class Conflict(ValueError):
    """A name or base revision conflicts with an existing saved set."""


def _actor(user, *, author=False):
    if (not isinstance(user, dict) or not isinstance(user.get("userid"), str)
            or not user["userid"].strip() or user.get("role") not in ROLES):
        raise PermissionError("An authenticated LogHawk user is required.")
    if author and user["role"] not in AUTHORS:
        raise PermissionError("Administrator or Power User role required to author prompt sets.")
    return user["userid"]


def _builtin_id(key):
    return isinstance(key, str) and key in {catalog.BUILTIN_ID, catalog.BUILTIN_NAME}


def _identifier(key):
    if not isinstance(key, str) or not _ID.fullmatch(key):
        raise ValueError("Invalid prompt-set or revision identifier.")
    return key


def _metadata(name, description):
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 80:
        raise ValueError("Prompt-set name must contain 1-80 characters.")
    name = unicodedata.normalize("NFKC", name.strip())
    if len(name) > 80 or any(ord(char) < 32 for char in name):
        raise ValueError("Prompt-set name contains unsupported characters or is too long.")
    if name.casefold() == catalog.BUILTIN_NAME.casefold():
        raise ValueError("PromptSetBuiltin is a reserved name; choose a custom name.")
    if not isinstance(description, str) or len(description) > 2000 or "\x00" in description:
        raise ValueError("Prompt-set description must be text of at most 2000 characters.")
    try:
        name.encode("utf-8")
        description.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Prompt-set metadata must be valid UTF-8 text.") from exc
    return name, name.casefold(), description


def _permissions(user, row):
    writable = (not row.get("builtin") and not row.get("deleted_at")
                and user["role"] in AUTHORS
                and (user["role"] == "Administrator" or row.get("userid") == user["userid"]))
    return {"can_edit": bool(writable), "can_delete": bool(writable),
            "can_clone": user["role"] in AUTHORS and not bool(row.get("deleted_at"))}


def _require(db, key, user, *, write=False, allow_deleted=False):
    _actor(user, author=write)
    if _builtin_id(key):
        raise ValueError("PromptSetBuiltin is read-only; clone it to customise its prompts.")
    _identifier(key)
    row = db.execute("SELECT * FROM prompt_sets WHERE id=?", (key,)).fetchone()
    if row is None or (row["deleted_at"] and not allow_deleted):
        raise NotFound("Prompt set not found or deleted.")
    result = dict(row)
    if write and user["role"] != "Administrator" and result["userid"] != user["userid"]:
        raise PermissionError("Power Users may modify only their own prompt sets.")
    return result


def _event(db, key, revision_id, user, action, details, timestamp):
    db.execute("INSERT INTO prompt_set_events "
               "(id,prompt_set_id,revision_id,actor_userid,action,details_json,created_at) "
               "VALUES (?,?,?,?,?,?,?)",
               (uuid4().hex, key, revision_id, user["userid"], action, catalog.encode(details), timestamp))


def _insert_revision(db, key, revision_id, number, base, prompts, validation, user, timestamp):
    db.execute("INSERT INTO prompt_set_revisions "
               "(id,prompt_set_id,number,base_revision_id,status,prompts_json,validation_json,"
               "content_sha256,created_by,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
               (revision_id, key, number, base, validation["status"], catalog.encode(prompts),
                catalog.encode(validation), catalog.digest(prompts), user["userid"], timestamp))


def _revision(row):
    result = dict(row)
    result["prompts"] = json.loads(result.pop("prompts_json"))
    result["validation"] = json.loads(result.pop("validation_json"))
    return result


def _builtin(user, revision_id=None):
    _actor(user)
    prompts = catalog.builtin_collection()
    digest = catalog.digest(prompts)
    current_id = "builtin-" + digest
    if revision_id is not None and revision_id != current_id:
        raise Conflict("This packaged built-in revision is no longer installed. "
                       "Existing request snapshots retain their original prompt text.")
    # Packaged content remains readable if authoring limits are reduced. Cloning
    # and saving custom content always apply the current configured limits.
    validation = {
        "status": "READY", "errors": [],
        "total_bytes": sum(len(text.encode("utf-8")) for text in prompts.values()),
        "prompts": [{"path": path, "bytes": len(text.encode("utf-8")), "errors": [],
                     "sha256": sha256(text.encode("utf-8")).hexdigest()}
                    for path, text in prompts.items()],
        "limits": catalog.limits(), "packaged_builtin": True,
    }
    revision = {"id": current_id, "prompt_set_id": catalog.BUILTIN_ID, "number": 1,
                "base_revision_id": None, "status": "READY", "prompts": prompts,
                "validation": validation, "content_sha256": digest,
                "created_by": "LogHawk", "created_at": None}
    result = {"id": catalog.BUILTIN_ID, "name": catalog.BUILTIN_NAME,
              "description": "The supplied LogHawk prompt set. Clone to customise.",
              "userid": "LogHawk", "builtin": True, "head_revision_id": current_id,
              "ready_revision_id": current_id, "created_at": None, "updated_at": None,
              "deleted_at": None, "cloned_from_set_id": None, "cloned_from_revision_id": None,
              "revision": revision, "revisions": [{k: v for k, v in revision.items()
                                                     if k not in {"prompts", "validation"}}],
              "revision_count": 1, "omitted_revision_count": 0,
              "catalog": catalog.prompt_catalog(), "limits": catalog.limits()}
    result["permissions"] = _permissions(user, result)
    return result


def _summary(db, row, user):
    result = dict(row)
    result.pop("name_key", None)
    result["builtin"] = False
    head = db.execute("SELECT id,number,status,content_sha256,created_by,created_at "
                      "FROM prompt_set_revisions WHERE id=? AND prompt_set_id=?",
                      (row["head_revision_id"], row["id"])).fetchone()
    ready = db.execute("SELECT id FROM prompt_set_revisions WHERE prompt_set_id=? "
                       "AND status='READY' ORDER BY number DESC LIMIT 1", (row["id"],)).fetchone()
    result["revision"] = dict(head) if head is not None else None
    result["ready_revision_id"] = ready["id"] if ready and not row["deleted_at"] else None
    result["permissions"] = _permissions(user, result)
    return result


def listing(user, query="", offset=0, limit=50):
    _actor(user)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Use offset >= 0 and limit between 1 and 100.")
    if not isinstance(query, str) or len(query) > 200:
        raise ValueError("Prompt-set search must contain at most 200 characters.")
    term = unicodedata.normalize("NFKC", query.strip()).casefold()
    builtin = _builtin(user)
    include_builtin = not term or term in (builtin["name"] + " " + builtin["description"] + " LogHawk").casefold()
    pattern = "%" + term.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
    where = "deleted_at IS NULL"
    values = []
    if term:
        where += " AND (name_key LIKE ? ESCAPE '!' OR LOWER(description) LIKE ? ESCAPE '!' OR LOWER(userid) LIKE ? ESCAPE '!')"
        values.extend((pattern, pattern, pattern))
    with connect("server") as db:
        count = db.execute("SELECT COUNT(*) AS total FROM prompt_sets WHERE " + where, values).fetchone()["total"]
        rows = db.execute("SELECT * FROM prompt_sets WHERE " + where + " ORDER BY updated_at DESC,id "
                          "LIMIT ? OFFSET ?", (*values, limit, max(0, offset - int(include_builtin)))).fetchall()
        items = [_summary(db, row, user) for row in rows]
    if include_builtin and offset == 0:
        builtin.pop("catalog")
        builtin.pop("revisions")
        builtin["revision"] = {k: v for k, v in builtin["revision"].items() if k not in {"prompts", "validation"}}
        items.insert(0, builtin)
    return {"items": items[:limit], "total": count + int(include_builtin),
            "offset": offset, "limit": limit, "limits": catalog.limits()}


def detail(set_id, user, revision_id=None):
    _actor(user)
    if _builtin_id(set_id):
        return _builtin(user, revision_id)
    if revision_id is not None:
        _identifier(revision_id)
    with connect("server") as db:
        row = _require(db, set_id, user, allow_deleted=revision_id is not None)
        result = _summary(db, row, user)
        revision = db.execute("SELECT * FROM prompt_set_revisions WHERE id=? AND prompt_set_id=?",
                              (revision_id or row["head_revision_id"], set_id)).fetchone()
        if revision is None:
            raise NotFound("Revision not found in this prompt set.")
        history = db.execute("SELECT id,number,base_revision_id,status,content_sha256,created_by,created_at "
                             "FROM prompt_set_revisions WHERE prompt_set_id=? ORDER BY number DESC LIMIT 100",
                             (set_id,)).fetchall()
        total = db.execute("SELECT COUNT(*) AS total FROM prompt_set_revisions WHERE prompt_set_id=?",
                           (set_id,)).fetchone()["total"]
        events = db.execute("SELECT * FROM prompt_set_events WHERE prompt_set_id=? "
                            "ORDER BY created_at DESC,id DESC LIMIT 100", (set_id,)).fetchall()
        event_count = db.execute("SELECT COUNT(*) AS total FROM prompt_set_events WHERE prompt_set_id=?",
                                 (set_id,)).fetchone()["total"]
    result.update(revision=_revision(revision), revisions=[dict(item) for item in history],
                  revision_count=total, omitted_revision_count=max(0, total - len(history)),
                  catalog=catalog.prompt_catalog(), limits=catalog.limits())
    result["events"] = []
    for event in events:
        decoded = dict(event)
        decoded["details"] = json.loads(decoded.pop("details_json"))
        result["events"].append(decoded)
    result["omitted_event_count"] = max(0, event_count - len(events))
    return result


def create(user, name, description, source_set_id=catalog.BUILTIN_ID, source_revision_id=None):
    _actor(user, author=True)
    name, name_key, description = _metadata(name, description)
    source = detail(source_set_id, user, source_revision_id)
    if source.get("deleted_at"):
        raise ValueError("Cannot clone a deleted prompt set.")
    prompts = source["revision"]["prompts"]
    validation = catalog.validate_collection(prompts)
    key, revision_id, timestamp = uuid4().hex, uuid4().hex, utc_now()
    try:
        with connect("server") as db:
            db.execute("INSERT INTO prompt_sets "
                       "(id,name,name_key,description,userid,head_revision_id,cloned_from_set_id,"
                       "cloned_from_revision_id,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (key, name, name_key, description, user["userid"], revision_id,
                        source["id"], source["revision"]["id"], timestamp, timestamp))
            _insert_revision(db, key, revision_id, 1, None, prompts, validation, user, timestamp)
            _event(db, key, revision_id, user, "clone", {
                "name": name, "source_set_id": source["id"],
                "source_revision_id": source["revision"]["id"],
                "source_content_sha256": source["revision"]["content_sha256"],
                "status": validation["status"], "content_sha256": catalog.digest(prompts),
            }, timestamp)
    except DatabaseIntegrityError as exc:
        raise Conflict("This prompt-set name is already reserved, including deleted sets. Choose another name.") from exc
    return detail(key, user)


def save_revision(set_id, user, base_revision_id, prompts, description=None):
    _actor(user, author=True)
    if _builtin_id(set_id):
        raise ValueError("PromptSetBuiltin is read-only; clone it to customise its prompts.")
    _identifier(base_revision_id)
    validation = catalog.validate_collection(prompts)
    revision_id, timestamp = uuid4().hex, utc_now()
    try:
        with connect("server") as db:
            row = _require(db, set_id, user, write=True)
            if row["head_revision_id"] != base_revision_id:
                raise Conflict("A newer revision exists. Reload and compare before saving.")
            old_description = row["description"]
            _, _, next_description = _metadata(row["name"], description if description is not None else old_description)
            base = db.execute("SELECT number FROM prompt_set_revisions WHERE id=? AND prompt_set_id=?",
                              (base_revision_id, set_id)).fetchone()
            if base is None:
                raise Conflict("The base revision does not belong to this prompt set.")
            changed = db.execute("UPDATE prompt_sets SET head_revision_id=?,description=?,updated_at=? "
                                 "WHERE id=? AND head_revision_id=? AND deleted_at IS NULL",
                                 (revision_id, next_description, timestamp, set_id, base_revision_id))
            if changed.rowcount != 1:
                raise Conflict("The prompt set changed or was deleted. Reload before saving.")
            _insert_revision(db, set_id, revision_id, base["number"] + 1, base_revision_id,
                             prompts, validation, user, timestamp)
            _event(db, set_id, revision_id, user, "save_revision", {
                "base_revision_id": base_revision_id, "status": validation["status"],
                "content_sha256": catalog.digest(prompts), "total_bytes": validation["total_bytes"],
                "previous_description": old_description, "description": next_description,
            }, timestamp)
    except DatabaseIntegrityError as exc:
        raise Conflict("Another revision was saved concurrently. Reload and compare before saving.") from exc
    return detail(set_id, user, revision_id)


def soft_delete(set_id, user):
    _actor(user, author=True)
    timestamp = utc_now()
    with connect("server") as db:
        row = _require(db, set_id, user, write=True)
        result = db.execute("UPDATE prompt_sets SET deleted_at=?,updated_at=? WHERE id=? AND deleted_at IS NULL",
                            (timestamp, timestamp, set_id))
        if result.rowcount != 1:
            raise Conflict("The prompt set was already deleted.")
        _event(db, set_id, row["head_revision_id"], user, "delete", {
            "name": row["name"], "retained_revisions": True,
        }, timestamp)
    return {"id": set_id, "deleted_at": timestamp, "retained_revisions": True}


def _request_snapshot(request_id, userid, origin_software):
    """Read an owned request's immutable control record, never model-supplied text."""
    _identifier(request_id)
    with connect("server") as db:
        owner = db.execute("SELECT userid,origin_software FROM llm_tool_requests WHERE id=?", (request_id,)).fetchone()
        if owner is None:
            return None
        if owner["userid"] != userid or owner["origin_software"] != origin_software:
            raise PermissionError("Prompt Set source request is not owned by this user and client.")
        row = db.execute("SELECT result_text FROM llm_tool_calls WHERE request_id=? "
                         "AND tool_type='control' AND collector_name='prompt_set_snapshot' "
                         "AND status='COMPLETED' ORDER BY created_at,id LIMIT 1", (request_id,)).fetchone()
    if row is None:
        return None
    try:
        value = json.loads(row["result_text"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Saved Prompt Set snapshot could not be read.") from exc
    from loghawk.prompts.resolver import verify_snapshot
    return verify_snapshot(value)


def resolve_for_request(userid, *, set_id=None, revision_id=None, source_request_id=None,
                        request_id, origin_software, investigation_id=None):
    """Capture one ready collection or reuse an already-owned immutable snapshot."""
    from loghawk.prompts.resolver import prompt_snapshot, verify_snapshot
    if revision_id is not None and set_id is None:
        raise ValueError("Supply the Prompt Set ID with its revision ID.")
    existing = _request_snapshot(request_id, userid, origin_software)
    saved = existing
    if saved is None and source_request_id:
        saved = _request_snapshot(source_request_id, userid, origin_software)
        if saved is None:
            raise ValueError("The source request has no complete saved Prompt Set. Start New Chat to choose one.")
    if saved is not None:
        if set_id is not None and (catalog.BUILTIN_ID if _builtin_id(set_id) else set_id) != saved["id"]:
            raise ValueError("This chat is locked to a different Prompt Set. Start New Chat to change it.")
        if revision_id is not None and revision_id != saved["revision_id"]:
            raise ValueError("This chat is locked to a different prompt revision. Start New Chat to change it.")
        if (saved.get("investigation_id") or None) != (investigation_id or None):
            raise ValueError("A saved Prompt Set source request must use the same investigation context.")
        if source_request_id and source_request_id != saved["source_request_id"]:
            # Follow-ups always refer to the first captured request, avoiding chains.
            raise ValueError("Use the original Prompt Set source request for this chat.")
        return deepcopy(saved)
    actor = {"userid": userid, "role": "User"}  # All authenticated roles may read/use ready sets.
    value = detail(set_id or catalog.BUILTIN_ID, actor, revision_id)
    if value.get("deleted_at"):
        raise ValueError("This Prompt Set was deleted. Choose another set before starting the chat.")
    if revision_id is None and value["revision"]["status"] != "READY":
        ready = value.get("ready_revision_id")
        if not ready:
            raise ValueError("This Prompt Set has no Ready revision. Choose another set.")
        value = detail(value["id"], actor, ready)
    if value["revision"]["status"] != "READY":
        raise ValueError("Only Ready Prompt Set revisions can start a new RCA chat.")
    texts = value["revision"]["prompts"]
    # A previously saved Ready revision remains usable after authoring limits change.
    snapshot = {"format_version": 1, "id": value["id"], "name": value["name"],
                "revision_id": value["revision"]["id"], "revision_number": value["revision"]["number"],
                "builtin": value["builtin"], "content_sha256": value["revision"]["content_sha256"],
                "source_request_id": request_id, "investigation_id": investigation_id or None,
                "captured_at": utc_now(),
                "prompts": {path: {"name": path, "text": text,
                                   "sha256": sha256(text.encode("utf-8")).hexdigest()}
                            for path, text in texts.items()}}
    for entry in value["catalog"]["prompts"]:
        prompt_snapshot(entry["path"], snapshot)
    return verify_snapshot(snapshot)
