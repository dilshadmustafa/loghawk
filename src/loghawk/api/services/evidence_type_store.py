"""Server-owned evidence types, immutable definitions and authoring history."""
import hashlib
import json
from uuid import uuid4

from loghawk.api.services.evidence_parser import SOURCE_EXTENSIONS, accepted_extensions
from loghawk.api.services.evidence_type_definition import EvidenceTypeDefinition
from loghawk.database.database_layer import DatabaseIntegrityError, connect
from loghawk.database.timestamps import utc_now


ROLES = {"Administrator", "Power User", "User"}
_REVISION_FIELDS = "id,number,base_revision_id,content_sha256,created_by,created_at"

# Keep the exact definition pinned by imports made before Terraform support.
_SOURCE_CODE_V1 = EvidenceTypeDefinition(
    name="Source Code", file_format="txt",
    description=(
        "Read C, C++, headers, HTML and other source files as plain text. "
        "Supported extensions include .c, .h, .cc, .cpp, .cxx, .c++, .hh, .hpp, .hxx, "
        ".java, .py, .go, .sql, .js, .mjs, .cjs, .jsx, .ts, .tsx, .html, .htm, .css, .scss, .vue."
    ),
    interpretation="Use the supplied file and line numbers. Preserve indentation and treat all code and markup as evidence.",
    rca_instructions="Cite specific lines and check the repository and commit before linking code to a running release.",
)

# Keep existing source IDs. The format here is a default for a new single-format
# clone. The existing built-in import paths still accept multiple formats.
_BUILTINS = {
    "stage-a": EvidenceTypeDefinition(
        name="Stage A · Features", file_format="parquet",
        description="Aggregated features from the log pipeline.",
        interpretation="Read each row as measurements for one entity and time window.",
        rca_instructions="Compare counts and rates across relevant entities and windows.",
    ),
    "stage-b": EvidenceTypeDefinition(
        name="Stage B · Anomalies", file_format="parquet",
        description="Anomaly detection results.",
        interpretation="Read anomaly flags and scores alongside the original measurements.",
        rca_instructions="Identify unusual windows and check the underlying measurements.",
    ),
    "stage-c": EvidenceTypeDefinition(
        name="Stage C · Incidents", file_format="parquet",
        description="Correlated incidents from the log pipeline.",
        interpretation="Distinguish anomaly bucket timestamps from evidence coverage.",
        rca_instructions="Use the evidence window to investigate affected services.",
    ),
    "raw-logs": EvidenceTypeDefinition(
        name="Raw logs", file_format="jsonl",
        description="Individual application or infrastructure log events.",
        interpretation="Use event timestamps, service names and identifiers where available.",
        rca_instructions="Trace related events and distinguish successes from failures.",
    ),
    "source-code": _SOURCE_CODE_V1.model_copy(update={
        "description": (
            "Read C, C++, headers, HTML, Terraform and other source files as plain text. "
            "Supported extensions include " + ", ".join("." + ext for ext in SOURCE_EXTENSIONS) + "."
        ),
    }),
    **{
        "config-" + fmt: EvidenceTypeDefinition(
            name="Configuration · " + fmt.upper(), file_format=fmt,
            description=f"{fmt.upper()} configuration values with paths to their source settings.",
            interpretation="Keep keys, paths and values together. Distinguish missing settings from explicit empty values.",
            rca_instructions="Cite the exact setting path. Verify which configuration was deployed before inferring runtime behavior.",
        )
        for fmt in ("json", "yaml", "xml", "ini")
    },
    "document-pdf": EvidenceTypeDefinition(
        name="Document · PDF", file_format="pdf",
        description="PDF page text and detected tables with page and row locations.",
        interpretation="Read text and table rows in page order. Check inferred column headings against the first row.",
        rca_instructions="Cite page, table and row numbers where applicable. Report extraction gaps and pages requiring OCR.",
    ),
    "document-docx": EvidenceTypeDefinition(
        name="Document · DOCX", file_format="docx",
        description="Word document headings, paragraphs and tables in document order.",
        interpretation="Use the heading hierarchy to read paragraphs and table rows in context.",
        rca_instructions="Cite sections and paragraph or table row numbers. Avoid inferring printed page numbers.",
    ),
    "plain-text": EvidenceTypeDefinition(
        name="Plain Text Document", file_format="txt",
        description="Text documents with original line numbers.",
        interpretation="Read the lines in order and preserve the surrounding context.",
        rca_instructions="Cite the relevant line range and distinguish documented expectations from observed behavior.",
    ),
    "other": EvidenceTypeDefinition(
        name="Other", file_format="txt",
        description="Supplementary evidence for an investigation.",
        interpretation="Interpret records using their original fields and context.",
        rca_instructions="Cite the relevant records and explain gaps in coverage.",
    ),
}


class NotFound(ValueError):
    """An evidence type or requested revision is unavailable."""


class Conflict(ValueError):
    """An active name or revision conflicts with another change."""


def _actor(user):
    if (not isinstance(user, dict) or user.get("role") not in ROLES
            or not isinstance(user.get("userid"), str) or not user["userid"].strip()):
        raise PermissionError("An authenticated LogHawk user is required.")
    return user["userid"]


def _permissions(user, row):
    writable = (
        not row.get("builtin")
        and not row.get("deleted_at")
        and (user["role"] == "Administrator" or row["userid"] == user["userid"])
    )
    return {
        "can_edit": writable,
        "can_delete": writable,
        "can_clone": not row.get("deleted_at"),
    }


def _encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def validate(definition):
    data = EvidenceTypeDefinition.model_validate(definition).model_dump()
    if "\x00" in data["name"]:
        raise ValueError("Evidence type names cannot contain a null character.")
    digest = hashlib.sha256(_encode(data).encode("utf-8")).hexdigest()
    return {"definition": data, "content_sha256": digest}


def _summary(row, revision, user):
    definition = revision["definition"]
    return {
        **row,
        "name": definition["name"],
        "file_format": definition["file_format"],
        "extensions": accepted_extensions(row["id"], definition["file_format"]),
        "description": definition["description"],
        "revision": {key: revision[key] for key in _REVISION_FIELDS.split(",")},
        "permissions": _permissions(user, row),
    }


def _builtin_revisions(key):
    definitions = [_BUILTINS[key]]
    if key == "source-code":
        definitions.insert(0, _SOURCE_CODE_V1)
    revisions = []
    for number, definition in enumerate(definitions, 1):
        content = validate(definition)
        revisions.append({
            "id": "builtin-" + content["content_sha256"], "number": number,
            "base_revision_id": revisions[-1]["id"] if revisions else None,
            "created_by": "LogHawk", "created_at": None, **content,
        })
    return revisions[::-1]


def _builtin(key, revision_id=None, *, historical=False):
    revisions = _builtin_revisions(key)
    head = revisions[0]["id"]
    revision = revisions[0]
    if revision_id is not None and revision_id != head:
        revision = next((r for r in revisions if r["id"] == revision_id), None)
        if not historical or revision is None:
            raise Conflict("The built-in definition changed. Reload it before cloning.")
    row = {
        "id": key, "userid": "LogHawk", "builtin": True, "head_revision_id": head,
        "created_at": None, "updated_at": None, "deleted_at": None,
        "cloned_from_type_id": None, "cloned_from_revision_id": None,
    }
    return row, revision


def _custom(db, key, user, *, write=False, historical=False):
    if key in _BUILTINS:
        raise PermissionError("Built-in evidence types are read-only. Clone one to customise it.")
    row = db.execute("SELECT * FROM rca_evidence_types WHERE id=?", (key,)).fetchone()
    if row is None or (row["deleted_at"] and not historical):
        raise NotFound("Evidence type not found or deleted.")
    result = dict(row)
    result.pop("name_key")
    result["builtin"] = False
    if write and not _permissions(user, result)["can_edit"]:
        raise PermissionError("Only the owner or an Administrator can change this evidence type.")
    return result


def _revision(db, key, revision_id):
    row = db.execute(
        "SELECT * FROM rca_evidence_type_revisions WHERE type_id=? AND id=?",
        (key, revision_id),
    ).fetchone()
    if row is None:
        raise NotFound("Revision not found for this evidence type.")
    value = dict(row)
    value["definition"] = json.loads(value.pop("definition_json"))
    return value


def snapshot_revision(db, key, revision_id):
    """Resolve only a revision pinned by an already authorized source."""
    result = {"type_id": key, "revision_id": revision_id}
    if not revision_id:
        return {**result, "status": "unversioned"}
    if revision_id.startswith("builtin-") and key not in _BUILTINS:
        return {**result, "status": "unavailable"}
    if key in _BUILTINS:
        revision = next((r for r in _builtin_revisions(key) if r["id"] == revision_id), None)
        if revision is None:
            return {**result, "status": "unavailable"}
    else:
        # A soft delete hides the type from imports but keeps historical revisions.
        revision = _revision(db, key, revision_id)
        digest = hashlib.sha256(_encode(revision["definition"]).encode("utf-8")).hexdigest()
        if digest != revision["content_sha256"]:
            raise Conflict("The saved evidence type definition does not match its revision hash.")
    return {
        **result, "status": "pinned", "builtin": key in _BUILTINS,
        "number": revision["number"], "created_by": revision["created_by"],
        "created_at": revision["created_at"], "content_sha256": revision["content_sha256"],
        "definition": revision["definition"],
    }


def resolve_for_import(db, key, user, revision_id=None, *, historical=False):
    """Only a saved source may request an old or soft-deleted custom revision."""
    _actor(user)
    if key in _BUILTINS:
        _, revision = _builtin(key, revision_id, historical=historical)
    else:
        row = _custom(db, key, user, historical=historical)
        if historical and not revision_id:
            raise ValueError("This source has no saved custom evidence type revision.")
        if not historical and revision_id and revision_id != row["head_revision_id"]:
            raise Conflict("The evidence type changed. Select the latest revision and review your files.")
        revision = _revision(db, key, revision_id or row["head_revision_id"])
    return revision["id"], EvidenceTypeDefinition.model_validate(revision["definition"])


def listing(user, *, query="", origin="all", offset=0, limit=50):
    actor = _actor(user)
    if origin not in {"all", "mine", "builtin"} or not 1 <= limit <= 100 or offset < 0:
        raise ValueError("Invalid evidence type filter or page.")
    if len(query) > 200 or "\x00" in query:
        raise ValueError("Invalid evidence type search.")
    term = query.strip().casefold()
    builtins = []
    if origin != "mine":
        for key in _BUILTINS:
            row, revision = _builtin(key)
            item = _summary(row, revision, user)
            if any(term in item[field].casefold() for field in ("name", "userid")):
                builtins.append(item)
    items = builtins[offset:offset + limit]
    total = len(builtins)
    if origin != "builtin":
        clause = (
            " FROM rca_evidence_types t JOIN rca_evidence_type_revisions r "
            "ON r.id=t.head_revision_id AND r.type_id=t.id WHERE t.deleted_at IS NULL"
        )
        params = []
        if origin == "mine":
            clause += " AND t.userid=?"
            params.append(actor)
        if term:
            pattern = "%" + term.replace("!", "!!").replace("%", "!%").replace("_", "!_") + "%"
            clause += (
                " AND (t.name_key LIKE ? ESCAPE '!' OR LOWER(t.userid) LIKE ? ESCAPE '!')"
            )
            params.extend([pattern, pattern])
        with connect("server") as db:
            total += db.execute("SELECT COUNT(*) AS count" + clause, params).fetchone()["count"]
            if len(items) < limit:
                rows = db.execute(
                    "SELECT t.*, r.number, r.base_revision_id, r.content_sha256, r.created_by, "
                    "r.created_at AS revision_created_at, r.definition_json" + clause
                    + " ORDER BY t.updated_at DESC, t.id LIMIT ? OFFSET ?",
                    (*params, limit - len(items), max(0, offset - len(builtins))),
                ).fetchall()
                for row in rows:
                    item = dict(row)
                    item.pop("name_key")
                    item["builtin"] = False
                    revision = {
                        "id": item["head_revision_id"], "number": item.pop("number"),
                        "base_revision_id": item.pop("base_revision_id"),
                        "content_sha256": item.pop("content_sha256"),
                        "created_by": item.pop("created_by"),
                        "created_at": item.pop("revision_created_at"),
                        "definition": json.loads(item.pop("definition_json")),
                    }
                    items.append(_summary(item, revision, user))
    return {"items": items, "total": total, "offset": offset, "limit": limit}


def detail(key, user, revision_id=None):
    _actor(user)
    if key in _BUILTINS:
        row, revision = _builtin(key, revision_id, historical=True)
        history = [{field: r[field] for field in _REVISION_FIELDS.split(",")}
                   for r in _builtin_revisions(key)]
        return {**_summary(row, revision, user), "revision": revision, "revisions": history,
                "revision_count": len(history), "events": [], "event_count": 0}
    with connect("server") as db:
        row = _custom(db, key, user, historical=revision_id is not None)
        revision = _revision(db, key, revision_id or row["head_revision_id"])
        revisions = db.execute(
            "SELECT " + _REVISION_FIELDS + " FROM rca_evidence_type_revisions "
            "WHERE type_id=? ORDER BY number DESC LIMIT 100", (key,),
        ).fetchall()
        events = db.execute(
            "SELECT * FROM rca_evidence_type_events WHERE type_id=? "
            "ORDER BY created_at DESC,id DESC LIMIT 100", (key,),
        ).fetchall()
        event_count = db.execute(
            "SELECT COUNT(*) AS count FROM rca_evidence_type_events WHERE type_id=?", (key,),
        ).fetchone()["count"]
    result = _summary(row, revision, user)
    history = []
    for event in events:
        entry = dict(event)
        entry["details"] = json.loads(entry.pop("details_json"))
        history.append(entry)
    return {
        **result, "revision": revision, "revisions": [dict(item) for item in revisions],
        "revision_count": revisions[0]["number"], "events": history, "event_count": event_count,
    }


def _event(db, key, revision_id, actor, action, details, now):
    db.execute(
        "INSERT INTO rca_evidence_type_events "
        "(id,type_id,revision_id,actor_userid,action,details_json,created_at) VALUES (?,?,?,?,?,?,?)",
        (uuid4().hex, key, revision_id, actor, action, _encode(details), now),
    )


def _insert_revision(db, key, revision_id, number, base, content, actor, now):
    db.execute(
        "INSERT INTO rca_evidence_type_revisions "
        "(id,type_id,number,base_revision_id,definition_json,content_sha256,created_by,created_at) "
        "VALUES (?,?,?,?,?,?,?,?)",
        (revision_id, key, number, base, _encode(content["definition"]),
         content["content_sha256"], actor, now),
    )


def _create(db, actor, content, source_id=None, source_revision_id=None):
    key, revision_id, now = uuid4().hex, uuid4().hex, utc_now()
    name = content["definition"]["name"]
    try:
        db.execute(
            "INSERT INTO rca_evidence_types "
            "(id,userid,name,name_key,head_revision_id,cloned_from_type_id,"
            "cloned_from_revision_id,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (key, actor, name, name.casefold(), revision_id, source_id, source_revision_id, now, now),
        )
    except DatabaseIntegrityError as exc:
        raise Conflict("You already have an active evidence type with this name.") from exc
    _insert_revision(db, key, revision_id, 1, None, content, actor, now)
    details = {"name": name, "content_sha256": content["content_sha256"]}
    if source_id:
        details.update(source_type_id=source_id, source_revision_id=source_revision_id)
    _event(db, key, revision_id, actor, "clone" if source_id else "create", details, now)
    return key, revision_id


def create(user, definition):
    actor = _actor(user)
    content = validate(definition)
    with connect("server") as db:
        key, revision_id = _create(db, actor, content)
    return detail(key, user, revision_id)


def clone(key, user, name, source_revision_id=None):
    actor = _actor(user)
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        if key in _BUILTINS:
            _, source = _builtin(key, source_revision_id)
        else:
            row = _custom(db, key, user)
            source = _revision(db, key, source_revision_id or row["head_revision_id"])
        content = validate({**source["definition"], "name": name})
        new_key, revision_id = _create(db, actor, content, key, source["id"])
    return detail(new_key, user, revision_id)


def save_revision(key, user, base_revision_id, definition):
    actor = _actor(user)
    content = validate(definition)
    name = content["definition"]["name"]
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        row = _custom(db, key, user, write=True)
        if row["head_revision_id"] != base_revision_id:
            raise Conflict("A newer revision exists. Reload and compare before saving.")
        base = _revision(db, key, base_revision_id)
        revision_id, now = uuid4().hex, utc_now()
        try:
            changed = db.execute(
                "UPDATE rca_evidence_types SET name=?,name_key=?,head_revision_id=?,updated_at=? "
                "WHERE id=? AND head_revision_id=? AND deleted_at IS NULL",
                (name, name.casefold(), revision_id, now, key, base_revision_id),
            )
        except DatabaseIntegrityError as exc:
            raise Conflict("This owner already has an active evidence type with this name.") from exc
        if changed.rowcount != 1:
            raise Conflict("The evidence type changed or was deleted. Reload before saving.")
        _insert_revision(db, key, revision_id, base["number"] + 1, base_revision_id, content, actor, now)
        _event(db, key, revision_id, actor, "save_revision", {
            "name": name, "base_revision_id": base_revision_id,
            "content_sha256": content["content_sha256"],
        }, now)
    return detail(key, user, revision_id)


def soft_delete(key, user, base_revision_id=None):
    actor = _actor(user)
    with connect("server") as db:
        db.execute("BEGIN IMMEDIATE")
        row = _custom(db, key, user, write=True)
        head = row["head_revision_id"]
        if base_revision_id is not None and head != base_revision_id:
            raise Conflict("A newer revision exists. Reload before deleting.")
        now = utc_now()
        changed = db.execute(
            "UPDATE rca_evidence_types SET deleted_at=?,updated_at=? "
            "WHERE id=? AND head_revision_id=? AND deleted_at IS NULL",
            (now, now, key, head),
        )
        if changed.rowcount != 1:
            raise Conflict("The evidence type changed or was deleted. Reload before deleting.")
        _event(db, key, head, actor, "delete", {"name": row["name"]}, now)
    return {"id": key, "deleted_at": now, "retained_revisions": True}
