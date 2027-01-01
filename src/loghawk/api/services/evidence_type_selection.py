"""Server-resolved choices for evidence imports and compatible reclassification."""
from dataclasses import dataclass
from pathlib import PurePosixPath

from loghawk.api.services import evidence_parser as parser, evidence_type_store as catalog
from loghawk.api.services.evidence_type_definition import EvidenceTypeDefinition
from loghawk.database.database_layer import connect
from loghawk.database.timestamps import utc_now


@dataclass(frozen=True)
class Selection:
    key: str
    revision_id: str
    definition: EvidenceTypeDefinition

    @property
    def extensions(self):
        return parser.accepted_extensions(self.key, self.definition.file_format)

    @property
    def parser_definition(self):
        # The catalog format for a multi-format type is only its clone default.
        return None if self.key in parser.MULTI_FORMAT_TYPES else self.definition

    def validate(self, name, record_path=None):
        name = PurePosixPath(name.replace("\\", "/")).name
        fmt = parser.source_format(name, self.key, self.definition.file_format)
        if record_path and (self.key == "config-json" or
                            (fmt != "json" and self.key not in parser.MULTI_FORMAT_TYPES)):
            raise ValueError("Only JSON record collections accept a nested record path.")
        return name, fmt

    def layout(self, fmt):
        # Both custom INI definitions and the built-in produce path/value records.
        if fmt == "ini":
            return "config-ini"
        if self.key in {"source-code", "config-json", "config-yaml", "config-xml"}:
            return self.key
        if fmt == "pos":
            return tuple((p.name, p.start, p.end) for p in self.definition.positions)
        return fmt


def resolve(db, user, key, revision_id=None, *, historical=False):
    revision, definition = catalog.resolve_for_import(
        db, key, user, revision_id, historical=historical,
    )
    return Selection(key, revision, definition)


def choose(user, key, revision_id=None):
    with connect("server") as db:
        return resolve(db, user, key, revision_id)


def reclassify(db, source, user, key, revision_id=None):
    """Call only after checking the parent and the source's write permissions."""
    if source["status"] not in {"READY", "FAILED"}:
        raise ValueError("Only ready or failed sources can be reclassified.")
    target = resolve(db, user, key, revision_id)
    previous = source["evidence_type"]
    fmt = source["format"]
    if fmt == "collector":
        if key not in parser.MULTI_FORMAT_TYPES:
            raise ValueError("A saved collector result cannot be converted to a file-based type.")
    else:
        _, new_format = target.validate(source["name"], source["record_path"])
        if source["status"] == "READY":
            current = resolve(db, user, previous, source["evidence_type_revision_id"], historical=True)
            # Older failed imports could be retried with a format override.
            if previous in parser.MULTI_FORMAT_TYPES and key in parser.MULTI_FORMAT_TYPES:
                new_format = fmt
            if current.layout(fmt) != target.layout(new_format):
                raise ValueError("This type changes the parsed records. Import the original file as a new source instead.")
        fmt = new_format
    db.execute(
        "UPDATE rca_evidence_sources SET evidence_type=?,evidence_type_revision_id=?,"
        "evidence_type_name=?,format=?,updated_at=? WHERE id=?",
        (key, target.revision_id, target.definition.name, fmt, utc_now(), source["id"]),
    )
    return {"source_id": source["id"], "previous_type": previous, "evidence_type": key, "format": fmt,
            "evidence_type_name": target.definition.name, "evidence_type_revision_id": target.revision_id}
