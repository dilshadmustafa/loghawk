"""Bounded deterministic imports; snapshots remain independent of mutable inputs."""
import csv
import hashlib
from pathlib import PurePosixPath
from tempfile import SpooledTemporaryFile
from urllib.parse import urlparse
from uuid import uuid4
from loghawk import config
from loghawk.api.services import investigation_store as store
from loghawk.api.services.evidence_parser import (
    IMPORT_FORMATS, MULTI_FORMAT_TYPES, iter_encoded_evidence, max_bytes, source_format,
)
from loghawk.api.services.evidence_type_selection import Selection, choose, resolve
from loghawk.api.services.evidence_type_store import _BUILTINS
from loghawk.api.services.storage_service import _s3_client
from loghawk.database.database_layer import connect
from loghawk.database.timestamps import utc_now

FORMATS = IMPORT_FORMATS
TYPES = MULTI_FORMAT_TYPES

def s3_parts(uri):
    parsed=urlparse(uri)
    if parsed.scheme!="s3" or not parsed.netloc or parsed.username or parsed.query or parsed.fragment:
        raise ValueError("Use an internal s3://bucket/key or prefix URL.")
    return parsed.netloc,parsed.path.lstrip("/")

def list_s3(uri,token=None,browse=False,extensions=FORMATS):
    bucket,key=s3_parts(uri);client=_s3_client()
    # A suffix selects a single object; a trailing slash selects a prefix.
    if not browse and key and not key.endswith("/") and PurePosixPath(key).suffix.lower().lstrip(".") in extensions:
        obj=client.head_object(Bucket=bucket,Key=key)
        return {"files":[{"uri":uri,"size":obj["ContentLength"],"etag":obj.get("ETag")}],"next_token":None}
    args={"Bucket":bucket,"Prefix":key,"MaxKeys":100}
    if browse:
        if key and not key.endswith("/"):args["Prefix"]=key+"/"
        args["Delimiter"]="/"
    if token:args["ContinuationToken"]=token
    result=client.list_objects_v2(**args)
    files=[{"uri":f"s3://{bucket}/{o['Key']}","size":o["Size"],"etag":o.get("ETag")} for o in result.get("Contents",[]) if PurePosixPath(o["Key"]).suffix.lower().lstrip(".") in extensions]
    return {"files":files,"next_token":result.get("NextContinuationToken"),
            "folders":[{"uri":f"s3://{bucket}/{o['Prefix']}"} for o in result.get("CommonPrefixes",[])]}


def resolve_s3_selection(uris,extensions=FORMATS):
    """Expand selected prefixes for review, without importing or silently truncating."""
    if not 1 <= len(uris) <= config.LH_INVESTIGATION_MAX_IMPORT_FILES:
        raise ValueError(f"Select between 1 and {config.LH_INVESTIGATION_MAX_IMPORT_FILES} files or folders.")
    unique = sorted(set(uris))
    # Parent folder selection already includes its selected children.
    roots = [uri for uri in unique if not any(
        parent != uri and parent.endswith("/") and uri.startswith(parent) for parent in unique)]
    files = {}
    total = 0
    pages = 0
    for uri in roots:
        token = None
        while True:
            pages += 1
            if pages > 100:
                raise ValueError("This selection is too broad to review. Select a smaller folder.")
            result = list_s3(uri, token, extensions=extensions)
            for item in result["files"]:
                if item["uri"] in files:
                    continue
                files[item["uri"]] = item
                total += item["size"]
                if len(files) > config.LH_INVESTIGATION_MAX_IMPORT_FILES:
                    raise ValueError(f"Selection exceeds {config.LH_INVESTIGATION_MAX_IMPORT_FILES} supported files. Select smaller folders or individual files.")
                if total > max_bytes():
                    raise ValueError("Selected files exceed the configured combined import byte limit.")
            token = result["next_token"]
            if not token:
                break
    return {"files":sorted(files.values(), key=lambda item:item["uri"]), "total_bytes":total}


def stage(stream,remaining):
    temp=SpooledTemporaryFile(max_size=4*1024*1024,mode="w+b")
    digest=hashlib.sha256();size=0
    try:
        while True:
            data=stream.read(min(1024*1024,remaining-size+1))
            if not data:break
            size+=len(data)
            if size>remaining:raise ValueError("Import exceeds the configured combined byte limit.")
            digest.update(data);temp.write(data)
        temp.seek(0);return temp,size,digest.hexdigest()
    except Exception:
        temp.close();raise

def records(stream, fmt, record_path=None):
    """Preserve the (source line, fields) interface for existing callers."""
    for record, _ in iter_encoded_evidence(stream, fmt, record_path=record_path):
        yield record.location.get("line_number"), record.fields


def parse(stream, fmt, record_path=None):
    """Keep the persisted record layout unchanged for both import and reparse."""
    return [
        (record.record_number, record.location.get("line_number"), text)
        for record, text in iter_encoded_evidence(stream, fmt, record_path=record_path)
    ]


def validate_source(name, evidence_type, record_path=None):
    if isinstance(evidence_type, Selection):
        return evidence_type.validate(name, record_path)
    # Legacy entry points (including Create Incident) supply a built-in ID.
    definition = _BUILTINS.get(evidence_type)
    if not definition:
        raise ValueError("Select an active evidence type.")
    name = PurePosixPath(name.replace("\\", "/")).name
    return name, source_format(name, evidence_type, definition.file_format)


def _extract(stream, name, fmt, record_path, selection):
    """Finish validation outside the database write transaction."""
    rows = []
    for record, text in iter_encoded_evidence(
        stream, fmt, definition=selection.parser_definition, evidence_type=selection.key,
        record_path=record_path, filename=name,
    ):
        location = dict(record.location)
        location.pop("filename", None)  # Stored once on the source.
        rows.append((record.record_number, location.get("line_number"), text,
                     record.record_kind, store.encode(location)))
    if all(row[3] == "extraction_warning" for row in rows):
        raise ValueError("No extractable document records. Scanned pages may require OCR.")
    return rows


def _save_records(db, source_id, rows, now):
    for number, line, text, kind, location in rows:
        db.execute(
            "INSERT INTO rca_evidence_records (id,source_id,record_number,source_line_number,"
            "original_record_json,record_kind,location_json,created_at) VALUES (?,?,?,?,?,?,?,?)",
            (uuid4().hex, source_id, number, line, text, kind, location, now),
        )


class _UploadStream:
    """Let the importer retain ownership of the staged file."""

    def __init__(self, stream):
        self._stream = stream

    def read(self, size=-1):
        return self._stream.read(size)

    def seek(self, offset, whence=0):
        return self._stream.seek(offset, whence)

    def tell(self):
        return self._stream.tell()

    def close(self):
        # The staging owner closes the file after upload and parsing.
        pass


def import_staged(key,user,name,stream,size,digest,evidence_type,record_path=None,original_uri=None,incident_id=None):
    selection = evidence_type if isinstance(evidence_type, Selection) else choose(user, evidence_type)
    name, fmt = selection.validate(name, record_path)
    now, source_id = utc_now(), uuid4().hex
    prefix=config.LH_RCA_SOURCE_S3_PREFIX.strip("/")
    if not prefix or any(p in {".",".."} for p in prefix.split("/")):raise ValueError("Invalid RCA source prefix.")
    if key:
        owner_folder=f"investigations/{key}"
    elif incident_id:
        owner_folder=f"incidents/{incident_id}"
    else:
        owner_folder="standalone-evidence"
    object_key=f"{prefix}/{owner_folder}/{source_id}/original.{fmt}"
    snapshot=f"s3://{config.LH_S3_BUCKET}/{object_key}"
    from loghawk.api.services import evidence_membership as membership
    with connect("server") as db:
        if incident_id:
            incident=db.execute("SELECT id,userid FROM rca_incidents WHERE id=?",(incident_id,)).fetchone()
            if not incident or incident["userid"]!=user["userid"]:raise PermissionError("Incident not found or access denied.")
        elif key:store.require(db,key,user,write=True)
        # Only the original built-ins can have a pre-catalog source with a NULL revision.
        duplicate = db.execute(
            "SELECT id FROM rca_evidence_sources WHERE userid=? AND sha256=? AND evidence_type=? "
            "AND status='READY' AND format=? AND ((record_path IS NULL AND ? IS NULL) OR record_path=?) "
            "AND (evidence_type_revision_id=? OR (evidence_type_revision_id IS NULL AND ?=1)) "
            "AND (?<>'source-code' OR name=?) ORDER BY created_at,id LIMIT 1",
            (user["userid"], digest, selection.key, fmt, record_path, record_path, selection.revision_id,
             int(selection.key in TYPES), selection.key, name),
        ).fetchone()
        if duplicate:
            if incident_id:membership.ensure(db,"incident",incident_id,duplicate["id"],now)
            elif key:membership.ensure(db,"investigation",key,duplicate["id"],now)
            return {"id":duplicate["id"],"status":"DUPLICATE","name":name}
        db.execute(
            "INSERT INTO rca_evidence_sources (id,userid,name,original_uri,snapshot_uri,sha256,size_bytes,"
            "evidence_type,format,status,error,mapping_json,record_path,record_count,created_at,updated_at,"
            "evidence_type_revision_id,evidence_type_name) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (source_id, user["userid"], name, original_uri, snapshot, digest, size, selection.key, fmt,
             "IMPORTING", None, "{}", record_path, 0, now, now, selection.revision_id, selection.definition.name),
        )
        if incident_id:membership.ensure(db,"incident",incident_id,source_id,now)
        elif key:membership.ensure(db,"investigation",key,source_id,now)
    try:
        stream.seek(0);_s3_client().upload_fileobj(_UploadStream(stream),config.LH_S3_BUCKET,object_key)
        parsed = _extract(stream, name, fmt, record_path, selection)
        with connect("server") as db:
            _save_records(db, source_id, parsed, now)
            db.execute("UPDATE rca_evidence_sources SET status='READY',record_count=?,updated_at=? WHERE id=?",(len(parsed),utc_now(),source_id))
        return {"id":source_id,"status":"READY","name":name,"record_count":len(parsed)}
    except Exception as exc:
        error=str(exc)[:1000] if isinstance(exc,(ValueError,UnicodeError,csv.Error,KeyError,IndexError)) else f"{type(exc).__name__}: source import failed; check storage connectivity or file validity."
        with connect("server") as db:db.execute("UPDATE rca_evidence_sources SET status='FAILED',error=?,updated_at=? WHERE id=?",(error,utc_now(),source_id))
        return {"id":source_id,"status":"FAILED","name":name,"error":error}

def import_s3(key,user,objects,evidence_type,record_path=None,incident_id=None):
    if not 1<=len(objects)<=config.LH_INVESTIGATION_MAX_IMPORT_FILES:raise ValueError("Invalid number of selected objects.")
    selection = evidence_type if isinstance(evidence_type, Selection) else choose(user, evidence_type)
    for item in objects:
        _,name=s3_parts(item["uri"])
        selection.validate(name, record_path)
    staged=[];remaining=max_bytes()
    try:
        for item in objects:
            bucket,name=s3_parts(item["uri"]);args={"Bucket":bucket,"Key":name}
            if item.get("etag"):args["IfMatch"]=item["etag"]
            response=_s3_client().get_object(**args)
            try:temp,size,digest=stage(response["Body"],remaining)
            finally:response["Body"].close()
            remaining-=size;staged.append((item["uri"],name,temp,size,digest))
        return [import_staged(key,user,name,temp,size,digest,selection,record_path,uri,incident_id) for uri,name,temp,size,digest in staged]
    finally:
        for _,_,temp,_,_ in staged:temp.close()

def reparse(key,source_id,user,record_path,fmt=None):
    with connect("server") as db:
        source=store.source_access(db,key,source_id,user,write=True)
        if source["status"]!="FAILED":raise ValueError("Only failed sources can be reparsed; ready sources are immutable.")
        selection = resolve(db, user, source["evidence_type"], source["evidence_type_revision_id"], historical=True)
        fmt = fmt or source["format"]
        if selection.key in TYPES:
            if fmt not in FORMATS:
                raise ValueError("Unsupported format.")
        elif fmt != selection.validate(source["name"], record_path)[1]:
            raise ValueError("Retry using the saved evidence type format.")
        db.execute("UPDATE rca_evidence_sources SET status='IMPORTING',updated_at=? WHERE id=?",(utc_now(),source_id))
    bucket,name=s3_parts(source["snapshot_uri"])
    try:
        response=_s3_client().get_object(Bucket=bucket,Key=name)
        try:temp,size,digest=stage(response["Body"],max_bytes())
        finally:response["Body"].close()
        try:
            if digest!=source["sha256"]:raise ValueError("Stored source hash does not match its import record.")
            parsed = _extract(temp, source["name"], fmt, record_path, selection)
        finally:temp.close()
        with connect("server") as db:
            _save_records(db, source_id, parsed, utc_now())
            db.execute("UPDATE rca_evidence_sources SET status='READY',error=NULL,record_count=?,record_path=?,format=?,updated_at=? WHERE id=?",(len(parsed),record_path,fmt,utc_now(),source_id))
    except Exception:
        with connect("server") as db:db.execute("UPDATE rca_evidence_sources SET status='FAILED',error='Reparse failed; check format, JSON Pointer and source snapshot.',updated_at=? WHERE id=?",(utc_now(),source_id))
        raise ValueError("Could not reparse source. Check format, JSON Pointer and source snapshot.")
    return store.preview(key,source_id,user)
