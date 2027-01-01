"""Validate one temporary sample and return a bounded preview without importing it."""
import csv
import json
from pathlib import PurePosixPath
from typing import BinaryIO

from pydantic import Field, ValidationError

from loghawk import config
from loghawk.api.services import evidence_parser as parser
from loghawk.api.services.evidence_type_definition import EvidenceParsingOptions
from loghawk.api.services.evidence_type_store import _BUILTINS


class PreviewOptions(EvidenceParsingOptions):
    builtin_id: str | None = Field(default=None, max_length=64)
    record_path: str | None = Field(default=None, max_length=1024)


def _settings(filename: str, raw: str) -> PreviewOptions:
    try:
        options = PreviewOptions.model_validate_json(raw)
    except ValidationError as exc:
        issue = exc.errors(include_input=False, include_url=False)[0]
        field = ".".join(map(str, issue["loc"])) or "Parsing settings"
        raise ValueError(f"{field} — {issue['msg']}"[:300]) from exc

    fmt, key = options.file_format, options.builtin_id
    if key is not None:
        builtin = _BUILTINS.get(key)
        if not builtin:
            raise ValueError("Unknown built-in evidence type.")
        if key in parser.MULTI_FORMAT_TYPES:
            if fmt not in parser.IMPORT_FORMATS:
                raise ValueError("Choose an existing import format for this built-in evidence type.")
        elif fmt != builtin.file_format:
            raise ValueError("File format does not match the built-in evidence type.")
    if options.record_path and (fmt != "json" or key == "config-json"):
        raise ValueError("Only JSON record collections accept a nested record path.")
    if parser.source_format(filename, key, fmt) != fmt:
        raise ValueError("The selected sample does not match the requested format.")
    return options


def _json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, default=str,
                      separators=(",", ":")).encode("utf-8")


def _sample_rows(stream, filename, settings):
    try:
        yield from parser.iter_encoded_evidence(
            stream, settings.file_format, definition=settings, filename=filename,
            evidence_type=settings.builtin_id, record_path=settings.record_path,
        )
    except UnicodeError as exc:
        raise ValueError("The sample contains invalid text. Check its format and UTF-8 encoding.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON at line {exc.lineno}, column {exc.colno}.") from exc
    except csv.Error as exc:
        raise ValueError("Invalid CSV. Check quoting, delimiters and row lengths.") from exc
    except (ValueError, OSError, OverflowError, TypeError, NotImplementedError) as exc:
        # Avoid exposing third-party exception details or unbounded input in the response.
        if settings.file_format == "parquet" and type(exc) is not ValueError:
            raise ValueError("Could not read Parquet. Check the file and column types.") from exc
        if type(exc) is ValueError:
            raise ValueError(str(exc)[:200]) from exc
        raise ValueError(f"Could not read {settings.file_format.upper()} sample.") from exc


def preview(stream: BinaryIO, filename: str, raw_options: str) -> bytes:
    filename = PurePosixPath(filename.replace("\\", "/")).name
    if not filename or len(filename) > 255:
        raise ValueError("Choose a file with a valid sample name.")
    settings = _settings(filename, raw_options)
    record_limit = config._tool_calling_positive_int("LH_EVIDENCE_PREVIEW_MAX_RECORDS", 20)
    byte_limit = config._tool_calling_positive_int("LH_EVIDENCE_PREVIEW_MAX_RESPONSE_KB", 128) * 1024
    records, warnings = [], []
    count = warning_count = 0
    pages, tables = set(), set()
    used = 0
    response_limited = False
    # Reserve space for counts and flags. Count UTF-8 bytes, including JSON escaping,
    # and return those same bytes so the HTTP serializer cannot change the size.
    remaining = byte_limit - 256
    for record, text in _sample_rows(stream, filename, settings):
        location = record.location
        page = location.get("page_number")
        if page is not None:
            pages.add(page)
        if "table_number" in location:
            tables.add((page, location["table_number"]))
        warning = record.record_kind == "extraction_warning"
        if warning:
            warning_count += 1
        else:
            count += 1
        # Never break here. A malformed row after the display limit fails the test.
        if len(records) + len(warnings) >= record_limit or response_limited:
            continue
        item = {"record_number": record.record_number, "record_kind": record.record_kind,
                "location": location, "fields": record.fields}
        size = len(_json(item)) if len(text) <= remaining else remaining + 1
        if size > remaining:
            # Give the user an excerpt even when a single record exceeds the limit.
            item = {"record_number": record.record_number, "record_kind": record.record_kind,
                    "location": location if len(_json(location)) <= remaining // 4 else {},
                    "fields": {}, "excerpt": text[:min(2048, remaining // 16)]}
            size = len(_json(item))
        if used + size + 1 > remaining:
            response_limited = True
            continue
        used += size + 1
        (warnings if warning else records).append(item)

    result = _json({
        "total_records": count, "warning_count": warning_count,
        "page_count": len(pages), "table_count": len(tables),
        "records": records, "warnings": warnings, "response_limited": response_limited,
    })
    if len(result) > byte_limit:
        raise ValueError("The preview exceeds LH_EVIDENCE_PREVIEW_MAX_RESPONSE_KB.")
    return result
